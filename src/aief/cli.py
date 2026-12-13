"""aief command line.

  aief init my-usecase --task translation            scaffold taskspec.yaml + cases.jsonl
  aief ingest                                        raw files in inbox/<usecase>/ -> usecases/<usecase>/cases.draft.jsonl
  aief approve usecases/my-usecase --all --reviewer NAME   reviewed drafts -> cases.jsonl (the golden dataset)
  aief validate usecases/my-usecase/taskspec.yaml    check the dataset carries what the task needs
  aief run usecases/my-usecase/taskspec.yaml         run, score, write out/<id>/, exit 0 / 1 (blocked) / 3 (warnings)
  aief export usecases/x/taskspec.yaml --to promptfoo,bedrock
  aief compare out/base/results.jsonl out/cand/results.jsonl --metric contains_required
  aief calibrate --metric judge.correctness          kappa / TPR / TNR of a judge against human labels
  aief serve                                         UI on http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .providers import load_endpoints
from .schema import Result, load_runs, read_jsonl, validate_cases, write_jsonl
from .spec import load_taskspec, scaffold
from .taxonomy import TAXONOMY


def _calibration_lookup(db: str | None):
    if not db or not Path(db).exists():
        return None, None
    from .hitl import LabelStore

    store = LabelStore(db)
    return store, (lambda metric: store.calibration(metric).trusted)


def cmd_run(a) -> int:
    from .report import markdown, write_outputs
    from .runner import execute

    spec = load_taskspec(a.taskspec)
    if a.endpoint:
        spec.sut.endpoint = a.endpoint
    runs = load_runs(a.runs) if a.runs else None
    cases = None
    if a.cases:                      # e.g. try cases.draft.jsonl before approving it
        from .schema import load_cases

        cases = load_cases(a.cases)
    if a.only_with_runs and runs is not None:   # a sample of imported traces: do not fail the cases nobody ran
        from .schema import load_cases

        cases = cases if cases is not None else load_cases(spec.resolve(spec.dataset))
        have = {r.case_id for r in runs}
        print(f"scoring {sum(c.id in have for c in cases)} of {len(cases)} cases: the rest have no run")
        cases = [c for c in cases if c.id in have]
    store, lookup = _calibration_lookup(a.hitl)
    out = execute(spec, cases=cases, runs=runs, endpoints=load_endpoints(a.endpoints), with_judges=not a.no_judges, calibration=lookup, limit=a.limit)
    d = write_outputs(out, a.out or f"out/{spec.id}")
    if a.hitl:
        from .hitl import LabelStore

        n = (store or LabelStore(a.hitl)).add_judged(spec.id, out.results, out.cases, out.runs)
        print(f"queued {n} judged results for human review in {a.hitl}")
    print(markdown(out.summary))
    print(f"wrote {d}/summary.json, results.jsonl, runs.jsonl, junit.xml, report.md")
    return out.summary["exit_code"]


def cmd_validate(a) -> int:
    spec = load_taskspec(a.taskspec)
    rows = read_jsonl(spec.resolve(spec.dataset))
    problems = validate_cases(rows, spec.task)
    for p in problems:
        print(f"{p['level'].upper()} {p['case']}: {p['msg']}")
    print(f"{len(rows)} cases, {len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_init(a) -> int:
    d = Path(a.dir) / a.name
    if d.exists() and any(d.iterdir()):
        print(f"{d} already exists and is not empty", file=sys.stderr)
        return 1
    d.mkdir(parents=True, exist_ok=True)
    for name, text in scaffold(a.name, a.task, a.scenario, a.endpoint, a.judge_endpoint).items():
        (d / name).write_text(text, encoding="utf-8")
    example = Path(__file__).parent / "data" / "case_examples.json"
    examples = json.loads(example.read_text(encoding="utf-8"))
    key = a.scenario if a.scenario != "model" else a.task
    write_jsonl(d / "cases.jsonl", examples.get(key) or examples.get(a.task) or examples["qa.closed"])
    print(f"created {d}/taskspec.yaml and cases.jsonl. Next: edit cases.jsonl, then `aief validate {d}/taskspec.yaml`")
    return 0


def cmd_ingest(a) -> int:
    from .ingest import DOC_EXT, TABLE_EXT, ingest_inbox, ingest_usecase

    endpoints = load_endpoints(a.endpoints)
    if a.endpoint and a.endpoint not in endpoints:
        print(f"endpoint '{a.endpoint}' is not defined. Known: {', '.join(endpoints)}", file=sys.stderr)
        return 1
    opts = dict(task=a.task, target_lang=a.target_lang, per_passage=a.per_passage, max_cases=a.max_cases, refresh=a.refresh or None)
    raw = lambda d: sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in TABLE_EXT | DOC_EXT and f.name.lower() != "readme.md")
    is_inbox = lambda d: d.name == "inbox" or any(x.is_dir() and raw(x) for x in d.iterdir())
    reports = []
    for path in map(Path, a.paths or ["inbox"]):
        if not path.exists():
            print(f"{path} does not exist", file=sys.stderr)
            return 1
        if path.is_file() or (not is_inbox(path) and raw(path)):   # one file, or a folder of raw files = one use case
            files = [path] if path.is_file() else raw(path)
            name = a.usecase or (path.stem if path.is_file() else path.name)
            reports.append(ingest_usecase(name, files, Path(a.out), endpoint=endpoints[a.endpoint] if a.endpoint else None,
                                          **{k: v for k, v in opts.items() if v is not None}))
        else:                                           # an inbox: every sub-folder is a use case
            reports += ingest_inbox(path, Path(a.out), endpoints, a.endpoint, **opts)
    if not reports:
        print("nothing to ingest: put files in inbox/<usecase>/ (csv, tsv, jsonl, json, xlsx, txt, md)")
        return 0
    for r in reports:
        print(f"{r.usecase}: task={r.task} new={r.new} kept={r.kept_draft} approved_already={r.already_approved} "
              f"dropped={len(r.dropped)} flagged={len(r.flagged)} problems={len(r.problems)} -> {a.out}/{r.usecase}/ingest_report.md")
        for n in r.notes:
            print(f"   note: {n}")
    return 0


def cmd_import(a) -> int:
    from .importers import IMPORTERS
    from .schema import load_cases

    missing = [p for p in a.paths if not Path(p).exists()]
    if missing:
        print(f"{missing[0]} does not exist", file=sys.stderr)
        return 1
    cases = load_cases(a.cases) if a.cases else None
    try:
        rep = IMPORTERS[a.source].import_traces(a.paths, cases=cases, case_attrs=a.case_attr or ["aief.case_id"], system=a.system, run_id=a.run_id,
                                                keep_control_tools=a.keep_control_tools, emit_cases=bool(a.emit_cases), usecase=a.usecase,
                                                handoff_tools=[*IMPORTERS[a.source].DEFAULT_HANDOFF_TOOLS, *(a.handoff_tool or [])])
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    out = Path(a.out)
    write_jsonl(out, rep.runs)
    (out.parent / "import_report.md").write_text(rep.markdown(), encoding="utf-8")
    if a.emit_cases and rep.draft_cases:
        dest = Path(a.emit_cases)
        have = {c["id"] for c in read_jsonl(dest)} if dest.exists() else set()
        write_jsonl(dest, [*(read_jsonl(dest) if dest.exists() else []), *[c for c in rep.draft_cases if c["id"] not in have]])
    graded = sum(1 for r in rep.runs if r.output)
    print(f"{rep.traces} traces -> {len(rep.runs)} runs in {out} ({rep.by_attribute} matched by attribute, {rep.by_input} by input, "
          f"{len(rep.unmatched)} unmatched; {graded} with an output to grade)")
    if a.emit_cases:
        print(f"   {len(rep.draft_cases)} draft case(s) -> {a.emit_cases}: inputs only, add expectations before approving")
    for k, v in rep.notes.items():
        print(f"   note: {k} ({v} trace(s))")
    print(f"   report: {out.parent / 'import_report.md'}")
    return 0 if rep.runs else 1


def cmd_approve(a) -> int:
    from .ingest import approve

    if not a.all and not a.ids:
        print("say which drafts: --all, or --ids id1,id2", file=sys.stderr)
        return 1
    r = approve(Path(a.usecase_dir), a.reviewer, None if a.all else [i for i in a.ids.split(",") if i], a.allow_flagged)
    print(f"approved {r['approved']} (golden dataset now {r['golden_total']} cases), {r['remaining_drafts']} draft(s) left")
    for x in r["refused"]:
        print(f"   not approved {x['id']}: {x['why']}")
    for i in r["unknown_ids"]:
        print(f"   no draft with id {i}")
    return 0 if r["approved"] or not (r["refused"] or r["unknown_ids"]) else 1


def cmd_export(a) -> int:
    from .adapters import ADAPTERS
    from .schema import load_cases

    spec = load_taskspec(a.taskspec)
    cases = load_cases(spec.resolve(spec.dataset))
    runs_path = a.runs or (spec.resolve(spec.sut.runs) if spec.sut.runs else None)
    runs = load_runs(runs_path) if runs_path and Path(runs_path).exists() else []
    targets = [t for t in (a.to.split(",") if a.to else spec.frameworks) if t]
    for t in targets:
        if t not in ADAPTERS:
            print(f"unknown framework '{t}'. Known: {', '.join(ADAPTERS)}", file=sys.stderr)
            return 1
        d = Path(a.out or f"out/{spec.id}/export") / t
        d.mkdir(parents=True, exist_ok=True)
        files = ADAPTERS[t].export(spec, cases, runs)
        for name, text in files.items():
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            (d / name).write_text(text, encoding="utf-8")
        print(f"{t}: wrote {', '.join(files)} to {d}")
    return 0


def cmd_compare(a) -> int:
    from .report import compare

    base = [Result.model_validate(r) for r in read_jsonl(a.base)]
    cand = [Result.model_validate(r) for r in read_jsonl(a.candidate)]
    r = compare(base, cand, a.metric)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if r.get("n") and a.max_regression is not None and -r["delta"] > a.max_regression:
        return 1
    return 0


def cmd_calibrate(a) -> int:
    from .hitl import LabelStore, Thresholds

    store = LabelStore(a.db)
    th = Thresholds(kappa_min=a.kappa_min, tnr_min=a.tnr_min, tpr_min=a.tpr_min, min_items=a.min_items)
    ok = True
    for m in ([a.metric] if a.metric else store.metrics()):
        c = store.calibration(m, th)
        ok &= c.trusted
        k = "-" if c.kappa is None else f"{c.kappa:.2f} ({c.band})"
        print(f"{m}: n={c.n} kappa={k} TPR={c.tpr} TNR={c.tnr} -> {'TRUSTED: may block merges' if c.trusted else 'NOT trusted: warn only'}")
        for b in c.blockers:
            print(f"   - {b}")
    return 0 if ok else 3


def cmd_catalog(a) -> int:
    from .adapters import ADAPTERS
    from .metrics import catalog

    if a.what == "tasks":
        for t in TAXONOMY.values():
            print(f"{t['id']:28} wave {t['wave']}  {t['title']} / {t['title_zh']}")
    elif a.what == "metrics":
        for m in catalog():
            print(f"{m['group']:14} {m['name']:24} {m['doc']}")
    else:
        for n, ad in ADAPTERS.items():
            print(f"{n:10} {ad.kind:8} scenarios={','.join(sorted(ad.scenarios))}  {ad.title}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    uvicorn.run("aief.server.app:app", host=a.host, port=a.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aief", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run"); s.set_defaults(fn=cmd_run)
    s.add_argument("taskspec"); s.add_argument("--endpoint"); s.add_argument("--runs"); s.add_argument("--out")
    s.add_argument("--endpoints", default=None); s.add_argument("--no-judges", action="store_true")
    s.add_argument("--limit", type=int); s.add_argument("--hitl", help="SQLite label store: queue judged results and enforce judge gates only when calibrated")
    s.add_argument("--cases", help="score this case file instead of the taskspec's dataset, e.g. cases.draft.jsonl")
    s.add_argument("--only-with-runs", action="store_true", help="with --runs: score only the cases that have a run (a sample of imported traces)")

    s = sub.add_parser("ingest", help="turn raw files into draft cases"); s.set_defaults(fn=cmd_ingest)
    s.add_argument("paths", nargs="*", help="inbox folder (default: inbox), a folder of raw files, or one file")
    s.add_argument("--usecase", help="use case name when the path is a file or a plain folder")
    s.add_argument("--task", choices=list(TAXONOMY), help="override the task inferred from the columns")
    s.add_argument("--endpoint", help="model endpoint that drafts cases from documents or from inputs without answers")
    s.add_argument("--endpoints", default=None); s.add_argument("--out", default="usecases"); s.add_argument("--target-lang")
    s.add_argument("--per-passage", type=int, default=2); s.add_argument("--max-cases", type=int, default=200)
    s.add_argument("--refresh", action="store_true", help="regenerate drafts that already exist (hand edits to them are lost)")

    s = sub.add_parser("import", help="turn outside records of what a system did into runs.jsonl"); s.set_defaults(fn=cmd_import)
    s.add_argument("paths", nargs="+", help="trace files or folders: OTLP/JSON or SDK span JSON (.json, .jsonl, .ndjson)")
    s.add_argument("--from", dest="source", default="otel", choices=["otel"])
    s.add_argument("--out", default="out/otel/runs.jsonl"); s.add_argument("--cases", help="golden dataset to match traces against")
    s.add_argument("--case-attr", action="append", help="span attribute that holds the case id (default: aief.case_id); repeatable")
    s.add_argument("--system", help="name to record as the system under test"); s.add_argument("--run-id", default="otel")
    s.add_argument("--emit-cases", metavar="FILE", help="write input-only draft cases for traces that match no case")
    s.add_argument("--usecase", default="otel", help="prefix for the ids of emitted draft cases")
    s.add_argument("--handoff-tool", action="append", metavar="NAME", help="tool that only passes control to another agent, * as wildcard; repeatable (default: handoff_to_agent, transfer_to_*)")
    s.add_argument("--keep-control-tools", action="store_true", help="also list agent transfers and skill loads as tool calls")

    s = sub.add_parser("approve", help="promote reviewed drafts to the golden dataset"); s.set_defaults(fn=cmd_approve)
    s.add_argument("usecase_dir"); s.add_argument("--reviewer", required=True); s.add_argument("--all", action="store_true")
    s.add_argument("--ids"); s.add_argument("--allow-flagged", action="store_true")

    s = sub.add_parser("validate"); s.set_defaults(fn=cmd_validate); s.add_argument("taskspec")

    s = sub.add_parser("init"); s.set_defaults(fn=cmd_init)
    s.add_argument("name"); s.add_argument("--task", required=True, choices=list(TAXONOMY))
    s.add_argument("--scenario", default="model", choices=["model", "rag", "agent", "multi_agent", "skill"])
    s.add_argument("--dir", default="usecases"); s.add_argument("--endpoint", default="mock"); s.add_argument("--judge-endpoint", default="mock")

    s = sub.add_parser("export"); s.set_defaults(fn=cmd_export)
    s.add_argument("taskspec"); s.add_argument("--to"); s.add_argument("--runs"); s.add_argument("--out")

    s = sub.add_parser("compare"); s.set_defaults(fn=cmd_compare)
    s.add_argument("base"); s.add_argument("candidate"); s.add_argument("--metric", required=True)
    s.add_argument("--max-regression", type=float, help="exit 1 when the pass rate drops by more than this (0.05 = 5 points)")

    s = sub.add_parser("calibrate"); s.set_defaults(fn=cmd_calibrate)
    s.add_argument("--db", default="out/hitl.sqlite"); s.add_argument("--metric")
    s.add_argument("--kappa-min", type=float, default=0.60); s.add_argument("--tnr-min", type=float, default=0.70)
    s.add_argument("--tpr-min", type=float, default=0.80); s.add_argument("--min-items", type=int, default=30)

    s = sub.add_parser("catalog"); s.set_defaults(fn=cmd_catalog); s.add_argument("what", choices=["tasks", "metrics", "adapters"])

    s = sub.add_parser("serve"); s.set_defaults(fn=cmd_serve)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
