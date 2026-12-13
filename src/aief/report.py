"""Summaries, gates and report files (summary.json, results.jsonl, junit.xml, report.md)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape, quoteattr

from .schema import Case, Result, Run, write_jsonl
from .stats import classification_report, mcnemar_midp, percentile, spearman, wilson

EXIT_OK, EXIT_BLOCK, EXIT_WARN = 0, 1, 3   # 3 = only warnings failed: CI can mark the job "allowed to fail"


def summarize(spec, cases: list[Case], runs: list[Run], results: list[Result],
              calibration: Callable[[str], bool] | None = None) -> dict[str, Any]:
    cmap = {c.id: c for c in cases}
    by_metric: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_metric[r.metric].append(r)

    metrics: dict[str, Any] = {}
    for name, rs in by_metric.items():
        scored = [r for r in rs if r.score is not None]
        judged = [r for r in scored if r.passed is not None]
        m: dict[str, Any] = {"n": len(scored), "skipped": len(rs) - len(scored),
                             "mean": sum(r.score for r in scored) / len(scored) if scored else None,
                             "is_judge": any(r.judge for r in rs), "judge": next((r.judge for r in rs if r.judge), None)}
        if judged:
            k = sum(1 for r in judged if r.passed)
            m["pass_rate"], m["ci95"] = k / len(judged), list(wilson(k, len(judged)))
        if spec.trials > 1 and judged:      # pass^k: a case counts only if every trial passed
            per_case: dict[str, list[bool]] = defaultdict(list)
            for r in judged:
                per_case[r.case_id].append(bool(r.passed))
            m["pass_all_trials"] = sum(all(v) for v in per_case.values()) / len(per_case)
        if m["is_judge"]:
            m["calibrated"] = bool(calibration and calibration(name))
            m["unparsed"] = sum(1 for r in rs if r.label == "__unparsed__")
        metrics[name] = m

    # classification aggregates from the first metric that carries a predicted label
    agg: dict[str, Any] = {}
    label_metric = next((n for n, rs in by_metric.items() if not metrics[n]["is_judge"]
                         and any(r.label is not None for r in rs) and any(cmap[r.case_id].reference.label for r in rs if r.case_id in cmap)), None)
    if label_metric:
        from .metrics.text import normalize
        pairs = [(normalize(cmap[r.case_id].reference.label), r.label) for r in by_metric[label_metric]
                 if r.case_id in cmap and cmap[r.case_id].reference.label is not None and r.label is not None]
        pos = normalize(spec.positive_label) if spec.positive_label else None
        agg = classification_report(pairs, pos)
        agg["from_metric"] = label_metric
        if agg:
            from .hitl.kappa import cohen_kappa
            agg["kappa_vs_gold"] = cohen_kappa([g for g, _ in pairs], [p for _, p in pairs])["kappa"]
    score_pairs = [(cmap[r.case_id].reference.score, float(r.label)) for r in by_metric.get("score_abs_error", [])
                   if r.case_id in cmap and cmap[r.case_id].reference.score is not None and _is_num(r.label)]
    if len(score_pairs) >= 3:
        from .hitl.kappa import cohen_kappa
        order = [str(x) for x in sorted({v for p in score_pairs for v in p})]
        agg["spearman"] = spearman([a for a, _ in score_pairs], [b for _, b in score_pairs])
        agg["weighted_kappa"] = cohen_kappa([str(a) for a, _ in score_pairs], [str(b) for _, b in score_pairs], "quadratic", order)["kappa"]

    lat = [r.usage.latency_ms for r in runs if r.usage.latency_ms]
    costs = [r.usage.cost_usd for r in runs if r.usage.cost_usd is not None]
    ops = {"runs": len(runs), "errors": sum(1 for r in runs if r.error),
           "latency_p50_ms": percentile(lat, 0.5), "latency_p95_ms": percentile(lat, 0.95),
           "input_tokens": sum(r.usage.input_tokens for r in runs), "output_tokens": sum(r.usage.output_tokens for r in runs),
           "cost_usd": sum(costs) if costs else None,
           "steps_mean": (sum(len(r.tool_calls) for r in runs) / len(runs)) if runs and any(r.tool_calls for r in runs) else None}

    slices: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for name, rs in by_metric.items():
        buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in rs:
            if r.score is not None and r.case_id in cmap:
                for k, v in cmap[r.case_id].tags.items():
                    buckets[(k, v)].append(r.score)
        for (k, v), xs in buckets.items():
            slices[f"{k}={v}"][name] = {"n": len(xs), "mean": sum(xs) / len(xs)}

    gates = []
    for g in spec.gates:
        value = _gate_value(g.metric, metrics, agg, ops)
        ok = value is not None and (g.min is None or value >= g.min) and (g.max is None or value <= g.max)
        level, note = g.level, ""
        if metrics.get(g.metric, {}).get("is_judge") and not metrics[g.metric].get("calibrated") and level == "block":
            level, note = "warn", "judge not calibrated against human labels yet: reported, not enforced"
        gates.append({"metric": g.metric, "value": value, "min": g.min, "max": g.max, "configured_level": g.level,
                      "level": level, "passed": ok, "note": note if value is not None else "no value: metric did not run"})
    failed_block = any(not g["passed"] and g["level"] == "block" for g in gates)
    failed_warn = any(not g["passed"] and g["level"] == "warn" for g in gates)
    return {"suite": spec.id, "task": spec.task, "scenario": spec.scenario, "cases": len(cases), "trials": spec.trials,
            "metrics": metrics, "aggregates": agg, "ops": ops, "slices": {k: dict(v) for k, v in slices.items()},
            "gates": gates, "exit_code": EXIT_BLOCK if failed_block else EXIT_WARN if failed_warn else EXIT_OK}


def _is_num(s: str | None) -> bool:
    try:
        float(s)  # type: ignore[arg-type]
        return True
    except (TypeError, ValueError):
        return False


def _gate_value(name: str, metrics: dict, agg: dict, ops: dict) -> float | None:
    if name in metrics:
        return metrics[name].get("mean")      # for pass/fail metrics the mean is the pass rate
    if name in agg and isinstance(agg[name], (int, float)):
        return agg[name]
    return ops.get(name)


def compare(base: list[Result], cand: list[Result], metric: str) -> dict[str, Any]:
    """Paired comparison on the same cases: model A vs B, with-skill vs no-skill, multi-agent vs single agent."""
    key = lambda r: (r.case_id, r.trial)
    b = {key(r): r.passed for r in base if r.metric == metric and r.passed is not None}
    c = {key(r): r.passed for r in cand if r.metric == metric and r.passed is not None}
    shared = sorted(set(b) & set(c))
    if not shared:
        return {"metric": metric, "n": 0}
    b_only = sum(1 for k in shared if b[k] and not c[k])     # regressions
    c_only = sum(1 for k in shared if c[k] and not b[k])     # fixes
    pb, pc = sum(b[k] for k in shared) / len(shared), sum(c[k] for k in shared) / len(shared)
    return {"metric": metric, "n": len(shared), "base_pass_rate": pb, "candidate_pass_rate": pc, "delta": pc - pb,
            "regressions": b_only, "fixes": c_only, "mcnemar_midp": mcnemar_midp(b_only, c_only),
            "regressed_cases": [k[0] for k in shared if b[k] and not c[k]]}


def write_outputs(out, directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "runs.jsonl", out.runs)
    write_jsonl(d / "results.jsonl", out.results)
    (d / "summary.json").write_text(json.dumps(out.summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "junit.xml").write_text(junit(out), encoding="utf-8")
    (d / "report.md").write_text(markdown(out.summary), encoding="utf-8")
    return d


def junit(out) -> str:
    """One testcase per (case, metric). GitLab and GitHub render this in the merge request."""
    rows, fails = [], 0
    for r in out.results:
        if r.passed is None:
            continue
        body = ""
        if not r.passed:
            fails += 1
            body = f"<failure message={quoteattr(r.reason[:200])}>{escape(r.reason)}</failure>"
        rows.append(f'  <testcase classname={quoteattr(out.spec.id + "." + r.metric)} name={quoteattr(f"{r.case_id}#{r.trial}")}>{body}</testcase>')
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<testsuite name={quoteattr(out.spec.id)} tests="{len(rows)}" failures="{fails}">\n'
            + "\n".join(rows) + "\n</testsuite>\n")


def markdown(s: dict[str, Any]) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = [f"# {s['suite']}", "", f"Task `{s['task']}`, scenario `{s['scenario']}`, {s['cases']} cases x {s['trials']} trial(s).", "",
             "| Metric | n | Mean | Pass rate | 95% CI | Kind |", "| --- | --- | --- | --- | --- | --- |"]
    for name, m in s["metrics"].items():
        ci = f"{m['ci95'][0]:.2f}-{m['ci95'][1]:.2f}" if m.get("ci95") else "-"
        kind = ("judge, calibrated" if m.get("calibrated") else "judge, NOT calibrated") if m["is_judge"] else "deterministic"
        lines.append(f"| {name} | {m['n']} | {f(m['mean'])} | {f(m.get('pass_rate'))} | {ci} | {kind} |")
    a = s["aggregates"]
    if a.get("accuracy") is not None:
        lines += ["", f"Classification (from `{a['from_metric']}`): accuracy {f(a['accuracy'])}, macro-F1 {f(a['macro_f1'])}"
                  + (f", F1 {f(a['f1'])}, MCC {f(a['mcc'])}" if "f1" in a else "") + f", kappa vs gold {f(a.get('kappa_vs_gold'))}."]
    o = s["ops"]
    lines += ["", f"Latency p50 {f(o['latency_p50_ms'])} ms, p95 {f(o['latency_p95_ms'])} ms; tokens in/out {o['input_tokens']}/{o['output_tokens']}; "
              f"cost {f(o['cost_usd'])} USD; run errors {o['errors']}.", "", "| Gate | Value | Bound | Level | Result |", "| --- | --- | --- | --- | --- |"]
    for g in s["gates"]:
        bound = " ".join(filter(None, [f">= {g['min']}" if g["min"] is not None else "", f"<= {g['max']}" if g["max"] is not None else ""]))
        lines.append(f"| {g['metric']} | {f(g['value'])} | {bound} | {g['level']} | {'pass' if g['passed'] else 'FAIL'} {g['note']} |")
    return "\n".join(lines) + "\n"
