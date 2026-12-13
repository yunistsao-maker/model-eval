"""Everything the UI needs in one JSON document.

The server returns it from /api/bootstrap; scripts/build_demo.py writes it to dist/bundle.json so the same
page also works as a static demo with no backend (offline mock data, clearly labelled).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import __version__
from ..adapters import ADAPTERS
from ..hitl import Thresholds
from ..judge import JUDGES
from ..metrics import catalog
from ..providers import load_endpoints
from ..runner import execute
from ..schema import read_jsonl
from ..spec import TaskSpec, load_taskspec
from ..taxonomy import SCENARIOS, TAXONOMY

SAMPLE_ANNOTATOR = "sample-sme"


def usecase_dirs(root: str | Path = "usecases") -> list[Path]:
    return sorted(p.parent for p in Path(root).glob("*/taskspec.yaml"))


def applicable(spec: TaskSpec) -> list[str]:
    names = [n for n, a in ADAPTERS.items() if spec.scenario in a.scenarios]
    return sorted(names, key=lambda n: (n not in spec.frameworks, list(ADAPTERS).index(n)))


def run_usecase(d: Path, preview_cases: int | None = None) -> dict[str, Any]:
    spec = load_taskspec(d / "taskspec.yaml")
    out = execute(spec, endpoints=load_endpoints())
    exports = {}
    for name in applicable(spec):
        cases = out.cases[:preview_cases] if preview_cases else out.cases
        exports[name] = ADAPTERS[name].export(spec, cases, [r for r in out.runs if r.case_id in {c.id for c in cases}])
    dump = lambda xs: [x.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True) for x in xs]
    return {"id": spec.id, "title": spec.title, "task": spec.task, "scenario": spec.scenario, "sut_mode": spec.sut.mode,
            "endpoint": spec.sut.endpoint, "system": spec.sut.system, "prompt": spec.sut.prompt,
            "taskspec_yaml": (d / "taskspec.yaml").read_text(encoding="utf-8"),
            "cases": read_jsonl(d / spec.dataset), "runs": dump(out.runs), "results": dump(out.results), "summary": out.summary,
            "frameworks": applicable(spec), "exports": exports, "export_preview_cases": preview_cases, "_out": out}


def sample_human_label(case, results) -> str | None:
    """Sample 'human' label for the demo: the deterministic anchor (contains_required) stands in for an SME."""
    r = next((x for x in results if x.case_id == case.id and x.metric == "contains_required"), None)
    return None if r is None or r.passed is None else ("PASS" if r.passed else "FAIL")


def build(root: str | Path = "usecases", preview_cases: int | None = 3, mode: str = "demo") -> dict[str, Any]:
    usecases, hitl_items, load_errors = [], [], []
    for d in usecase_dirs(root):
        try:
            u = run_usecase(d, preview_cases)
        except FileNotFoundError as e:        # typically drafts only: cases.jsonl appears after `aief approve`
            load_errors.append({"id": d.name, "error": f"no approved cases yet ({Path(str(e.filename or e)).name} is missing); run aief approve"})
            continue
        except Exception as e:                # one broken taskspec must not take the whole UI down
            load_errors.append({"id": d.name, "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        out = u.pop("_out")
        if u["id"] == "qa-open-helpdesk":
            cmap = {c.id: c for c in out.cases}
            rmap = {r.case_id: r for r in out.runs}
            for res in out.results:
                if not res.judge:
                    continue
                c, r = cmap[res.case_id], rmap[res.case_id]
                n = int(res.case_id.split("-")[-1])
                hitl_items.append({"id": f"{u['id']}:{res.case_id}:0:{res.metric}", "suite": u["id"], "case_id": res.case_id, "metric": res.metric,
                                   "judge": res.judge, "judge_label": res.label, "judge_reason": res.reason, "input": c.input,
                                   "output": r.output, "reference": c.reference.answer or "",
                                   # the first 28 cases carry a sample reviewer label so the screen opens with numbers
                                   "sample_label": sample_human_label(c, out.results) if n <= 28 else None})
        usecases.append(u)
    return {
        "version": __version__, "mode": mode,
        "taxonomy": list(TAXONOMY.values()), "scenarios": SCENARIOS, "metrics": catalog(),
        "judges": {k: {"criterion": v["criterion"], "version": v["version"]} for k, v in JUDGES.items()},
        "adapters": [a.describe() for a in ADAPTERS.values()],
        "endpoints": [e.public() for e in load_endpoints().values()],
        "usecases": usecases, "load_errors": load_errors,
        "hitl": {"items": hitl_items, "sample_annotator": SAMPLE_ANNOTATOR, "thresholds": Thresholds().__dict__},
    }
