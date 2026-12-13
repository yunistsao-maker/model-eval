"""Local web UI and API:  aief serve  ->  http://127.0.0.1:8000

Bind to localhost. The API can call your model endpoints with the credentials of the process that runs
it, so do not expose it on a shared network without putting authentication in front.
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..adapters import ADAPTERS
from ..hitl import LabelStore, Thresholds
from ..judge import LLMJudge
from ..providers import EndpointConfig, endpoint_from_dict, load_endpoints
from ..report import summarize
from ..runner import execute, generate_run, score_case
from ..schema import Case, Run, validate_cases
from ..spec import TaskSpec
from . import bundle as B

ROOT = Path(os.environ.get("AIEF_USECASES", "usecases"))
STATIC = Path(__file__).parent / "static"

_endpoints: dict[str, EndpointConfig] = load_endpoints()
_store = LabelStore(os.environ.get("AIEF_HITL_DB", "out/hitl.sqlite"))
_bundle: dict[str, Any] | None = None


def _spec(yaml_text: str) -> TaskSpec:
    try:
        spec = TaskSpec.model_validate(yaml.safe_load(yaml_text))
    except Exception as e:
        raise HTTPException(422, f"taskspec: {e}")
    spec.base_dir = str(ROOT / spec.id)
    return spec


def _seed_sample() -> None:
    """First start with an empty store: load the sample review set so the calibration screen is not blank."""
    if _store.progress()["items"] or os.environ.get("AIEF_NO_SAMPLE"):
        return
    d = ROOT / "qa-open-helpdesk"
    if not d.exists():
        return
    u = B.run_usecase(d)
    out = u["_out"]
    _store.add_judged(out.spec.id, out.results, out.cases, out.runs)
    for c in out.cases:
        lab = B.sample_human_label(c, out.results)
        if lab and int(c.id.split("-")[-1]) <= 28:
            for m in ("judge.correctness", "judge.completeness"):
                _store.add_label(f"{out.spec.id}:{c.id}:0:{m}", B.SAMPLE_ANNOTATOR, lab, "sample label (deterministic anchor)")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _seed_sample()
    yield


app = FastAPI(title="ai-app-eval-framework", version="0.1.0", lifespan=_lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    # The same page doubles as the static demo; this attribute tells it a live API is behind it.
    return (STATIC / "index.html").read_text(encoding="utf-8").replace('<html lang="en">', '<html lang="en" data-mode="server">', 1)


@app.get("/api/bootstrap")
def bootstrap() -> dict[str, Any]:
    global _bundle
    if _bundle is None:
        _bundle = B.build(ROOT, preview_cases=None, mode="server")
    _bundle["endpoints"] = [e.public() for e in _endpoints.values()]
    _bundle["hitl"]["items"] = []          # server mode reads the queue from the label store instead
    return _bundle


class EndpointIn(BaseModel):
    name: str
    config: dict[str, Any]


@app.post("/api/endpoints")
def add_endpoint(body: EndpointIn) -> dict[str, Any]:
    """Register an endpoint for this server session. Takes the NAME of the key variable, never a key."""
    try:
        _endpoints[body.name] = endpoint_from_dict(body.name, body.config)
    except (TypeError, ValueError) as e:
        raise HTTPException(422, str(e))
    return _endpoints[body.name].public()


class SampleIn(BaseModel):
    taskspec_yaml: str
    case: dict[str, Any]
    endpoint: str | None = None
    output: str | None = None          # supply an output to score it without calling a model
    run: dict[str, Any] | None = None  # or a whole run (retrieved passages, tool calls, hand-offs) from your app
    with_judges: bool = True


@app.post("/api/sample")
def sample(body: SampleIn) -> dict[str, Any]:
    """Send one case to the endpoint (or score a pasted output) and return the run and its results."""
    spec = _spec(body.taskspec_yaml)
    case = Case.model_validate(body.case)
    case.task = case.task or spec.task
    ep_name = body.endpoint or spec.sut.endpoint
    if ep_name not in _endpoints:
        raise HTTPException(404, f"endpoint '{ep_name}' is not configured")
    if body.run is not None:
        run = Run.model_validate({**body.run, "case_id": case.id})
    elif body.output is not None:
        run = Run(case_id=case.id, output=body.output, system="pasted output")
    else:
        run = generate_run(spec, case, _endpoints[ep_name])
    judges = [LLMJudge(j.name.removeprefix("judge."), _endpoints[j.endpoint], j.criterion)
              for j in spec.judges if j.endpoint in _endpoints] if body.with_judges else []
    results = score_case(spec, case, run, judges)
    return {"run": run.model_dump(exclude_none=True), "results": [r.model_dump() for r in results]}


class RunIn(BaseModel):
    taskspec_yaml: str
    cases: list[dict[str, Any]] | None = None
    runs: list[dict[str, Any]] | None = None
    endpoint: str | None = None
    with_judges: bool = True
    queue_for_review: bool = False


@app.post("/api/run")
def run_suite(body: RunIn) -> dict[str, Any]:
    spec = _spec(body.taskspec_yaml)
    if body.endpoint:
        spec.sut.endpoint = body.endpoint
    try:
        out = execute(spec, cases=[Case.model_validate(c) for c in body.cases] if body.cases is not None else None,
                      runs=[Run.model_validate(r) for r in body.runs] if body.runs is not None else None,
                      endpoints=_endpoints, with_judges=body.with_judges, calibration=lambda m: _store.calibration(m).trusted)
    except (KeyError, FileNotFoundError, ValueError) as e:
        raise HTTPException(422, str(e))
    if body.queue_for_review:
        _store.add_judged(spec.id, out.results, out.cases, out.runs)
    dump = lambda xs: [x.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True) for x in xs]
    return {"summary": out.summary, "results": dump(out.results), "runs": dump(out.runs)}


class ValidateIn(BaseModel):
    task: str
    jsonl: str


@app.post("/api/validate")
def validate(body: ValidateIn) -> dict[str, Any]:
    rows, problems = [], []
    for n, line in enumerate(body.jsonl.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            problems.append({"case": f"line {n}", "level": "error", "msg": f"invalid JSON: {e.msg}"})
    return {"cases": len(rows), "problems": problems + validate_cases(rows, body.task)}


class ExportIn(BaseModel):
    taskspec_yaml: str
    framework: str
    cases: list[dict[str, Any]]
    runs: list[dict[str, Any]] = []


@app.post("/api/export")
def export(body: ExportIn) -> dict[str, str]:
    if body.framework not in ADAPTERS:
        raise HTTPException(404, f"unknown framework '{body.framework}'")
    return ADAPTERS[body.framework].export(_spec(body.taskspec_yaml), [Case.model_validate(c) for c in body.cases],
                                           [Run.model_validate(r) for r in body.runs])


# ---- human-in-the-loop judge calibration ---------------------------------------------------------

@app.get("/api/hitl/state")
def hitl_state(metric: str | None = None, annotator: str = "me", kappa_min: float = 0.6, tnr_min: float = 0.7,
               tpr_min: float = 0.8, min_items: int = 30, min_per_class: int = 10) -> dict[str, Any]:
    metrics = _store.metrics()
    metric = metric or (metrics[0] if metrics else None)
    th = Thresholds(kappa_min, tpr_min, tnr_min, min_items, min_per_class)
    return {"metrics": metrics, "metric": metric, "progress": _store.progress(), "judge_pass_rate": _store.judge_pass_rate(metric) if metric else None,
            "calibration": _store.calibration(metric, th).to_dict() if metric else None,
            "queue": _store.queue(annotator, metric, limit=50, blind=True) if metric else [],
            "disagreements": _store.disagreements(metric) if metric else []}


class LabelIn(BaseModel):
    item_id: str
    annotator: str
    label: str
    note: str = ""


@app.post("/api/hitl/label")
def hitl_label(body: LabelIn) -> dict[str, Any]:
    try:
        return _store.add_label(body.item_id, body.annotator, body.label, body.note)
    except KeyError:
        raise HTTPException(404, "unknown item")
    except ValueError as e:
        raise HTTPException(422, str(e))
