"""Run a taskspec: produce runs (or load them), score every case, summarise, decide gates."""
from __future__ import annotations

import json
import re
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .judge import LLMJudge
from .metrics import run_metric
from .providers import EndpointConfig, get_provider, load_endpoints
from .report import summarize
from .schema import Case, Result, Retrieved, Run, ToolCall, Usage, load_cases, load_runs
from .spec import TaskSpec


def render(template: str, mapping: dict[str, Any]) -> str:
    """Replace {key} for known keys only, so JSON examples with braces in a prompt are left alone."""
    return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: str(mapping[m.group(1)]) if m.group(1) in mapping else m.group(0), template)


@dataclass
class EvalOutput:
    spec: TaskSpec
    cases: list[Case]
    runs: list[Run]
    results: list[Result]
    summary: dict[str, Any] = field(default_factory=dict)


def generate_run(spec: TaskSpec, case: Case, endpoint: EndpointConfig, trial: int = 0, run_id: str = "local") -> Run:
    """Call the model endpoint for one case. Used by the batch runner and by the UI playground."""
    prompt = render(spec.sut.prompt, {"input": case.input or "", **case.vars})
    run = Run(case_id=case.id, run_id=run_id, trial=trial, system=f"{endpoint.name}:{endpoint.model}")
    try:
        resp = get_provider(endpoint).generate(prompt, spec.sut.system, case=case)
        run.output = resp.text
        run.usage = Usage(input_tokens=resp.input_tokens, output_tokens=resp.output_tokens, latency_ms=resp.latency_ms,
                          cost_usd=endpoint.cost(resp.input_tokens, resp.output_tokens))
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"
    return run


def _http_run(spec: TaskSpec, case: Case, trial: int, run_id: str) -> Run:
    req = urllib.request.Request(spec.sut.url or "", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"case_id": case.id, "input": case.input, "vars": case.vars, "turns": case.turns}).encode())
    run = Run(case_id=case.id, run_id=run_id, trial=trial, system=spec.sut.url or "http")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read().decode("utf-8"))
        run.output = d.get("output", "")
        run.retrieved = [Retrieved.model_validate(x) for x in d.get("retrieved", [])]
        run.tool_calls = [ToolCall.model_validate(x) for x in d.get("tool_calls", [])]
        run.handoffs, run.skills_loaded = d.get("handoffs", []), d.get("skills_loaded", [])
        run.trace_id, run.usage = d.get("trace_id"), Usage.model_validate(d.get("usage", {}))
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"
    return run


def score_case(spec: TaskSpec, case: Case, run: Run, judges: list[LLMJudge] | None = None) -> list[Result]:
    if run.error:
        return [Result(case_id=case.id, run_id=run.run_id, trial=run.trial, metric="run_ok", score=0.0, passed=False, reason=run.error)]
    out = [run_metric(m.name, case, run, m.params, m.threshold) for m in spec.metrics or []]
    out += [j.grade(case, run) for j in judges or []]
    return out


def execute(spec: TaskSpec, cases: list[Case] | None = None, runs: list[Run] | None = None,
            endpoints: dict[str, EndpointConfig] | None = None, with_judges: bool = True,
            calibration: Callable[[str], bool] | None = None, limit: int | None = None) -> EvalOutput:
    """calibration(metric_name) -> True when that judge has passed human calibration and may block."""
    endpoints = endpoints or load_endpoints()
    cases = cases if cases is not None else load_cases(spec.resolve(spec.dataset))
    cases = cases[:limit] if limit else cases
    for c in cases:
        c.task = c.task or spec.task
    run_id = uuid.uuid4().hex[:8]

    if runs is None:
        if spec.sut.mode == "precomputed":
            runs = load_runs(spec.resolve(spec.sut.runs or "runs.jsonl"))
        elif spec.sut.mode == "http":
            runs = [_http_run(spec, c, t, run_id) for c in cases for t in range(spec.trials)]
        else:
            ep = _endpoint(endpoints, spec.sut.endpoint)
            runs = [generate_run(spec, c, ep, t, run_id) for c in cases for t in range(spec.trials)]
    by_case: dict[str, list[Run]] = {}
    for r in runs:
        by_case.setdefault(r.case_id, []).append(r)

    judges = [LLMJudge(j.name.removeprefix("judge."), _endpoint(endpoints, j.endpoint), j.criterion) for j in spec.judges] if with_judges else []
    results: list[Result] = []
    for c in cases:
        if c.id not in by_case:
            results.append(Result(case_id=c.id, metric="run_ok", score=0.0, passed=False, reason="no run for this case"))
            continue
        for r in by_case[c.id]:
            results += score_case(spec, c, r, judges)
    out = EvalOutput(spec, cases, [r for c in cases for r in by_case.get(c.id, [])], results)
    out.summary = summarize(spec, out.cases, out.runs, out.results, calibration)
    return out


def _endpoint(endpoints: dict[str, EndpointConfig], name: str) -> EndpointConfig:
    if name not in endpoints:
        raise KeyError(f"endpoint '{name}' is not defined. Known: {', '.join(endpoints)}. Add it to config/endpoints.yaml")
    return endpoints[name]
