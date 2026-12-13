"""Metric registry. A metric is a function (case, run, **params) -> Score, registered by name.

Add your own:

    from aief.metrics import metric, Score

    @metric("starts_with_greeting", group="custom", needs=[])
    def starts_with_greeting(case, run, **_):
        ok = run.output.strip().startswith(("您好", "Hello"))
        return Score(1.0 if ok else 0.0, ok, reason="greeting first")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..schema import Case, Result, Run


@dataclass
class Score:
    score: float | None            # 0..1, None = skipped (the case lacks the field this metric needs)
    passed: bool | None = None
    label: str | None = None       # parsed prediction or categorical verdict
    reason: str = ""

    @classmethod
    def skip(cls, why: str) -> "Score":
        return cls(None, None, None, f"skipped: {why}")

    @classmethod
    def of(cls, ok: bool, reason: str = "", label: str | None = None) -> "Score":
        return cls(1.0 if ok else 0.0, bool(ok), label, reason)


@dataclass
class MetricInfo:
    name: str
    fn: Callable[..., Score]
    group: str                     # deterministic | text | rag | agent | multi_agent | skill
    needs: list[str]               # case / run fields it reads, shown in the catalog
    doc: str


REGISTRY: dict[str, MetricInfo] = {}


def metric(name: str, group: str = "deterministic", needs: list[str] | None = None):
    def deco(fn: Callable[..., Score]):
        REGISTRY[name] = MetricInfo(name, fn, group, needs or [], (fn.__doc__ or "").strip().split("\n")[0])
        return fn
    return deco


def run_metric(name: str, case: Case, run: Run, params: dict[str, Any] | None = None, threshold: float = 1.0) -> Result:
    info = REGISTRY.get(name)
    if info is None:
        raise KeyError(f"unknown metric '{name}'. Known: {', '.join(sorted(REGISTRY))}")
    try:
        s = info.fn(case, run, **(params or {}))
    except Exception as e:  # a metric bug must not kill the whole run
        s = Score(None, None, None, f"error: {type(e).__name__}: {e}")
    passed = s.passed if s.passed is not None else (None if s.score is None else s.score >= threshold)
    return Result(case_id=case.id, run_id=run.run_id, trial=run.trial, metric=name, score=s.score,
                  passed=passed, label=s.label, reason=s.reason)


def catalog() -> list[dict[str, Any]]:
    return [{"name": m.name, "group": m.group, "needs": m.needs, "doc": m.doc} for m in sorted(REGISTRY.values(), key=lambda m: (m.group, m.name))]


# importing the modules registers their metrics
from . import deterministic, text, rag, agent  # noqa: E402,F401
