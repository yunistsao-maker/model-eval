"""TaskSpec: the one file a use-case team writes, next to cases.jsonl.

A taskspec names the task category and scenario; everything else has a default from the taxonomy.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schema import Scenario
from .taxonomy import SCENARIOS, TAXONOMY, default_judge_metrics, default_metrics


class MetricSpec(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    threshold: float = 1.0            # score >= threshold counts as passed for metrics that return a number


class JudgeSpec(BaseModel):
    name: str                         # judge.correctness, judge.faithfulness ...
    endpoint: str = "mock"            # judge model endpoint; prefer a different model family from the generator
    criterion: str | None = None      # override the built-in criterion text


class Gate(BaseModel):
    metric: str                       # a metric name, or an aggregate such as f1 / accuracy / latency_p95_ms
    min: float | None = None
    max: float | None = None
    level: Literal["block", "warn"] = "block"


class SUT(BaseModel):
    """System under test."""
    mode: Literal["generate", "precomputed", "http"] = "generate"
    endpoint: str = "mock"            # generate: endpoint name in config/endpoints.yaml
    system: str | None = None
    prompt: str = "{input}"           # {input} and any case.vars key are substituted
    runs: str | None = None           # precomputed: path to runs.jsonl (bring your own inference)
    url: str | None = None            # http: POST {case_id,input,vars} -> {output, retrieved?, tool_calls?, handoffs?}
    skill: str | None = None          # scenario=skill: skill name, recorded on the run


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str = ""
    task: str
    scenario: Literal["model", "rag", "agent", "multi_agent", "skill"] = "model"
    dataset: str = "cases.jsonl"
    sut: SUT = Field(default_factory=SUT)
    metrics: list[MetricSpec] | None = None     # None = taxonomy defaults for task + scenario
    judges: list[JudgeSpec] = Field(default_factory=list)
    positive_label: str | None = None           # binary classification: which label is "positive"
    trials: int = 1                             # >1 reports pass^k
    gates: list[Gate] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)   # adapters to export to in CI
    owner: str = ""
    data_class: str = "internal"                # routes judges: confidential data must not leave approved regions
    base_dir: str = Field(default=".", exclude=True)

    @model_validator(mode="after")
    def _check(self):
        if self.task not in TAXONOMY:
            raise ValueError(f"unknown task '{self.task}'. Known: {', '.join(TAXONOMY)}")
        if self.metrics is None:
            self.metrics = [MetricSpec(**m) for m in default_metrics(self.task, self.scenario)]
        return self

    @property
    def case_scenario(self) -> Scenario:
        return "agent" if self.scenario == "skill" else self.scenario  # type: ignore[return-value]

    def resolve(self, rel: str) -> Path:
        return (Path(self.base_dir) / rel).resolve()

    def suggested_judges(self) -> list[str]:
        return default_judge_metrics(self.task, self.scenario)


def load_taskspec(path: str | Path) -> TaskSpec:
    p = Path(path)
    spec = TaskSpec.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
    spec.base_dir = str(p.parent)
    return spec


def scaffold(usecase: str, task: str, scenario: str = "model", endpoint: str = "mock", judge_endpoint: str = "mock") -> dict[str, str]:
    """Generate a starter taskspec for a new use case: the 'framework of frameworks' entry point."""
    if task not in TAXONOMY:
        raise ValueError(f"unknown task '{task}'")
    t, lines = TAXONOMY[task], []
    lines += [f"id: {usecase}", f"title: {t['title']} - {usecase}", f"task: {task}", f"scenario: {scenario}", "dataset: cases.jsonl",
              "owner: your-team", "data_class: internal", "", "sut:"]
    if scenario in ("model", "skill"):
        lines += ["  mode: generate", f"  endpoint: {endpoint}", "  system: |", "    You are a careful assistant. Follow the output format exactly.",
                  "  prompt: \"{input}\""]
    else:
        lines += ["  mode: precomputed        # or http: point `url` at your app", "  runs: runs.jsonl"]
    lines += ["", "# metrics: omitted -> defaults for this task and scenario:"]
    lines += [f"#   - {m['name']} {m['params'] or ''}".rstrip() for m in default_metrics(task, scenario)]
    judges = default_judge_metrics(task, scenario)
    if judges:
        lines += ["", "judges:                    # LLM-graded; they only warn until calibrated (aief calibrate)"]
        lines += [f"  - {{name: {j}, endpoint: {judge_endpoint}}}" for j in judges]
    first = default_metrics(task, scenario)[0]["name"] if default_metrics(task, scenario) else "exact_match"
    lines += ["", "gates:", f"  - {{metric: {first}, min: 0.85, level: block}}"]
    if judges:
        lines += [f"  - {{metric: {judges[0]}, min: 0.80, level: block}}   # downgraded to warn while the judge is uncalibrated"]
    lines += ["", "frameworks: [promptfoo]      # also: deepeval, ragas, mlflow, strands, adk, bedrock, azure, vertex", ""]
    note = SCENARIOS.get(scenario, {}).get("note")
    if note:
        lines.insert(0, f"# {note}")
    return {"taskspec.yaml": "\n".join(lines)}
