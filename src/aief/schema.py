"""The three-layer common format: Case (expectation) -> Run (observation) -> Result (score).

A case never contains what the system did; a run never contains what was expected.
Keeping them apart is what lets one set of answers be scored by many tools (BYOI).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

Scenario = Literal["model", "rag", "agent", "multi_agent"]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    agent: str | None = None          # which agent made the call (multi-agent attribution)
    result: Any = None
    error: str | None = None


class Retrieved(BaseModel):
    model_config = ConfigDict(extra="allow")
    doc_id: str
    text: str = ""
    score: float | None = None


class Reference(BaseModel):
    """Everything a case expects. Each field unlocks a group of metrics."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    answer: str | None = None                       # reference answer / translation / summary
    label: str | None = None                        # classification.binary / multiclass
    labels: list[str] = Field(default_factory=list)  # classification.multilabel
    expected_json: dict[str, Any] | None = Field(default=None, alias="json")  # extraction.structured
    facts: list[str] = Field(default_factory=list)   # must-have facts, read by judges
    required: list[str | list[str]] = Field(default_factory=list)  # must-have substrings; inner list = any-of
    forbidden: list[str] = Field(default_factory=list)
    answerable: bool | None = None                  # RAG refusal correctness
    gold_doc_ids: list[str] = Field(default_factory=list)
    expected_tool_calls: list[ToolCall] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_handoffs: list[str] = Field(default_factory=list)   # multi-agent: agent names in order
    expected_skill: str | None = None               # skill routing; None + should_trigger=False = negative case
    should_trigger: bool | None = None
    assertions: list[str] = Field(default_factory=list)          # natural-language session assertions
    score: float | None = None                      # scoring.ranking: human score
    glossary: dict[str, str] = Field(default_factory=dict)       # translation term -> required rendering


class Case(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    scenario: Scenario = "model"
    task: str | None = None           # taxonomy id; taskspec.task is the default
    input: str | None = None
    vars: dict[str, Any] = Field(default_factory=dict)   # prompt variables: source text, target language...
    turns: list[dict[str, Any]] = Field(default_factory=list)
    reference: Reference = Field(default_factory=Reference)
    rubric: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)   # language, intent, difficulty: report slices
    meta: dict[str, Any] = Field(default_factory=dict)   # source, annotator, data class, PII status


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = None


class Run(BaseModel):
    model_config = ConfigDict(extra="allow")
    case_id: str
    run_id: str = "local"
    trial: int = 0
    system: str = "unknown"           # endpoint name / model id / agent version
    output: str = ""
    retrieved: list[Retrieved] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    handoffs: list[str] = Field(default_factory=list)    # agent names in the order they took over
    skills_loaded: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None


class Result(BaseModel):
    case_id: str
    run_id: str = "local"
    trial: int = 0
    metric: str
    evaluator: str = "aief"           # which tool produced it (aief, promptfoo, bedrock...)
    judge: str | None = None          # judge endpoint for LLM-graded metrics, else None
    score: float | None = None        # 0..1
    passed: bool | None = None
    label: str | None = None          # categorical verdict or parsed prediction; feeds kappa and confusion
    reason: str = ""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            if isinstance(r, BaseModel):
                r = r.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_cases(path: str | Path) -> list[Case]:
    return [Case.model_validate(r) for r in read_jsonl(path)]


def load_runs(path: str | Path) -> list[Run]:
    return [Run.model_validate(r) for r in read_jsonl(path)]


def validate_cases(rows: list[dict[str, Any]], task: str | None = None) -> list[dict[str, Any]]:
    """Schema check plus 'does this case carry the fields its task needs'. Returns a list of problems."""
    from .taxonomy import TAXONOMY

    problems, seen = [], set()
    for i, row in enumerate(rows):
        where = row.get("id", f"row {i + 1}")
        try:
            case = Case.model_validate(row)
        except Exception as e:  # pydantic.ValidationError
            problems.append({"case": where, "level": "error", "msg": str(e).splitlines()[1] if "\n" in str(e) else str(e)})
            continue
        if case.id in seen:
            problems.append({"case": where, "level": "error", "msg": "duplicate id"})
        seen.add(case.id)
        t = TAXONOMY.get(case.task or task or "")
        if t:
            ref = case.reference.model_dump(by_alias=False)
            for group in t.get("requires", []):
                alts = group if isinstance(group, list) else [group]
                if not any(_present(case, ref, a) for a in alts):
                    problems.append({"case": where, "level": "error",
                                     "msg": f"task {t['id']} needs {' or '.join(alts)}"})
    return problems


def _present(case: Case, ref: dict[str, Any], field: str) -> bool:
    if field.startswith("reference."):
        key = field.split(".", 1)[1]
        if key in ("answer", "required", "facts") and ref.get("answerable") is False:
            return True                      # an unanswerable RAG case has no answer by design
        v = ref.get("expected_json" if key == "json" else key)
    elif field.startswith("vars."):
        v = case.vars.get(field.split(".", 1)[1])
    else:
        v = getattr(case, field, None)
    if field in ("rubric", "reference.assertions") and ref.get("should_trigger") is False:
        return True                          # a negative skill-routing case expects nothing to be produced
    return v not in (None, "", [], {})
