"""LLM-as-a-judge: binary, one criterion per judge, regex-parsed verdict.

A judge result is only a *measurement by an instrument that has not been checked yet*. Whether it may
block a merge is decided in aief/hitl (kappa, TPR, TNR against human labels), not here.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .providers import EndpointConfig, get_provider
from .schema import Case, Result, Run

_CFG = yaml.safe_load((Path(__file__).parent / "data" / "judges.yaml").read_text(encoding="utf-8"))
JUDGES: dict[str, dict[str, Any]] = _CFG["judges"]
UNPARSED = "__unparsed__"


def _sections(case: Case, run: Run, wanted: list[str]) -> str:
    ref = case.reference
    parts = {
        "input": ("Task input", case.input or ""),
        "source": ("Source text", str(case.vars.get("source", ""))),
        "context": ("Retrieved context", "\n\n".join(f"[{r.doc_id}] {r.text}" for r in run.retrieved)),
        "reference": ("Reference", "\n".join(filter(None, [ref.answer or "", *(f"- {f}" for f in ref.facts)]))),
        "rubric": ("Rubric", case.rubric or ""),
        "assertions": ("Assertions", "\n".join(f"- {a}" for a in ref.assertions)),
        "trajectory": ("Tool calls and hand-offs", "\n".join(
            [f"{i}. {c.agent + ': ' if c.agent else ''}{c.name}({c.args})" + (f" -> ERROR {c.error}" if c.error else "")
             for i, c in enumerate(run.tool_calls, 1)] + ([f"hand-offs: {' -> '.join(run.handoffs)}"] if run.handoffs else []))),
    }
    return "".join(f"[{title}]\n{body}\n\n" for key in wanted for title, body in [parts[key]] if body.strip())


def build_prompt(judge_id: str, case: Case, run: Run, criterion: str | None = None) -> str:
    j = JUDGES[judge_id]
    out = "\n\n".join(f"[{r.doc_id}] {r.text}" for r in run.retrieved) if j.get("grades") == "context" else run.output
    return (_CFG["wrapper"]
            .replace("{judge_id}", judge_id).replace("{version}", str(j["version"]))
            .replace("{criterion}", criterion or j["criterion"])
            .replace("{sections}", _sections(case, run, j["sections"]))
            .replace("{output}", out))


def parse_verdict(text: str) -> tuple[str, str]:
    """Return (label, reason). The last VERDICT line wins, so reasoning that quotes the format is harmless."""
    ms = re.findall(_CFG["parse"], text or "", re.I)
    reason = re.search(r"REASON:\s*(.+?)(?:\n\s*VERDICT:|$)", text or "", re.S | re.I)
    return (ms[-1].upper() if ms else UNPARSED), (reason.group(1).strip() if reason else (text or "").strip()[:300])


class LLMJudge:
    def __init__(self, judge_id: str, endpoint: EndpointConfig, criterion: str | None = None):
        if judge_id not in JUDGES:
            raise KeyError(f"unknown judge '{judge_id}'. Known: {', '.join(JUDGES)}")
        self.judge_id, self.endpoint, self.criterion = judge_id, endpoint, criterion
        self.provider = get_provider(endpoint)

    @property
    def name(self) -> str:
        return f"judge.{self.judge_id}"

    def grade(self, case: Case, run: Run) -> Result:
        try:
            resp = self.provider.generate(build_prompt(self.judge_id, case, run, self.criterion),
                                          role="judge", judge_id=self.judge_id, case=case, run=run)
            label, reason = parse_verdict(resp.text)
        except Exception as e:
            label, reason = UNPARSED, f"judge call failed: {type(e).__name__}: {e}"
        score = None if label == UNPARSED else float(label == "PASS")
        return Result(case_id=case.id, run_id=run.run_id, trial=run.trial, metric=self.name,
                      judge=f"{self.endpoint.name}@v{JUDGES[self.judge_id]['version']}", score=score,
                      passed=None if score is None else bool(score), label=label, reason=reason)
