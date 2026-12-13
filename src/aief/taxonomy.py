"""Loads the task taxonomy and scenario packs shipped in data/taxonomy.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_DATA = yaml.safe_load((Path(__file__).parent / "data" / "taxonomy.yaml").read_text(encoding="utf-8"))

TAXONOMY: dict[str, dict[str, Any]] = {t["id"]: t for t in _DATA["tasks"]}
SCENARIOS: dict[str, dict[str, Any]] = _DATA["scenarios"]


def default_metrics(task: str, scenario: str = "model") -> list[dict[str, Any]]:
    """Deterministic metrics for a task, plus the scenario pack. Order is stable; names are unique."""
    out, seen = [], set()
    for m in [*TAXONOMY.get(task, {}).get("metrics", []), *SCENARIOS.get(scenario, {}).get("metrics", [])]:
        if m["name"] not in seen:
            seen.add(m["name"])
            out.append({"name": m["name"], "params": dict(m.get("params") or {})})
    return out


def default_judge_metrics(task: str, scenario: str = "model") -> list[str]:
    out = []
    for name in [*TAXONOMY.get(task, {}).get("judge_metrics", []), *SCENARIOS.get(scenario, {}).get("judge_metrics", [])]:
        if name not in out:
            out.append(name)
    return out
