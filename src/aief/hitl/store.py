"""Human-in-the-loop label store (SQLite) and the review queue.

Loop: judge verdicts go in -> reviewers label a balanced, blind sample -> calibrate() says whether the
judge may gate -> disagreements are the material for fixing the judge prompt -> bump the judge version,
re-grade the SAME frozen items, and check agreement again.
"""
from __future__ import annotations

import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..schema import Case, Result, Run
from .kappa import Calibration, Thresholds, calibrate, cohen_kappa

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
  id TEXT PRIMARY KEY, suite TEXT, case_id TEXT, trial INTEGER, metric TEXT, judge TEXT,
  judge_label TEXT, judge_reason TEXT, input TEXT, output TEXT, reference TEXT, context TEXT, created REAL);
CREATE TABLE IF NOT EXISTS labels (
  item_id TEXT, annotator TEXT, label TEXT, note TEXT, ts REAL, PRIMARY KEY (item_id, annotator));
"""


class LabelStore:
    def __init__(self, path: str | Path = "out/hitl.sqlite"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    # ---- intake ----
    def add_judged(self, suite: str, results: Iterable[Result], cases: Iterable[Case], runs: Iterable[Run]) -> int:
        """Queue every LLM-judged result for possible human review. Re-adding the same item updates the verdict."""
        cmap = {c.id: c for c in cases}
        rmap = {(r.case_id, r.trial): r for r in runs}
        n = 0
        for res in results:
            if not res.judge:
                continue
            case, run = cmap.get(res.case_id), rmap.get((res.case_id, res.trial))
            if not case or not run:
                continue
            ref = "\n".join(filter(None, [case.reference.answer or "", *(f"- {f}" for f in case.reference.facts),
                                          *(f"- {a}" for a in case.reference.assertions), case.rubric or ""]))
            ctx = "\n\n".join(filter(None, [str(case.vars.get("source", "")), *(f"[{d.doc_id}] {d.text}" for d in run.retrieved)]))
            self.db.execute(
                "INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "judge=excluded.judge, judge_label=excluded.judge_label, judge_reason=excluded.judge_reason, output=excluded.output",
                (f"{suite}:{res.case_id}:{res.trial}:{res.metric}", suite, res.case_id, res.trial, res.metric, res.judge,
                 res.label, res.reason, case.input or "", run.output, ref, ctx, time.time()))
            n += 1
        self.db.commit()
        return n

    # ---- review queue ----
    def queue(self, annotator: str, metric: str | None = None, limit: int = 20, blind: bool = True) -> list[dict[str, Any]]:
        """Items this annotator has not labelled, alternating judge-FAIL and judge-PASS.

        Balanced: failures are rare, and TNR needs enough of them. Blind: the judge verdict is withheld
        until the human has answered, so the human is not anchored on it.
        """
        q = ("SELECT * FROM items WHERE id NOT IN (SELECT item_id FROM labels WHERE annotator=?)"
             + (" AND metric=?" if metric else "") + " ORDER BY id")
        rows = [dict(r) for r in self.db.execute(q, (annotator, metric) if metric else (annotator,))]
        fails = [r for r in rows if r["judge_label"] != "PASS"]
        passes = [r for r in rows if r["judge_label"] == "PASS"]
        out: list[dict[str, Any]] = []
        while (fails or passes) and len(out) < limit:
            if fails:
                out.append(fails.pop(0))
            if passes and len(out) < limit:
                out.append(passes.pop(0))
        if blind:
            for r in out:
                r.pop("judge_label"), r.pop("judge_reason")
        return out

    def add_label(self, item_id: str, annotator: str, label: str, note: str = "") -> dict[str, Any]:
        if label not in ("PASS", "FAIL"):
            raise ValueError("label must be PASS or FAIL")
        row = self.db.execute("SELECT judge_label, judge_reason FROM items WHERE id=?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(item_id)
        self.db.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?)", (item_id, annotator, label, note, time.time()))
        self.db.commit()
        return {"item_id": item_id, "judge_label": row["judge_label"], "judge_reason": row["judge_reason"],
                "agrees": row["judge_label"] == label}     # revealed only after the human commits

    # ---- analysis ----
    def _labels(self, metric: str | None):
        q = ("SELECT i.id, i.metric, i.judge_label, l.annotator, l.label FROM items i JOIN labels l ON l.item_id=i.id"
             + (" WHERE i.metric=?" if metric else ""))
        by_item: dict[str, dict[str, Any]] = {}
        for r in self.db.execute(q, (metric,) if metric else ()):
            d = by_item.setdefault(r["id"], {"metric": r["metric"], "judge": r["judge_label"], "humans": {}})
            d["humans"][r["annotator"]] = r["label"]
        return by_item

    def calibration(self, metric: str, th: Thresholds | None = None) -> Calibration:
        items = self._labels(metric)
        pairs, per_rater = [], defaultdict(dict)
        for item_id, d in items.items():
            votes = Counter(d["humans"].values())
            top = votes.most_common(2)
            if len(top) == 2 and top[0][1] == top[1][1]:
                continue                                   # humans split evenly: needs adjudication, not counted
            pairs.append((top[0][0], d["judge"]))
            for who, lab in d["humans"].items():
                per_rater[who][item_id] = lab
        hh = None
        raters = sorted(per_rater, key=lambda w: -len(per_rater[w]))[:2]
        if len(raters) == 2:
            shared = sorted(set(per_rater[raters[0]]) & set(per_rater[raters[1]]))
            if len(shared) >= 5:
                hh = cohen_kappa([per_rater[raters[0]][i] for i in shared], [per_rater[raters[1]][i] for i in shared])["kappa"]
        return calibrate(metric, pairs, th, human_human_kappa=hh)

    def metrics(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT metric FROM items ORDER BY metric")]

    def disagreements(self, metric: str, limit: int = 50) -> list[dict[str, Any]]:
        """Items where the human consensus and the judge differ: read these to fix the judge prompt."""
        ids = [i for i, d in self._labels(metric).items()
               if (v := Counter(d["humans"].values()).most_common(1)[0][0]) != d["judge"]][:limit]
        out = []
        for i in ids:
            row = dict(self.db.execute("SELECT * FROM items WHERE id=?", (i,)).fetchone())
            row["human_labels"] = {r["annotator"]: {"label": r["label"], "note": r["note"]}
                                   for r in self.db.execute("SELECT * FROM labels WHERE item_id=?", (i,))}
            out.append(row)
        return out

    def judge_pass_rate(self, metric: str) -> float | None:
        row = self.db.execute("SELECT AVG(judge_label='PASS'), COUNT(*) FROM items WHERE metric=?", (metric,)).fetchone()
        return row[0] if row[1] else None

    def progress(self) -> dict[str, Any]:
        total = self.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        labelled = self.db.execute("SELECT COUNT(DISTINCT item_id) FROM labels").fetchone()[0]
        return {"items": total, "labelled": labelled}
