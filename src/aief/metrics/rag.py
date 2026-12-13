"""Retrieval metrics. They need gold document ids on the case and retrieved ids on the run."""
from __future__ import annotations

import math
import re

from . import Score, metric


def _ids(case, run, k: int | None = None):
    gold = set(case.reference.gold_doc_ids)
    got = [r.doc_id for r in run.retrieved]
    return gold, (got[:k] if k else got)


def _need(case, run):
    if not case.reference.gold_doc_ids:
        return Score.skip("no reference.gold_doc_ids")
    return None


@metric("hit_at_k", group="rag", needs=["reference.gold_doc_ids", "run.retrieved"])
def hit_at_k(case, run, k: int = 5, **_):
    """At least one gold document is in the top k."""
    if (s := _need(case, run)):
        return s
    gold, got = _ids(case, run, k)
    return Score.of(bool(gold & set(got)), f"top{k}={got}")


@metric("recall_at_k", group="rag", needs=["reference.gold_doc_ids", "run.retrieved"])
def recall_at_k(case, run, k: int = 5, **_):
    """Share of gold documents found in the top k."""
    if (s := _need(case, run)):
        return s
    gold, got = _ids(case, run, k)
    return Score(len(gold & set(got)) / len(gold), None, reason=f"found={sorted(gold & set(got))}")


@metric("precision_at_k", group="rag", needs=["reference.gold_doc_ids", "run.retrieved"])
def precision_at_k(case, run, k: int = 5, **_):
    """Share of the top k that is gold."""
    if (s := _need(case, run)):
        return s
    gold, got = _ids(case, run, k)
    return Score(sum(1 for d in got if d in gold) / len(got) if got else 0.0, None, reason=f"top{k}={got}")


@metric("mrr", group="rag", needs=["reference.gold_doc_ids", "run.retrieved"])
def mrr(case, run, **_):
    """Reciprocal rank of the first gold document."""
    if (s := _need(case, run)):
        return s
    gold, got = _ids(case, run)
    for i, d in enumerate(got, 1):
        if d in gold:
            return Score(1 / i, None, reason=f"first gold at rank {i}")
    return Score(0.0, None, reason="no gold document retrieved")


@metric("ndcg_at_k", group="rag", needs=["reference.gold_doc_ids", "run.retrieved"])
def ndcg_at_k(case, run, k: int = 5, **_):
    """nDCG@k with binary relevance."""
    if (s := _need(case, run)):
        return s
    gold, got = _ids(case, run, k)
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(got, 1) if d in gold)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return Score(dcg / idcg if idcg else 0.0, None, reason=f"dcg={dcg:.3f}")


_CITE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


@metric("citation_precision", group="rag", needs=["run.retrieved"])
def citation_precision(case, run, require_citation: bool = False, **_):
    """Every [doc-id] cited in the answer was actually retrieved (and is gold, when gold ids exist)."""
    cited = _CITE.findall(run.output or "")
    if not cited:
        return Score.of(False, "no citation") if require_citation else Score.skip("no [doc-id] citation in output")
    allowed = set(case.reference.gold_doc_ids) or {r.doc_id for r in run.retrieved}
    bad = [c for c in cited if c not in allowed]
    return Score(1 - len(bad) / len(cited), not bad, reason=f"unsupported={bad}" if bad else "all citations supported")
