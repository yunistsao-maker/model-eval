"""Text helpers and reference-overlap metrics (pure Python, CJK-aware).

Overlap metrics are weak signals: they correlate poorly with human judgement and are
tokenisation-sensitive. Use them for trends, and gate on deterministic checks or calibrated judges.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from . import Score, metric

_CJK = r"㐀-䶿一-鿿豈-﫿぀-ヿ가-힯"
_TOKEN = re.compile(rf"[{_CJK}]|[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*")


def normalize(s: str) -> str:
    """NFKC, lowercase, drop punctuation and collapse whitespace."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in s)
    return " ".join(s.split())


def tokens(s: str) -> list[str]:
    """Latin words and digits as words, each CJK character as its own token (no segmenter needed)."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", s or "").lower())


def _f(p: float, r: float, beta: float = 1.0) -> float:
    if p <= 0 or r <= 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def token_f1_value(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    return _f(common / len(p), common / len(r))


def _ngrams(seq: list[str], n: int) -> Counter:
    return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


def bleu_value(pred: str, ref: str, max_n: int = 4) -> float:
    """Sentence BLEU with add-one smoothing on n>1 and brevity penalty."""
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    logs = 0.0
    for n in range(1, max_n + 1):
        pn, rn = _ngrams(p, n), _ngrams(r, n)
        match, total = sum((pn & rn).values()), max(sum(pn.values()), 0)
        if n == 1:
            if match == 0:
                return 0.0
            prec = match / total
        else:
            prec = (match + 1) / (total + 1)
        logs += math.log(prec) / max_n
    bp = 1.0 if len(p) > len(r) else math.exp(1 - len(r) / len(p))
    return bp * math.exp(logs)


def rouge_l_value(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(r, 1):
            cur.append(prev[j - 1] + 1 if a == b else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    return _f(lcs / len(p), lcs / len(r))


def chrf_value(pred: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF: character n-gram F-score averaged over n=1..6, recall weighted (beta=2). Whitespace removed."""
    p = list("".join(unicodedata.normalize("NFKC", pred or "").split()))
    r = list("".join(unicodedata.normalize("NFKC", ref or "").split()))
    if not p or not r:
        return 0.0
    ps, rs, used = 0.0, 0.0, 0
    for n in range(1, max_n + 1):
        pn, rn = _ngrams(p, n), _ngrams(r, n)
        if not pn or not rn:
            continue
        match = sum((pn & rn).values())
        ps += match / sum(pn.values())
        rs += match / sum(rn.values())
        used += 1
    return _f(ps / used, rs / used, beta) if used else 0.0


def _ref_metric(fn, case, run, threshold: float | None):
    ref = case.reference.answer
    if not ref:
        return Score.skip("no reference.answer")
    v = fn(run.output, ref)
    return Score(v, None if threshold is None else v >= threshold, reason=f"{v:.3f}")


@metric("token_f1", group="text", needs=["reference.answer"])
def token_f1(case, run, threshold: float | None = None, **_):
    """Token-level F1 against the reference answer (SQuAD style, CJK per character)."""
    return _ref_metric(token_f1_value, case, run, threshold)


@metric("bleu", group="text", needs=["reference.answer"])
def bleu(case, run, threshold: float | None = None, **_):
    """Sentence BLEU (1-4 gram, smoothed) against the reference."""
    return _ref_metric(bleu_value, case, run, threshold)


@metric("rouge_l", group="text", needs=["reference.answer"])
def rouge_l(case, run, threshold: float | None = None, **_):
    """ROUGE-L F1 (longest common subsequence) against the reference."""
    return _ref_metric(rouge_l_value, case, run, threshold)


@metric("chrf", group="text", needs=["reference.answer"])
def chrf(case, run, threshold: float | None = None, **_):
    """chrF character n-gram F2 against the reference; more robust than BLEU for Chinese."""
    return _ref_metric(chrf_value, case, run, threshold)
