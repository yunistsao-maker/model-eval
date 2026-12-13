"""Small-sample statistics for gates. Wilson for a pass rate, McNemar mid-p for paired comparisons.

Golden sets are small (tens to a few hundred cases). CLT intervals and bootstrap under-cover at that
size, so the defaults here are the exact or score-based methods.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - half) / d), min(1.0, (centre + half) / d))


def mcnemar_midp(b: int, c: int) -> float:
    """Two-sided mid-p McNemar test. b = base pass & candidate fail, c = base fail & candidate pass."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * cdf - math.comb(n, k) / 2 ** n)


def percentile(xs: Sequence[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3:
        return None

    def rank(v):
        order, r = sorted(range(len(v)), key=lambda i: v[i]), [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def classification_report(pairs: Sequence[tuple[str, str]], positive: str | None = None) -> dict[str, Any]:
    """pairs = (gold, predicted). Returns accuracy, per-class P/R/F1, macro-F1, MCC (binary) and confusion."""
    if not pairs:
        return {}
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    conf = Counter(pairs)
    n = len(pairs)
    per = {}
    for l in labels:
        tp = conf[(l, l)]
        fp = sum(conf[(g, l)] for g in labels if g != l)
        fn = sum(conf[(l, p)] for p in labels if p != l)
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        per[l] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "support": tp + fn}
    gold_labels = [l for l in labels if per[l]["support"]]
    out: dict[str, Any] = {
        "n": n,
        "accuracy": sum(conf[(l, l)] for l in labels) / n,
        "macro_f1": sum(per[l]["f1"] for l in gold_labels) / len(gold_labels),
        "per_class": per,
        "labels": labels,
        "confusion": [[conf[(g, p)] for p in labels] for g in labels],   # rows = gold, columns = predicted
    }
    if positive is not None and positive in per:
        tp = conf[(positive, positive)]
        fp = sum(v for (g, p), v in conf.items() if p == positive and g != positive)
        fn = sum(v for (g, p), v in conf.items() if g == positive and p != positive)
        tn = n - tp - fp - fn
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        out.update(positive=positive, precision=per[positive]["precision"], recall=per[positive]["recall"],
                   f1=per[positive]["f1"], mcc=(tp * tn - fp * fn) / den if den else 0.0,
                   false_positive_rate=fp / (fp + tn) if fp + tn else 0.0)
    return out
