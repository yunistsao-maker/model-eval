"""Agreement statistics for calibrating an LLM judge against human labels.

Percent agreement flatters a lenient judge: if 90% of answers are good, a judge that always says PASS
agrees 90% of the time and catches nothing. So the report always shows three things together:
Cohen's kappa (chance-corrected agreement), TPR (good answers the judge passes) and TNR (bad answers
the judge catches). A judge may gate a merge only when all three clear their thresholds.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


def cohen_kappa(a: Sequence[str], b: Sequence[str], weights: str | None = None, order: Sequence[str] | None = None) -> dict[str, Any]:
    """Cohen's kappa for two raters. weights: None (nominal), 'linear' or 'quadratic' (ordinal; needs `order`)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return {"kappa": None, "n": 0}
    labels = list(order) if order else sorted(set(a) | set(b))
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)

    def w(i: int, j: int) -> float:      # agreement weight in [0, 1]
        if weights is None or k == 1:
            return float(i == j)
        d = abs(i - j) / (k - 1)
        return 1 - (d if weights == "linear" else d * d)

    obs = Counter((idx[x], idx[y]) for x, y in zip(a, b))
    pa, pb = Counter(idx[x] for x in a), Counter(idx[y] for y in b)
    po = sum(w(i, j) * c for (i, j), c in obs.items()) / n
    pe = sum(w(i, j) * pa[i] * pb[j] for i in range(k) for j in range(k)) / (n * n)
    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2)) if pe < 1 else 0.0   # large-sample approximation
    return {"kappa": kappa, "po": po, "pe": pe, "n": n, "se": se,
            "ci95": [max(-1.0, kappa - 1.96 * se), min(1.0, kappa + 1.96 * se)], "labels": labels,
            "confusion": [[obs[(i, j)] for j in range(k)] for i in range(k)]}   # rows = rater a, columns = rater b


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> float | None:
    """Fleiss' kappa for items each rated by the same number (>=2) of raters."""
    ratings = [r for r in ratings if len(r) >= 2]
    if not ratings or len({len(r) for r in ratings}) != 1:
        return None
    m, n = len(ratings[0]), len(ratings)
    cats = sorted({l for r in ratings for l in r})
    counts = [[r.count(c) for c in cats] for r in ratings]
    p_j = [sum(row[j] for row in counts) / (n * m) for j in range(len(cats))]
    p_i = [(sum(x * x for x in row) - m) / (m * (m - 1)) for row in counts]
    p_bar, p_e = sum(p_i) / n, sum(p * p for p in p_j)
    return 1.0 if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def interpret(kappa: float | None) -> str:
    """Landis & Koch (1977) bands. McHugh (2012) argues for stricter reading in high-stakes settings."""
    if kappa is None:
        return "not enough data"
    for bound, name in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"), (0.80, "substantial")):
        if kappa <= bound:
            return name
    return "almost perfect"


def rogan_gladen(observed_pass_rate: float, tpr: float, tnr: float) -> float | None:
    """Correct a judge-measured pass rate for the judge's own error rates (sensitivity=TPR, specificity=TNR)."""
    den = tpr + tnr - 1
    if den <= 0:
        return None            # the judge is no better than chance; the rate cannot be corrected
    return min(1.0, max(0.0, (observed_pass_rate + tnr - 1) / den))


@dataclass
class Thresholds:
    kappa_min: float = 0.60    # substantial agreement
    tpr_min: float = 0.80      # passes at least 80% of answers humans accept
    tnr_min: float = 0.70      # catches at least 70% of answers humans reject
    min_items: int = 30
    min_per_class: int = 10    # need enough human FAILs, or TNR is noise


@dataclass
class Calibration:
    metric: str
    n: int = 0
    kappa: float | None = None
    kappa_ci95: list[float] | None = None
    band: str = "not enough data"
    agreement: float | None = None
    tpr: float | None = None
    tnr: float | None = None
    human_pass: int = 0
    human_fail: int = 0
    unparsed: int = 0
    confusion: dict[str, int] = field(default_factory=dict)   # tp, fn, fp, tn with human as truth
    human_human_kappa: float | None = None
    trusted: bool = False
    blockers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate(metric: str, pairs: Sequence[tuple[str, str]], th: Thresholds | None = None, positive: str = "PASS",
              human_human_kappa: float | None = None) -> Calibration:
    """pairs = (human_label, judge_label). Humans are the reference. Returns the trust decision and why."""
    th = th or Thresholds()
    cal = Calibration(metric=metric, human_human_kappa=human_human_kappa)
    cal.unparsed = sum(1 for _, j in pairs if j not in ("PASS", "FAIL"))
    pairs = [(h, j) for h, j in pairs if j in ("PASS", "FAIL") and h in ("PASS", "FAIL")]
    cal.n = len(pairs)
    tp = sum(1 for h, j in pairs if h == positive and j == positive)
    fn = sum(1 for h, j in pairs if h == positive and j != positive)
    fp = sum(1 for h, j in pairs if h != positive and j == positive)
    tn = cal.n - tp - fn - fp
    cal.confusion = {"tp": tp, "fn": fn, "fp": fp, "tn": tn}
    cal.human_pass, cal.human_fail = tp + fn, fp + tn
    if cal.n:
        k = cohen_kappa([h for h, _ in pairs], [j for _, j in pairs])
        cal.kappa, cal.kappa_ci95, cal.agreement, cal.band = k["kappa"], k["ci95"], k["po"], interpret(k["kappa"])
        cal.tpr = tp / (tp + fn) if tp + fn else None
        cal.tnr = tn / (tn + fp) if tn + fp else None
    if cal.n < th.min_items:
        cal.blockers.append(f"label {th.min_items - cal.n} more items (have {cal.n}, need {th.min_items})")
    if cal.human_fail < th.min_per_class:
        cal.blockers.append(f"need {th.min_per_class} items humans marked FAIL (have {cal.human_fail}); sample more judge-FAIL and borderline cases")
    if cal.human_pass < th.min_per_class:
        cal.blockers.append(f"need {th.min_per_class} items humans marked PASS (have {cal.human_pass})")
    if cal.kappa is not None and cal.kappa < th.kappa_min:
        cal.blockers.append(f"kappa {cal.kappa:.2f} is below {th.kappa_min:.2f}")
    if cal.tnr is not None and cal.tnr < th.tnr_min:
        cal.blockers.append(f"TNR {cal.tnr:.2f} is below {th.tnr_min:.2f}: the judge passes answers humans reject")
    if cal.tpr is not None and cal.tpr < th.tpr_min:
        cal.blockers.append(f"TPR {cal.tpr:.2f} is below {th.tpr_min:.2f}: the judge rejects answers humans accept")
    cal.trusted = not cal.blockers
    return cal
