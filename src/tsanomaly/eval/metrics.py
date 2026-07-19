"""Range-aware detection metrics.

Point-based P/R punishes early/partial detection of long events; range-based
credit (Tatbul-style existence reward) is the honest currency for episodes.
"""

from __future__ import annotations

from tsanomaly.core.compat import dataclass

Range = tuple[int, int]  # (start_ts, end_ts) inclusive


def _overlaps(a: Range, b: Range) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass(frozen=True, slots=True)
class RangePRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def range_prf(predicted: list[Range], truth: list[Range]) -> RangePRF:
    """Existence-based range precision/recall: a truth range is recalled if any
    prediction overlaps it; a prediction is correct if it overlaps any truth."""
    tp_truth = sum(1 for t in truth if any(_overlaps(p, t) for p in predicted))
    fn = len(truth) - tp_truth
    tp_pred = sum(1 for p in predicted if any(_overlaps(p, t) for t in truth))
    fp = len(predicted) - tp_pred
    precision = tp_pred / len(predicted) if predicted else (1.0 if not truth else 0.0)
    recall = tp_truth / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return RangePRF(round(precision, 4), round(recall, 4), round(f1, 4), tp_truth, fp, fn)


def coverage_error(envelopes: list[dict]) -> float:
    """Realized-minus-target miscoverage from collect_envelopes output."""
    n = len(envelopes)
    if n == 0:
        return 0.0
    outside = sum(1 for e in envelopes if e["outside"])
    return outside / n
