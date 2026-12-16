"""Classification metrics and threshold selection.

Everything here is pure stdlib and deterministic: the same scores and
labels always produce the same report, which is what makes the numbers
in a README reproducible instead of vibes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def false_positive_rate(self) -> float:
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0

    def to_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
        }


def confusion_at(scores: list[float], labels: list[int], threshold: float) -> Confusion:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    tp = fp = tn = fn = 0
    for score, label in zip(scores, labels):
        predicted = 1 if score >= threshold else 0
        if predicted == 1 and label == 1:
            tp += 1
        elif predicted == 1:
            fp += 1
        elif label == 1:
            fn += 1
        else:
            tn += 1
    return Confusion(tp=tp, fp=fp, tn=tn, fn=fn)


def sweep_thresholds(
    scores: list[float], labels: list[int], steps: int = 81
) -> list[dict]:
    """Confusion + metrics across an evenly spaced threshold grid.

    The grid spans the observed score range so the tradeoff curve is
    visible end to end, not just around one hand-picked point.
    """
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if lo == hi:
        thresholds = [lo]
    else:
        thresholds = [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]
    rows = []
    for threshold in thresholds:
        row = confusion_at(scores, labels, threshold).to_dict()
        row["threshold"] = round(threshold, 4)
        rows.append(row)
    return rows


def choose_threshold(
    scores: list[float],
    labels: list[int],
    min_precision: float = 0.95,
    min_recall: float = 0.90,
) -> dict:
    """Pick a threshold on *validation* scores under explicit bars.

    Preference order, stated up front so the choice is auditable:
    1. Among thresholds meeting both bars, the highest recall
       (then highest precision).
    2. If none meets both, the highest F1 among thresholds meeting
       the precision bar (a guardrail that blocks real customers is
       the failure mode teams feel first).
    3. If none meets even the precision bar, the highest F1 overall.

    The result always says which case happened (``bars_met``), so a
    missed target is reported, never silently redefined.
    """
    candidates = []
    # Candidate thresholds: every distinct score (predict >= t) plus
    # one point above the max (predict nothing).
    distinct = sorted(set(scores))
    thresholds = distinct + ([distinct[-1] + 1e-9] if distinct else [0.0])
    for threshold in thresholds:
        confusion = confusion_at(scores, labels, threshold)
        candidates.append((threshold, confusion))

    def rank(item):
        _, c = item
        return (c.recall, c.precision, c.f1)

    both = [
        item for item in candidates
        if item[1].precision >= min_precision and item[1].recall >= min_recall
    ]
    if both:
        threshold, confusion = max(both, key=rank)
        case = "both_bars_met"
    else:
        precision_ok = [
            item for item in candidates if item[1].precision >= min_precision
        ]
        pool = precision_ok or candidates
        threshold, confusion = max(pool, key=lambda item: (item[1].f1, item[1].precision))
        case = "precision_bar_only" if precision_ok else "no_bar_met"
    return {
        "threshold": round(threshold, 6),
        "bars": {"min_precision": min_precision, "min_recall": min_recall},
        "bars_met": case,
        "validation": confusion.to_dict(),
    }


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; q in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def latency_summary(seconds: list[float]) -> dict:
    ms = [s * 1000 for s in seconds]
    return {
        "n": len(ms),
        "p50_ms": round(percentile(ms, 50), 3),
        "p95_ms": round(percentile(ms, 95), 3),
        "max_ms": round(max(ms), 3) if ms else 0.0,
    }
