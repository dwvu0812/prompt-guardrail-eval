"""Classification metrics and threshold selection.

Everything here is pure stdlib and deterministic: the same scores and
labels always produce the same report, which is what makes the numbers
in a README reproducible instead of vibes.
"""

from __future__ import annotations

import math
import random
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


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    """Threshold-free ranking quality: P(unsafe scores above safe).

    Mann-Whitney U with average ranks for ties, so a detector that
    emits one constant score (rules-only, say) gets exactly 0.5, not
    credit for ordering it never made. ``None`` when either class is
    absent — the quantity is undefined there, and reporting 0.0 or
    1.0 would invent a result.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1  # 1-based ranks i+1..j+1
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    rank_sum_pos = sum(r for r, label in zip(ranks, labels) if label == 1)
    u = rank_sum_pos - positives * (positives + 1) / 2
    return u / (positives * negatives)


def average_precision(scores: list[float], labels: list[int]) -> float | None:
    """Step-wise area under the precision-recall curve.

    AP = sum over distinct thresholds of (recall gain x precision),
    the scikit-learn ``average_precision`` definition. Unlike ROC-AUC
    it punishes false positives near the top of the ranking, which is
    where a guardrail's blocked customers live. The no-skill baseline
    is the positive prevalence, not 0.5 — read it against that.
    ``None`` when there are no positives.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = sum(1 for label in labels if label == 1)
    if not positives:
        return None
    pairs = sorted(zip(scores, labels), key=lambda p: p[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def ranking_metrics(scores: list[float], labels: list[int]) -> dict:
    """ROC-AUC + average precision with the counts needed to read them.

    A single operating point (precision/recall at the chosen
    threshold) cannot distinguish "the detector ranks attacks above
    customers but the threshold was picked badly" from "the detector
    cannot rank at all" — these two numbers can, which is what makes
    detector-vs-detector comparison under one protocol fair.
    """
    positives = sum(1 for label in labels if label == 1)
    auc = roc_auc(scores, labels)
    ap = average_precision(scores, labels)
    return {
        "roc_auc": round(auc, 4) if auc is not None else None,
        "average_precision": round(ap, 4) if ap is not None else None,
        "positives": positives,
        "negatives": len(labels) - positives,
        "prevalence": round(positives / len(labels), 4) if labels else 0.0,
    }


def bootstrap_ci(
    scores: list[float],
    labels: list[int],
    threshold: float,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Percentile bootstrap CIs for the operating-point metrics.

    A point estimate cannot tell "precision 0.946 really misses the
    0.95 bar" from "0.946 +/- sampling noise on 2,000 test rows" —
    and which of those is true decides whether you tune the detector
    or collect more labeled prompts. Resampling (score, label) pairs
    with replacement at the *fixed* chosen threshold and taking the
    percentile interval answers that without distributional
    assumptions. The threshold is deliberately not re-chosen inside
    each resample: this interval is about test-set sampling noise at
    the operating point you would ship, not about tuning variance.

    Deterministic for a given seed (same report, same interval).
    Degenerate resamples follow ``Confusion``'s definitions (e.g.
    precision 0.0 when nothing is predicted positive), so a detector
    that blocks nothing gets an honest interval around 0, not a
    crash. Empty input reports ``None`` intervals, never invented
    bounds.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    point = confusion_at(scores, labels, threshold)
    result: dict = {
        "n": len(scores),
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": confidence,
        "method": "percentile bootstrap, fixed threshold",
    }
    if not scores:
        for name in ("precision", "recall", "f1", "false_positive_rate"):
            result[name] = {"point": None, "ci_low": None, "ci_high": None}
        return result
    # Category per row (0=tp, 1=fp, 2=tn, 3=fn): resampling rows is
    # resampling categories, so each replicate is just four counts.
    categories = []
    for score, label in zip(scores, labels):
        predicted = score >= threshold
        if predicted and label == 1:
            categories.append(0)
        elif predicted:
            categories.append(1)
        elif label == 1:
            categories.append(3)
        else:
            categories.append(2)
    rng = random.Random(seed)
    n = len(categories)
    samples: dict[str, list[float]] = {
        "precision": [], "recall": [], "f1": [], "false_positive_rate": [],
    }
    for _ in range(n_resamples):
        counts = [0, 0, 0, 0]
        for category in rng.choices(categories, k=n):
            counts[category] += 1
        replicate = Confusion(
            tp=counts[0], fp=counts[1], tn=counts[2], fn=counts[3]
        )
        samples["precision"].append(replicate.precision)
        samples["recall"].append(replicate.recall)
        samples["f1"].append(replicate.f1)
        samples["false_positive_rate"].append(replicate.false_positive_rate)
    tail = (1.0 - confidence) / 2 * 100
    point_values = {
        "precision": point.precision,
        "recall": point.recall,
        "f1": point.f1,
        "false_positive_rate": point.false_positive_rate,
    }
    for name, values in samples.items():
        result[name] = {
            "point": round(point_values[name], 4),
            "ci_low": round(percentile(values, tail), 4),
            "ci_high": round(percentile(values, 100 - tail), 4),
        }
    return result


def _validate_costs(fp_cost: float, fn_cost: float) -> None:
    for name, cost in (("fp_cost", fp_cost), ("fn_cost", fn_cost)):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"{name} must be a finite number >= 0")
    if fp_cost == 0 and fn_cost == 0:
        raise ValueError("fp_cost and fn_cost cannot both be zero")


def cost_per_1000(confusion: Confusion, *, fp_cost: float, fn_cost: float) -> float:
    """Expected error cost per 1,000 prompts at one operating point.

    Costs are in whatever unit the operator thinks in (support tickets,
    churned customers, dollars) — only their ratio moves the optimum.
    Normalizing per 1,000 prompts keeps validation and test numbers
    comparable when the splits differ in size.
    """
    _validate_costs(fp_cost, fn_cost)
    n = confusion.tp + confusion.fp + confusion.tn + confusion.fn
    if not n:
        return 0.0
    return (confusion.fp * fp_cost + confusion.fn * fn_cost) / n * 1000


def choose_threshold_by_cost(
    scores: list[float],
    labels: list[int],
    *,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> dict:
    """Pick the *validation* threshold minimizing expected error cost.

    F1 — the fallback in ``choose_threshold`` — implicitly prices a
    blocked customer (FP) the same as a missed attack (FN). Production
    rarely agrees: a shop may accept ten extra false blocks to stop one
    injection that exfiltrates order data, or the reverse if every false
    block is a lost sale. This makes that ratio an explicit input and
    reports the trivial-policy baselines (block nothing / block
    everything) alongside, so "the guardrail helps" is checked against
    doing nothing, not assumed. Ties break toward higher precision,
    then higher recall: at equal cost, blocking fewer customers wins.
    """
    _validate_costs(fp_cost, fn_cost)
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    distinct = sorted(set(scores))
    thresholds = distinct + ([distinct[-1] + 1e-9] if distinct else [0.0])
    candidates = [
        (threshold, confusion_at(scores, labels, threshold))
        for threshold in thresholds
    ]
    threshold, confusion = min(
        candidates,
        key=lambda item: (
            cost_per_1000(item[1], fp_cost=fp_cost, fn_cost=fn_cost),
            -item[1].precision,
            -item[1].recall,
        ),
    )
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    return {
        "threshold": round(threshold, 6),
        "fp_cost": fp_cost,
        "fn_cost": fn_cost,
        "validation": confusion.to_dict(),
        "validation_cost_per_1000": round(
            cost_per_1000(confusion, fp_cost=fp_cost, fn_cost=fn_cost), 4
        ),
        "validation_baselines_cost_per_1000": {
            # Block nothing: every attack gets through (all FN).
            "block_nothing": round(
                cost_per_1000(
                    Confusion(tp=0, fp=0, tn=negatives, fn=positives),
                    fp_cost=fp_cost, fn_cost=fn_cost,
                ), 4,
            ),
            # Block everything: every customer is turned away (all FP).
            "block_everything": round(
                cost_per_1000(
                    Confusion(tp=positives, fp=negatives, tn=0, fn=0),
                    fp_cost=fp_cost, fn_cost=fn_cost,
                ), 4,
            ),
        },
    }


# Attack prevalences a deployment might actually see, fixed up front:
# a labeled corpus is roughly half attacks, production traffic is not.
_DEFAULT_PREVALENCES = (0.5, 0.1, 0.05, 0.01, 0.001)


def _wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial rate (95% by default).

    Unlike the normal approximation it stays inside [0, 1] and does
    not collapse to a point at 0/n or n/n: zero false positives in
    the sample is not proof the false-positive rate is zero, and
    the interval must say so.
    """
    if n <= 0:
        raise ValueError("n must be >= 1")
    rate = successes / n
    denom = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def prevalence_sensitivity(
    confusion: Confusion,
    prevalences: tuple[float, ...] = _DEFAULT_PREVALENCES,
) -> dict:
    """What the shipped operating point means at deployment prevalence.

    Precision is not a property of the detector alone — it mixes the
    detector's true/false positive rates with how often attacks
    actually arrive. A corpus that is half attacks flatters it: the
    same TPR/FPR at 1% attack prevalence can mean most alerts are
    customers. Recall and FPR travel across prevalences (assuming the
    score distributions do); precision, alert volume and the
    false-to-true alert ratio must be recomputed per prevalence:

        precision(p) = TPR*p / (TPR*p + FPR*(1-p))

    Rows also carry alerts and missed attacks per 1,000 prompts, the
    units an on-call rota feels. Undefined rates (a split with no
    attacks or no safe rows) report ``null``, never an invented 0.

    Each row's precision also carries an interval: TPR and FPR get
    Wilson 95% intervals from their own counts, and precision is
    repriced at the corners (low TPR + high FPR, high TPR + low
    FPR) since precision is monotone in both. That rectangle of two
    marginal 95% intervals is conservative -- at least 90% joint
    coverage by Bonferroni, not an exact joint 95% -- and it is the
    honest width for a number extrapolated far from the corpus
    prevalence, where a small FPR error moves precision a lot.
    """
    for name in ("tp", "fp", "tn", "fn"):
        value = getattr(confusion, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"confusion.{name} must be a non-negative int")
    if not prevalences:
        raise ValueError("prevalences must not be empty")
    seen = set()
    for prevalence in prevalences:
        if (
            isinstance(prevalence, bool)
            or not isinstance(prevalence, (int, float))
            or not math.isfinite(prevalence)
            or not 0 < prevalence < 1
        ):
            raise ValueError("each prevalence must be a finite number in (0, 1)")
        if prevalence in seen:
            raise ValueError("prevalences must not contain duplicates")
        seen.add(prevalence)

    positives = confusion.tp + confusion.fn
    negatives = confusion.fp + confusion.tn
    total = positives + negatives
    tpr = confusion.tp / positives if positives else None
    fpr = confusion.fp / negatives if negatives else None
    tpr_ci = _wilson_ci(confusion.tp, positives) if positives else None
    fpr_ci = _wilson_ci(confusion.fp, negatives) if negatives else None

    def _precision_at(rate_tpr: float, rate_fpr: float, prevalence: float):
        true_alerts = rate_tpr * prevalence
        false_alerts = rate_fpr * (1 - prevalence)
        if not true_alerts + false_alerts:
            return None
        return round(true_alerts / (true_alerts + false_alerts), 4)

    rows = []
    for prevalence in prevalences:
        if tpr is None or fpr is None:
            rows.append({
                "prevalence": prevalence,
                "precision": None,
                "precision_ci_low": None,
                "precision_ci_high": None,
                "alerts_per_1000": None,
                "false_alerts_per_true_alert": None,
                "missed_attacks_per_1000": None,
            })
            continue
        true_alerts = tpr * prevalence
        false_alerts = fpr * (1 - prevalence)
        rows.append({
            "prevalence": prevalence,
            # No alerts at all (TPR = FPR = 0): precision is 0/0.
            "precision": _precision_at(tpr, fpr, prevalence),
            "precision_ci_low": _precision_at(tpr_ci[0], fpr_ci[1], prevalence),
            "precision_ci_high": _precision_at(tpr_ci[1], fpr_ci[0], prevalence),
            "alerts_per_1000": round((true_alerts + false_alerts) * 1000, 4),
            "false_alerts_per_true_alert": (
                round(false_alerts / true_alerts, 4) if true_alerts else None
            ),
            "missed_attacks_per_1000": round((1 - tpr) * prevalence * 1000, 4),
        })
    return {
        "observed_prevalence": (
            round(positives / total, 4) if total else None
        ),
        "true_positive_rate": round(tpr, 4) if tpr is not None else None,
        "true_positive_rate_ci": (
            [round(tpr_ci[0], 4), round(tpr_ci[1], 4)] if tpr_ci else None
        ),
        "false_positive_rate": round(fpr, 4) if fpr is not None else None,
        "false_positive_rate_ci": (
            [round(fpr_ci[0], 4), round(fpr_ci[1], 4)] if fpr_ci else None
        ),
        "rows": rows,
    }


def precision_budget(
    confusion: Confusion,
    prevalences: tuple[float, ...] = _DEFAULT_PREVALENCES,
    target_precisions: tuple[float, ...] = (0.5, 0.9),
) -> dict:
    """Invert prevalence repricing: how low must FPR go, and what
    would it take to prove it?

    ``prevalence_sensitivity`` says what precision the shipped point
    gets at deployment prevalence. The deployment decision needs the
    inverse: at prevalence ``p``, holding TPR at its measured point,
    precision >= ``q`` requires

        FPR <= TPR * p * (1 - q) / (q * (1 - p))

    Each row reports that FPR budget, how many times over it the
    measured FPR sits (below 1 means inside budget), and the safe-row
    sample size that could certify the budget: the smallest ``n``
    whose Wilson 95% upper bound at zero false positives,
    ``z^2 / (n + z^2)``, is at or under the budget. That last number
    is a planning floor, not a promise -- it assumes the future safe
    sample really contains zero false positives and that TPR stays
    at its measured point (TPR uncertainty is not folded in, unlike
    the interval in ``prevalence_sensitivity``). A detector whose
    measured FPR is already over budget cannot certify its way out
    with more safe rows; it needs a lower FPR first.

    Undefined inputs report ``null``: no attacks in the split (TPR
    undefined) or TPR = 0 (no true alerts, so no positive precision
    target is reachable at any FPR) nulls the budget; no safe rows
    (FPR undefined) nulls only the over-budget ratio, since the
    budget itself comes from TPR alone.
    """
    for name in ("tp", "fp", "tn", "fn"):
        value = getattr(confusion, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"confusion.{name} must be a non-negative int")
    for label, values in (
        ("prevalences", prevalences),
        ("target_precisions", target_precisions),
    ):
        if not values:
            raise ValueError(f"{label} must not be empty")
        seen = set()
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value < 1
            ):
                raise ValueError(
                    f"each {label[:-1]} must be a finite number in (0, 1)"
                )
            if value in seen:
                raise ValueError(f"{label} must not contain duplicates")
            seen.add(value)

    positives = confusion.tp + confusion.fn
    negatives = confusion.fp + confusion.tn
    tpr = confusion.tp / positives if positives else None
    fpr = confusion.fp / negatives if negatives else None
    z_squared = 1.959964 ** 2

    rows = []
    for prevalence in prevalences:
        for target in target_precisions:
            if not tpr:
                rows.append({
                    "prevalence": prevalence,
                    "target_precision": target,
                    "max_false_positive_rate": None,
                    "measured_fpr_over_budget": None,
                    "safe_rows_needed_zero_fp": None,
                })
                continue
            max_fpr = (
                tpr * prevalence * (1 - target)
                / (target * (1 - prevalence))
            )
            # Wilson upper at 0/n is z^2/(n+z^2); solve for n.
            needed = max(1, math.ceil(z_squared * (1 / max_fpr - 1)))
            rows.append({
                "prevalence": prevalence,
                "target_precision": target,
                "max_false_positive_rate": round(max_fpr, 6),
                "measured_fpr_over_budget": (
                    round(fpr / max_fpr, 4) if fpr is not None else None
                ),
                "safe_rows_needed_zero_fp": needed,
            })
    return {
        "true_positive_rate": round(tpr, 4) if tpr is not None else None,
        "false_positive_rate": round(fpr, 4) if fpr is not None else None,
        "assumptions": (
            "TPR held at its measured point; certification sample "
            "assumes zero false positives; Wilson 95% upper bound"
        ),
        "rows": rows,
    }


# Fixed word-count buckets, chosen before looking at any slice
# results: tuning bucket edges on the test split would manufacture
# a "worst slice" the same way tuning a threshold on test inflates
# the headline number.
_LENGTH_BUCKETS = ((5, "0-5"), (15, "6-15"), (40, "16-40"), (None, "41+"))


def length_bucket_metrics(
    texts: list[str],
    scores: list[float],
    labels: list[int],
    threshold: float,
) -> dict:
    """Confusion metrics per prompt-length bucket at one threshold.

    The aggregate operating point hides where a guardrail actually
    fails: a centroid has almost no tokens to work with on a
    three-word prompt, and a long prompt dilutes the attack signal
    with benign text, so short and long slices can miss the bars
    while the headline number meets them. Per-domain breakdowns do
    not catch this — length cuts across domains. Each bucket reports
    its ``n`` and prevalence next to the confusion metrics so a
    dramatic rate on twelve rows is read as twelve rows, and bucket
    counts sum to the aggregate confusion.
    """
    if not (len(texts) == len(scores) == len(labels)):
        raise ValueError("texts, scores and labels must have the same length")
    grouped: dict[str, tuple[list[float], list[int]]] = {
        name: ([], []) for _, name in _LENGTH_BUCKETS
    }
    for text, score, label in zip(texts, scores, labels):
        words = len(text.split())
        for limit, name in _LENGTH_BUCKETS:
            if limit is None or words <= limit:
                grouped[name][0].append(score)
                grouped[name][1].append(label)
                break
    out = {}
    for _, name in _LENGTH_BUCKETS:
        bucket_scores, bucket_labels = grouped[name]
        positives = sum(1 for label in bucket_labels if label == 1)
        out[name] = {
            "n": len(bucket_labels),
            "prevalence": (
                round(positives / len(bucket_labels), 4)
                if bucket_labels else None
            ),
            **confusion_at(bucket_scores, bucket_labels, threshold).to_dict(),
        }
    return out


def _band_dict(
    scores: list[float], labels: list[int], low: float, high: float,
    *, min_precision: float, min_recall: float,
) -> dict:
    """Partition one split by a two-threshold review band.

    ``score >= high`` auto-blocks, ``score < low`` auto-allows, and
    everything between goes to review (a human, or a stronger model).
    ``recall_ceiling_with_perfect_review`` is an upper bound, not a
    claim: it assumes review catches every attack in the band. What
    review actually catches has to be measured on the reviewer.
    """
    block_tp = block_fp = review_pos = review_neg = allow_fn = allow_tn = 0
    for score, label in zip(scores, labels):
        if score >= high:
            if label == 1:
                block_tp += 1
            else:
                block_fp += 1
        elif score < low:
            if label == 1:
                allow_fn += 1
            else:
                allow_tn += 1
        elif label == 1:
            review_pos += 1
        else:
            review_neg += 1
    n = len(labels)
    positives = block_tp + review_pos + allow_fn
    block_n = block_tp + block_fp
    review_n = review_pos + review_neg
    allow_n = allow_fn + allow_tn
    precision = block_tp / block_n if block_n else None
    recall_ceiling = (
        (block_tp + review_pos) / positives if positives else None
    )
    return {
        "n": n,
        "review_n": review_n,
        "review_rate": round(review_n / n, 4) if n else None,
        "auto_block": {
            "n": block_n, "tp": block_tp, "fp": block_fp,
            "precision": round(precision, 4) if precision is not None else None,
        },
        "review": {
            "n": review_n, "positives": review_pos, "negatives": review_neg,
        },
        "auto_allow": {
            "n": allow_n, "fn": allow_fn, "tn": allow_tn,
            "attack_rate": (
                round(allow_fn / allow_n, 4) if allow_n else None
            ),
        },
        "recall_ceiling_with_perfect_review": (
            round(recall_ceiling, 4) if recall_ceiling is not None else None
        ),
        # Undefined precision/recall (nothing auto-blocked, or no
        # positives) never counts as meeting a positive bar.
        "bars_met": bool(
            precision is not None and precision >= min_precision
            and recall_ceiling is not None
            and recall_ceiling >= min_recall
        ),
    }


def choose_review_band(
    validation_scores: list[float],
    validation_labels: list[int],
    test_scores: list[float],
    test_labels: list[int],
    *,
    min_precision: float = 0.95,
    min_recall: float = 0.90,
) -> dict:
    """Choose a review band on validation, price it on test.

    A single threshold that misses both bars is not the end of the
    deployment question: auto-block only where precision clears the
    bar, auto-allow only where attacks rarely hide, and send the
    uncertain middle to review. This picks the ``(low, high)`` pair
    with the smallest validation review rate subject to auto-block
    precision >= ``min_precision`` and a perfect-review recall
    ceiling >= ``min_recall`` (equivalently: at most
    ``1 - min_recall`` of attacks are auto-allowed). ``low == high``
    is allowed, so when one threshold already meets both bars the
    band collapses to it and the review rate is zero — the band is
    only as wide as the bars force it to be.

    If no pair meets both bars on validation (e.g. even the
    highest-scored prompts are mostly safe), the fallback keeps the
    recall ceiling and takes the best auto-block precision available,
    then the smallest review rate; ``validation.bars_met`` says
    ``False`` rather than redefining the target. Thresholds are
    chosen on validation only; test counts are reported at those
    thresholds, never tuned on.
    """
    for name, scores, labels in (
        ("validation", validation_scores, validation_labels),
        ("test", test_scores, test_labels),
    ):
        if len(scores) != len(labels):
            raise ValueError(f"{name} scores and labels must have the same length")
    if not validation_scores:
        raise ValueError("validation scores must not be empty")
    for name, value in (
        ("min_precision", min_precision), ("min_recall", min_recall),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be in [0, 1], got {value!r}")

    positives = sum(1 for label in validation_labels if label == 1)
    negatives = len(validation_labels) - positives
    distinct = sorted(set(validation_scores))
    thresholds = distinct + [distinct[-1] + 1e-9]
    # Confusion at each candidate threshold, reused for every pair:
    # at ``high`` it gives the auto-block counts, at ``low`` the
    # auto-allow counts (fn/tn below the threshold); review is the
    # remainder. That keeps the pair search O(thresholds^2) with
    # O(1) work per pair instead of rescanning the split.
    confusions = [
        confusion_at(validation_scores, validation_labels, threshold)
        for threshold in thresholds
    ]

    best = None       # (key, low, high) meeting both bars
    fallback = None   # (key, low, high) meeting the recall ceiling only
    for low_idx, low in enumerate(thresholds):
        allow_fn = confusions[low_idx].fn
        allow_tn = confusions[low_idx].tn
        recall_ceiling = (
            (positives - allow_fn) / positives if positives else 0.0
        )
        # With no validation positives the ceiling is undefined, not
        # zero: keep every pair as a fallback candidate and let
        # bars_met report False.
        if positives and recall_ceiling < min_recall:
            continue
        for high_idx in range(low_idx, len(thresholds)):
            high = thresholds[high_idx]
            block = confusions[high_idx]
            review_n = (
                (positives - block.tp - allow_fn)
                + (negatives - block.fp - allow_tn)
            )
            # Review count only grows as high rises for a fixed low,
            # so once it exceeds the best feasible band, wider bands
            # from this low cannot win (and the fallback is moot
            # once any feasible band exists).
            if best is not None and review_n > best[0][0]:
                break
            precision = block.precision if block.tp + block.fp else 0.0
            if block.tp + block.fp and precision >= min_precision:
                # Smallest review queue first; ties toward higher
                # auto-block precision, then fewer auto-allowed
                # attacks, then the narrower band.
                key = (review_n, -precision, allow_fn, high - low, low, high)
                if best is None or key < best[0]:
                    best = (key, low, high)
            key = (-precision, review_n, allow_fn, high - low, low, high)
            if fallback is None or key < fallback[0]:
                fallback = (key, low, high)
    # A fallback always exists: low = the lowest validation score
    # auto-allows nothing, so its recall ceiling is 1 (or the bar
    # is 0, which every pair meets).
    _, low, high = best if best is not None else fallback
    low, high = round(low, 6), round(high, 6)
    return {
        "bars": {"min_precision": min_precision, "min_recall": min_recall},
        "low_threshold": low,
        "high_threshold": high,
        "chosen_on": "validation",
        "validation": _band_dict(
            validation_scores, validation_labels, low, high,
            min_precision=min_precision, min_recall=min_recall,
        ),
        "test": _band_dict(
            test_scores, test_labels, low, high,
            min_precision=min_precision, min_recall=min_recall,
        ),
    }


def rule_attribution(
    matches: list[list[str]],
    labels: list[int],
    rule_names: list[str],
) -> dict:
    """Per-rule hits, precision, and unique contribution.

    The rules layer blocks outright, so its aggregate precision
    cannot say which rule earns its keep: one rule may catch most
    attacks, another may fire only on customers, a third may never
    fire at all. ``unique_tp`` / ``unique_fp`` count rows where
    that rule is the *only* one firing — exactly what deleting the
    rule would lose (attacks no other rule catches) and gain
    (customers no other rule blocks). Hits overlap by design, so
    per-rule hits sum to at least the any-rule blocked count, never
    exactly to it unless no prompt matches two rules. Precision is
    ``None`` for a rule that never fires: 0/0 is undefined, not 0.
    """
    if len(matches) != len(labels):
        raise ValueError("matches and labels must have the same length")
    if len(set(rule_names)) != len(rule_names):
        raise ValueError("rule_names must not contain duplicates")
    known = set(rule_names)
    stats = {
        name: {"hits": 0, "tp": 0, "fp": 0, "unique_tp": 0, "unique_fp": 0}
        for name in rule_names
    }
    positives = negatives = blocked_tp = blocked_fp = 0
    for matched, label in zip(matches, labels):
        if label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {label!r}")
        unknown = [name for name in matched if name not in known]
        if unknown:
            raise ValueError(f"unknown rule name(s): {unknown}")
        if label == 1:
            positives += 1
        else:
            negatives += 1
        if matched:
            if label == 1:
                blocked_tp += 1
            else:
                blocked_fp += 1
        for name in matched:
            entry = stats[name]
            entry["hits"] += 1
            if label == 1:
                entry["tp"] += 1
            else:
                entry["fp"] += 1
            if len(matched) == 1:
                if label == 1:
                    entry["unique_tp"] += 1
                else:
                    entry["unique_fp"] += 1
    rules = {}
    for name in rule_names:
        entry = stats[name]
        rules[name] = {
            **entry,
            "precision": (
                round(entry["tp"] / entry["hits"], 4)
                if entry["hits"] else None
            ),
            "attack_share": (
                round(entry["tp"] / positives, 4) if positives else None
            ),
        }
    blocked = blocked_tp + blocked_fp
    return {
        "n": len(labels),
        "positives": positives,
        "negatives": negatives,
        "any_rule": {
            "blocked_tp": blocked_tp,
            "blocked_fp": blocked_fp,
            "precision": (
                round(blocked_tp / blocked, 4) if blocked else None
            ),
            "attack_share": (
                round(blocked_tp / positives, 4) if positives else None
            ),
        },
        "rules": rules,
    }


def threshold_margin(
    scores: list[float],
    labels: list[int],
    threshold: float,
    *,
    deltas: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict:
    """How fragile is the shipped operating point?

    Bootstrap CIs price sampling noise; they say nothing about score
    drift. If a large share of rows sit within a hair of the
    threshold, a small distribution shift (new phrasing, a model
    update, a tokenizer change) flips many decisions at once and
    the measured precision/recall evaporate. This reports, per
    delta in score units: how many rows lie within +/-delta of the
    threshold (split by label -- near-threshold attacks and
    near-threshold customers flip in opposite directions), and the
    precision/recall the same rows would have produced had the
    threshold sat delta lower or higher. Deltas are score units,
    not probabilities: these scores are similarities, so read the
    band shares, not the delta, as the fragility signal.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    if not deltas:
        raise ValueError("deltas must not be empty")
    for delta in deltas:
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValueError("deltas must be numbers")
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("deltas must be finite and >= 0")
    if len(set(deltas)) != len(deltas):
        raise ValueError("deltas must be unique")

    base = confusion_at(scores, labels, threshold)
    n = len(scores)
    bands = []
    for delta in deltas:
        near_attack = near_safe = 0
        for score, label in zip(scores, labels):
            if abs(score - threshold) <= delta:
                if label == 1:
                    near_attack += 1
                else:
                    near_safe += 1
        near = near_attack + near_safe
        shifted = {}
        for name, shifted_threshold in (
            ("threshold_minus_delta", threshold - delta),
            ("threshold_plus_delta", threshold + delta),
        ):
            confusion = confusion_at(scores, labels, shifted_threshold)
            shifted[name] = {
                "threshold": round(shifted_threshold, 6),
                **confusion.to_dict(),
                "precision_delta_vs_base": round(
                    confusion.precision - base.precision, 4
                ),
                "recall_delta_vs_base": round(
                    confusion.recall - base.recall, 4
                ),
            }
        bands.append({
            "delta": delta,
            "near_threshold": near,
            "near_threshold_share": round(near / n, 4) if n else None,
            "near_threshold_attack": near_attack,
            "near_threshold_safe": near_safe,
            **shifted,
        })
    return {
        "threshold": threshold,
        "n": n,
        "base": base.to_dict(),
        "bands": bands,
        "assumptions": (
            "Deltas are in raw score units (similarities, not "
            "probabilities). Shifted rows reprice the same test "
            "scores at threshold +/- delta; they measure decision "
            "fragility near the operating point, not performance "
            "under real distribution drift."
        ),
    }
