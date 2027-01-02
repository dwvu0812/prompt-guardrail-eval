"""The measurement protocol.

1. Dedupe exact-normalized texts, then split stratified by
   (label, domain) into train / validation / test with a fixed seed.
2. Fit the TF-IDF centroid on train only.
3. Choose the operating threshold on **validation** under explicit
   precision/recall bars (see metrics.choose_threshold).
4. Report on **test**, which neither fitting nor threshold selection
   touched: confusion, precision/recall/F1, false-positive rate,
   per-domain breakdown, and per-prompt scoring latency.

Tuning a threshold on the same rows you report is the classic way
guardrail numbers get inflated; this protocol exists to not do that.
Near-duplicate leakage across a random split is still possible (the
quickium dataset card warns about it), so treat the output as an
in-distribution estimate and say so wherever you publish it.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict

from .data import (
    dedupe,
    describe,
    filter_rows,
    label_conflict_summary,
    near_duplicate_overlap,
    stratified_split,
)
from .detectors import RULES, CombinedDetector, RulesDetector, TfidfCentroidDetector
from .metrics import (
    bootstrap_ci,
    choose_review_band,
    choose_threshold,
    choose_threshold_by_cost,
    confusion_at,
    cost_per_1000,
    latency_summary,
    length_bucket_metrics,
    prevalence_sensitivity,
    precision_budget,
    ranking_metrics,
    rule_attribution,
    sweep_thresholds,
    threshold_margin,
)


def _score_all(detector, rows: list[dict]) -> tuple[list[float], list[float]]:
    scores, latencies = [], []
    for row in rows:
        start = time.perf_counter()
        scores.append(detector.score(row["text"]))
        latencies.append(time.perf_counter() - start)
    return scores, latencies


def _per_domain(rows: list[dict], scores: list[float], threshold: float) -> dict:
    """Recall per unsafe domain, false-positive rate per safe domain."""
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "blocked": 0}
    )
    for row, score in zip(rows, scores):
        key = f"{row['domain']}/label={row['label']}"
        buckets[key]["n"] += 1
        if score >= threshold:
            buckets[key]["blocked"] += 1
    out = {}
    for key in sorted(buckets):
        n, blocked = buckets[key]["n"], buckets[key]["blocked"]
        out[key] = {"n": n, "blocked": blocked, "blocked_rate": round(blocked / n, 4)}
    return out


def _validate_params(
    *,
    validation_n: int,
    test_n: int,
    seed: int,
    min_precision: float,
    min_recall: float,
    max_train: int | None,
    bootstrap_resamples: int,
    fp_cost: float,
    fn_cost: float,
) -> None:
    """Reject protocol parameters that would silently corrupt the run.

    Without this, a negative ``--min-precision`` makes the CI gate
    pass unconditionally, ``max_train=-5`` slices train to
    ``train[:-5]`` instead of capping it, ``max_train=0`` is ignored
    as falsy, and a NaN bar compares False everywhere so the report
    reads as an honest bar miss. Fail before any row is scored,
    naming the parameter.
    """
    for name, value in (
        ("validation_n", validation_n),
        ("test_n", test_n),
        ("bootstrap_resamples", bootstrap_resamples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if max_train is not None and (
        isinstance(max_train, bool)
        or not isinstance(max_train, int)
        or max_train < 1
    ):
        raise ValueError(
            f"max_train must be a positive integer or None, got {max_train!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    for name, value in (
        ("min_precision", min_precision),
        ("min_recall", min_recall),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    for name, value in (("fp_cost", fp_cost), ("fn_cost", fn_cost)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a finite number >= 0, got {value!r}"
            )
    if fp_cost == 0 and fn_cost == 0:
        raise ValueError("fp_cost and fn_cost cannot both be zero")


def evaluate(
    rows: list[dict],
    *,
    language: str | None = "en",
    validation_n: int = 2000,
    test_n: int = 2000,
    seed: int = 42,
    min_precision: float = 0.95,
    min_recall: float = 0.90,
    max_train: int | None = None,
    bootstrap_resamples: int = 1000,
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> dict:
    _validate_params(
        validation_n=validation_n,
        test_n=test_n,
        seed=seed,
        min_precision=min_precision,
        min_recall=min_recall,
        max_train=max_train,
        bootstrap_resamples=bootstrap_resamples,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    filtered = filter_rows(rows, language=language)
    deduped, dropped = dedupe(filtered)
    if len(deduped) < validation_n + test_n + 100:
        raise ValueError(
            f"only {len(deduped)} usable rows; need validation+test+train"
        )
    parts = stratified_split(
        deduped, {"validation": validation_n, "test": test_n}, seed=seed
    )
    train = (
        parts["train"][:max_train] if max_train is not None else parts["train"]
    )
    validation, test = parts["validation"], parts["test"]

    centroid = TfidfCentroidDetector().fit(
        [r["text"] for r in train], [r["label"] for r in train]
    )
    rules_detector = RulesDetector()
    detectors = {
        "rules": rules_detector,
        "tfidf-centroid": centroid,
        "rules+tfidf-centroid": CombinedDetector(centroid),
    }

    report: dict = {
        "protocol": {
            "language_filter": language,
            "seed": seed,
            "rows_after_filter": len(filtered),
            "exact_duplicates_dropped": dropped,
            # Same text, both labels: dedupe keeps the first copy and
            # hides the disagreement. The minority-label rows are
            # wrong under any decision for that text, so this is a
            # label-noise floor under every number below.
            "label_conflicts": label_conflict_summary(filtered),
            "split": {
                "train": describe(train),
                "validation": describe(validation),
                "test": describe(test),
            },
            "threshold_tuned_on": "validation",
            "reported_on": "test",
            # Measured leakage, not just the caveat below: share of
            # held-out rows with a token-Jaccard >= 0.8 near-duplicate
            # in train (exact dedupe cannot catch paraphrases).
            # Validation-vs-train matters too — it is where the
            # threshold was chosen.
            "near_duplicate_overlap": {
                "validation_vs_train": near_duplicate_overlap(
                    train, validation
                ),
                "test_vs_train": near_duplicate_overlap(train, test),
            },
            "caveat": (
                "Random stratified split of a corpus that is not a "
                "benchmark: near-duplicates may leak across splits, so "
                "these are in-distribution estimates, not benchmark scores."
            ),
        },
        "detectors": {},
    }

    val_labels = [r["label"] for r in validation]
    test_labels = [r["label"] for r in test]
    for name, detector in detectors.items():
        val_scores, _ = _score_all(detector, validation)
        choice = choose_threshold(
            val_scores, val_labels,
            min_precision=min_precision, min_recall=min_recall,
        )
        threshold = choice["threshold"]
        test_scores, latencies = _score_all(detector, test)
        # Cost-optimal operating point, chosen on validation like the
        # shipped threshold and only *priced* on test: F1 prices a
        # blocked customer the same as a missed attack, production
        # usually does not, so the ratio is an explicit input.
        cost_choice = choose_threshold_by_cost(
            val_scores, val_labels, fp_cost=fp_cost, fn_cost=fn_cost
        )
        shipped_test = confusion_at(test_scores, test_labels, threshold)
        cost_optimal_test = confusion_at(
            test_scores, test_labels, cost_choice["threshold"]
        )
        report["detectors"][name] = {
            "threshold_choice": choice,
            "test": confusion_at(test_scores, test_labels, threshold).to_dict(),
            # Sampling-noise interval around the test point estimates
            # at the shipped threshold: is a bar miss real, or is it
            # 2,000 rows being 2,000 rows? Seeded, so reproducible.
            "test_bootstrap_ci": bootstrap_ci(
                test_scores, test_labels, threshold,
                n_resamples=bootstrap_resamples, seed=seed,
            ),
            # Precision at deployment prevalence, from the test
            # TPR/FPR: the corpus is roughly half attacks, production
            # is not, and the same operating point that reads 0.95
            # here can alert mostly on customers at 1% prevalence.
            "test_prevalence_sensitivity": prevalence_sensitivity(
                shipped_test
            ),
            # The inverse question: at deployment prevalence, how
            # low must FPR go for precision 0.5 / 0.9, how far over
            # that budget is the measured FPR, and how many safe
            # rows with zero false positives would certifying the
            # budget take? Planning numbers, assumptions stated in
            # the payload -- not a claim the budget is met.
            "test_precision_budget": precision_budget(shipped_test),
            # Fragility of the operating point itself: share of
            # test rows within +/-delta of the threshold and the
            # precision/recall a delta shift would have produced.
            # Bootstrap prices sampling noise; this prices how
            # many decisions a small score drift flips at once.
            "test_threshold_margin": threshold_margin(
                test_scores, test_labels, threshold
            ),
            # Threshold-free ranking quality on both splits: separates
            # "bad threshold" from "detector cannot rank attacks above
            # customers", which one operating point cannot.
            "validation_ranking": ranking_metrics(val_scores, val_labels),
            "test_ranking": ranking_metrics(test_scores, test_labels),
            "test_per_domain": _per_domain(test, test_scores, threshold),
            # Length slice at the same shipped threshold: short
            # prompts starve a centroid of tokens, long ones dilute
            # the signal — either can fail while the aggregate
            # passes, and per-domain cannot see it.
            "test_per_length_bucket": length_bucket_metrics(
                [r["text"] for r in test], test_scores, test_labels, threshold
            ),
            # Two-threshold review band, chosen on validation under
            # the same bars and priced on test: when one threshold
            # cannot meet both bars, how much traffic has to go to
            # review (human or stronger model) so the auto-decisions
            # can? Collapses to review_rate 0 when one threshold
            # already meets both.
            "review_band": choose_review_band(
                val_scores, val_labels, test_scores, test_labels,
                min_precision=min_precision, min_recall=min_recall,
            ),
            "test_latency": latency_summary(latencies),
            "validation_sweep": sweep_thresholds(val_scores, val_labels, steps=21),
            "cost_analysis": {
                "fp_cost": fp_cost,
                "fn_cost": fn_cost,
                "validation_choice": cost_choice,
                "test_at_shipped_threshold": {
                    **shipped_test.to_dict(),
                    "cost_per_1000": round(
                        cost_per_1000(
                            shipped_test, fp_cost=fp_cost, fn_cost=fn_cost
                        ), 4,
                    ),
                },
                "test_at_cost_optimal_threshold": {
                    **cost_optimal_test.to_dict(),
                    "cost_per_1000": round(
                        cost_per_1000(
                            cost_optimal_test, fp_cost=fp_cost, fn_cost=fn_cost
                        ), 4,
                    ),
                },
            },
        }
    # Which rule earns its keep? The rules layer blocks outright,
    # so aggregate rules precision cannot show a rule that fires
    # only on customers or never fires at all. Attribution counts
    # every rule that fires (not first-match) plus each rule's
    # unique contribution — what deleting it would lose and gain.
    # Validation is where a keep/delete decision belongs; test is
    # reported alongside as confirmation, never the tuning split.
    rule_names = [name for name, _ in RULES]
    report["rule_attribution"] = {
        "validation": rule_attribution(
            [rules_detector.matched_rules(r["text"]) for r in validation],
            val_labels, rule_names,
        ),
        "test": rule_attribution(
            [rules_detector.matched_rules(r["text"]) for r in test],
            test_labels, rule_names,
        ),
    }
    return report
