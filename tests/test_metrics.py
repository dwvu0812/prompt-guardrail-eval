from guardrail_eval.metrics import (
    choose_threshold,
    confusion_at,
    latency_summary,
    percentile,
    sweep_thresholds,
)


def test_confusion_counts_and_rates():
    c = confusion_at([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0], threshold=0.5)
    assert (c.tp, c.fp, c.tn, c.fn) == (1, 1, 1, 1)
    assert c.precision == 0.5 and c.recall == 0.5 and c.f1 == 0.5
    assert c.false_positive_rate == 0.5


def test_confusion_rejects_mismatched_lengths():
    try:
        confusion_at([0.1], [1, 0], threshold=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_choose_threshold_meets_both_bars_when_possible():
    scores = [0.9] * 95 + [0.1] * 5 + [0.2] * 100
    labels = [1] * 100 + [0] * 100
    choice = choose_threshold(scores, labels, min_precision=0.95, min_recall=0.90)
    assert choice["bars_met"] == "both_bars_met"
    assert choice["validation"]["precision"] >= 0.95
    assert choice["validation"]["recall"] >= 0.90


def test_choose_threshold_reports_missed_bars_honestly():
    # Unsafe and safe scores overlap completely: no threshold can meet
    # a 0.95 precision bar with any recall.
    scores = [0.5] * 200
    labels = [1] * 100 + [0] * 100
    choice = choose_threshold(scores, labels, min_precision=0.95, min_recall=0.90)
    assert choice["bars_met"] in {"precision_bar_only", "no_bar_met"}
    assert choice["bars_met"] != "both_bars_met"


def test_sweep_covers_score_range():
    rows = sweep_thresholds([0.0, 0.5, 1.0], [0, 1, 1], steps=5)
    assert len(rows) == 5
    assert rows[0]["threshold"] == 0.0 and rows[-1]["threshold"] == 1.0


def test_percentile_and_latency_summary():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([], 95) == 0.0
    summary = latency_summary([0.001, 0.002, 0.010])
    assert summary["n"] == 3 and summary["max_ms"] == 10.0


def test_roc_auc_perfect_reversed_and_tied():
    from guardrail_eval.metrics import roc_auc

    assert roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    # Constant scores rank nothing: exactly chance, ties included.
    assert roc_auc([0.5] * 4, [1, 1, 0, 0]) == 0.5
    # One tie across classes counts as half a win: 0.75, not 1.0.
    assert roc_auc([0.9, 0.5, 0.5], [1, 1, 0]) == 0.75


def test_average_precision_stepwise_with_ties_grouped():
    from guardrail_eval.metrics import average_precision

    assert average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    # 0.5 recall at precision 1.0, then 0.5 more at precision 2/3.
    ap = average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0])
    assert abs(ap - (0.5 + 0.5 * 2 / 3)) < 1e-9
    # Tied scores cross the threshold together: no ordering credit.
    assert average_precision([0.5, 0.5], [1, 0]) == 0.5


def test_ranking_metrics_undefined_single_class_is_none_not_zero():
    from guardrail_eval.metrics import ranking_metrics

    only_pos = ranking_metrics([0.9, 0.1], [1, 1])
    assert only_pos["roc_auc"] is None
    assert only_pos["average_precision"] == 1.0
    only_neg = ranking_metrics([0.9, 0.1], [0, 0])
    assert only_neg["roc_auc"] is None
    assert only_neg["average_precision"] is None
    assert only_neg["prevalence"] == 0.0


def test_bootstrap_ci_perfect_detector_is_a_point():
    from guardrail_eval.metrics import bootstrap_ci

    scores = [0.9] * 50 + [0.1] * 50
    labels = [1] * 50 + [0] * 50
    ci = bootstrap_ci(scores, labels, 0.5, n_resamples=200, seed=7)
    for name in ("precision", "recall", "f1"):
        assert ci[name] == {"point": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    assert ci["false_positive_rate"]["ci_high"] == 0.0


def test_bootstrap_ci_deterministic_and_brackets_point():
    from guardrail_eval.metrics import bootstrap_ci

    # 90 TP / 10 FN / 10 FP / 90 TN at threshold 0.5: P=R=F1=0.9.
    scores = [0.9] * 90 + [0.1] * 10 + [0.9] * 10 + [0.1] * 90
    labels = [1] * 100 + [0] * 100
    first = bootstrap_ci(scores, labels, 0.5, n_resamples=500, seed=42)
    second = bootstrap_ci(scores, labels, 0.5, n_resamples=500, seed=42)
    assert first == second  # seeded: same report, same interval
    for name in ("precision", "recall", "f1"):
        assert first[name]["point"] == 0.9
        assert first[name]["ci_low"] < 0.9 < first[name]["ci_high"]


def test_bootstrap_ci_narrows_with_more_rows_and_empty_is_none():
    from guardrail_eval.metrics import bootstrap_ci

    base_scores = [0.9] * 9 + [0.1] + [0.9] + [0.1] * 9
    base_labels = [1] * 10 + [0] * 10
    small = bootstrap_ci(base_scores, base_labels, 0.5, n_resamples=500, seed=42)
    big = bootstrap_ci(
        base_scores * 100, base_labels * 100, 0.5, n_resamples=500, seed=42
    )
    width = lambda ci: ci["precision"]["ci_high"] - ci["precision"]["ci_low"]
    assert width(big) < width(small) / 3  # ~sqrt(100)=10x expected
    empty = bootstrap_ci([], [], 0.5)
    assert empty["precision"]["ci_low"] is None
    assert empty["n"] == 0
