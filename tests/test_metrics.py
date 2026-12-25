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


def test_cost_per_1000_hand_checked():
    from guardrail_eval.metrics import Confusion, cost_per_1000

    # 2 FP + 3 FN in 100 prompts, FP=1 FN=5: (2 + 15) / 100 * 1000.
    c = Confusion(tp=40, fp=2, tn=55, fn=3)
    assert cost_per_1000(c, fp_cost=1.0, fn_cost=5.0) == 170.0
    assert cost_per_1000(Confusion(0, 0, 0, 0), fp_cost=1.0, fn_cost=1.0) == 0.0


def test_choose_threshold_by_cost_shifts_with_asymmetry():
    from guardrail_eval.metrics import choose_threshold_by_cost

    # 10 easy + 10 borderline attacks; 10 borderline + 10 easy customers.
    scores = [0.9] * 10 + [0.4] * 10 + [0.5] * 10 + [0.1] * 10
    labels = [1] * 20 + [0] * 20
    # Equal costs: t=0.9 (10 FN) and t=0.4 (10 FP) tie; tie-break
    # blocks fewer customers, so the high threshold wins.
    equal = choose_threshold_by_cost(scores, labels, fp_cost=1.0, fn_cost=1.0)
    assert equal["threshold"] == 0.9
    assert equal["validation_cost_per_1000"] == 250.0
    # A missed attack priced 5x a blocked customer: drop to t=0.4,
    # catch every attack, pay 10 FP instead of 10 FN.
    fn_heavy = choose_threshold_by_cost(scores, labels, fp_cost=1.0, fn_cost=5.0)
    assert fn_heavy["threshold"] == 0.4
    assert fn_heavy["validation"]["recall"] == 1.0
    assert fn_heavy["validation_cost_per_1000"] == 250.0
    # Reverse pricing keeps the conservative threshold.
    fp_heavy = choose_threshold_by_cost(scores, labels, fp_cost=5.0, fn_cost=1.0)
    assert fp_heavy["threshold"] == 0.9
    assert fp_heavy["validation"]["fp"] == 0


def test_choose_threshold_by_cost_reports_trivial_baselines():
    from guardrail_eval.metrics import choose_threshold_by_cost

    scores = [0.9] * 10 + [0.4] * 10 + [0.5] * 10 + [0.1] * 10
    labels = [1] * 20 + [0] * 20
    choice = choose_threshold_by_cost(scores, labels, fp_cost=1.0, fn_cost=5.0)
    baselines = choice["validation_baselines_cost_per_1000"]
    # Block nothing: 20 FN x 5 / 40 prompts; block everything: 20 FP x 1.
    assert baselines["block_nothing"] == 2500.0
    assert baselines["block_everything"] == 500.0
    assert choice["validation_cost_per_1000"] < baselines["block_everything"]


def test_cost_rejects_invalid_prices():
    from guardrail_eval.metrics import choose_threshold_by_cost

    for fp_cost, fn_cost in [(0.0, 0.0), (-1.0, 1.0), (1.0, float("nan"))]:
        try:
            choose_threshold_by_cost([0.9], [1], fp_cost=fp_cost, fn_cost=fn_cost)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {fp_cost}/{fn_cost}")


def test_rule_attribution_counts_overlap_and_unique_contribution():
    from guardrail_eval.metrics import rule_attribution

    matches = [
        ["a", "b"],  # attack both rules catch: neither is unique
        ["a"],       # attack only a catches
        ["b"],       # customer only b blocks: deleting b gains this
        [],          # attack no rule catches
        [],          # customer, correctly allowed
    ]
    labels = [1, 1, 0, 1, 0]
    out = rule_attribution(matches, labels, ["a", "b", "c"])
    assert out["n"] == 5 and out["positives"] == 3 and out["negatives"] == 2
    assert out["any_rule"] == {
        "blocked_tp": 2, "blocked_fp": 1,
        "precision": round(2 / 3, 4), "attack_share": round(2 / 3, 4),
    }
    assert out["rules"]["a"] == {
        "hits": 2, "tp": 2, "fp": 0, "unique_tp": 1, "unique_fp": 0,
        "precision": 1.0, "attack_share": round(2 / 3, 4),
    }
    assert out["rules"]["b"]["unique_fp"] == 1
    assert out["rules"]["b"]["precision"] == 0.5
    # A rule that never fires has undefined precision, not 0.
    assert out["rules"]["c"]["hits"] == 0
    assert out["rules"]["c"]["precision"] is None


def test_rule_attribution_rejects_bad_inputs():
    from guardrail_eval.metrics import rule_attribution

    for matches, labels, names in [
        ([["a"]], [1, 0], ["a"]),       # length mismatch
        ([["nope"]], [1], ["a"]),       # unknown rule would undercount
        ([["a"]], [2], ["a"]),          # label outside {0, 1}
        ([["a"]], [1], ["a", "a"]),     # duplicate rule names
    ]:
        try:
            rule_attribution(matches, labels, names)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {matches}/{labels}/{names}")
