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


def test_prevalence_sensitivity_reprices_precision_for_deployment():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    # The 2026-12-25 combined-detector test confusion: precision
    # 0.946 at the corpus prevalence of 0.5315 attacks.
    out = prevalence_sensitivity(Confusion(tp=951, fp=54, tn=883, fn=112))
    assert out["observed_prevalence"] == 0.5315
    assert out["true_positive_rate"] == round(951 / 1063, 4)
    assert out["false_positive_rate"] == round(54 / 937, 4)
    rows = {row["prevalence"]: row for row in out["rows"]}
    # Same detector, 1% attacks: most alerts are customers.
    assert rows[0.01]["precision"] == 0.1355
    assert rows[0.01]["alerts_per_1000"] == 66.0008
    assert rows[0.01]["false_alerts_per_true_alert"] == 6.3774
    assert rows[0.001]["precision"] == 0.0153
    # Precision falls monotonically as attacks get rarer; missed
    # attacks per 1,000 fall with prevalence, alerts do not vanish
    # because the false-positive floor stays.
    precisions = [row["precision"] for row in out["rows"]]
    assert precisions == sorted(precisions, reverse=True)
    assert rows[0.001]["alerts_per_1000"] > 50


def test_prevalence_sensitivity_at_observed_prevalence_matches_confusion():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    confusion = Confusion(tp=80, fp=20, tn=180, fn=20)
    out = prevalence_sensitivity(confusion, prevalences=(0.3333,))
    # Repricing at (approximately) the observed prevalence must
    # reproduce the observed precision, not a new number.
    assert abs(out["rows"][0]["precision"] - confusion.precision) < 0.001


def test_prevalence_sensitivity_undefined_rates_are_null_not_zero():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    # No safe rows: FPR is undefined, so every repriced row is null.
    out = prevalence_sensitivity(Confusion(tp=5, fp=0, tn=0, fn=5))
    assert out["false_positive_rate"] is None
    assert all(row["precision"] is None for row in out["rows"])
    # Detector that never alerts: precision is 0/0, alerts are 0.
    quiet = prevalence_sensitivity(Confusion(tp=0, fp=0, tn=90, fn=10))
    assert quiet["rows"][0]["precision"] is None
    assert quiet["rows"][0]["alerts_per_1000"] == 0.0
    assert quiet["rows"][0]["false_alerts_per_true_alert"] is None


def test_prevalence_sensitivity_rejects_bad_inputs():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    good = Confusion(tp=1, fp=1, tn=1, fn=1)
    for prevalences in [(), (0.0,), (1.0,), (0.01, 0.01), (float("nan"),), (True,)]:
        try:
            prevalence_sensitivity(good, prevalences=prevalences)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {prevalences}")
    try:
        prevalence_sensitivity(Confusion(tp=-1, fp=0, tn=1, fn=1))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative count")


def test_prevalence_precision_ci_brackets_point_and_widens_off_corpus():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    out = prevalence_sensitivity(Confusion(tp=951, fp=54, tn=883, fn=112))
    assert out["true_positive_rate_ci"][0] < out["true_positive_rate"]
    assert out["true_positive_rate"] < out["true_positive_rate_ci"][1]
    assert out["false_positive_rate_ci"][0] < out["false_positive_rate"]
    assert out["false_positive_rate"] < out["false_positive_rate_ci"][1]
    rows = {row["prevalence"]: row for row in out["rows"]}
    for row in rows.values():
        assert row["precision_ci_low"] <= row["precision"] <= row["precision_ci_high"]
    # The shipped operating point at 1% attack prevalence.
    assert rows[0.01]["precision"] == 0.1355
    assert rows[0.01]["precision_ci_low"] == 0.1061
    assert rows[0.01]["precision_ci_high"] == 0.1717


def test_prevalence_precision_ci_zero_false_positives_is_not_certainty():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    # Perfect on the sample (0 FP in 100 safe rows, recall 1.0):
    # the point precision is 1.0 at every prevalence, but Wilson
    # keeps FPR's upper bound above zero, so at 1% prevalence the
    # interval's low end collapses -- 100 safe rows cannot certify
    # a deployment precision anywhere near 1.
    out = prevalence_sensitivity(Confusion(tp=50, fp=0, tn=100, fn=0))
    rows = {row["prevalence"]: row for row in out["rows"]}
    assert rows[0.01]["precision"] == 1.0
    assert rows[0.01]["precision_ci_low"] == 0.2023
    assert rows[0.01]["precision_ci_high"] == 1.0


def test_prevalence_precision_ci_shrinks_with_more_rows_same_rates():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    small = prevalence_sensitivity(Confusion(tp=90, fp=10, tn=90, fn=10))
    large = prevalence_sensitivity(Confusion(tp=900, fp=100, tn=900, fn=100))
    def width(out):
        row = {r["prevalence"]: r for r in out["rows"]}[0.01]
        return row["precision_ci_high"] - row["precision_ci_low"]
    assert width(large) < width(small) / 2


def test_prevalence_precision_ci_undefined_rates_are_null():
    from guardrail_eval.metrics import Confusion, prevalence_sensitivity

    out = prevalence_sensitivity(Confusion(tp=5, fp=0, tn=0, fn=5))
    assert out["false_positive_rate_ci"] is None
    assert out["true_positive_rate_ci"] is not None
    for row in out["rows"]:
        assert row["precision_ci_low"] is None
        assert row["precision_ci_high"] is None


def test_precision_budget_inverts_prevalence_repricing():
    from guardrail_eval.metrics import Confusion, precision_budget

    # Shipped combined point: TPR 951/1063, FPR 54/937. At 1%
    # prevalence, precision 0.5 (most alerts real) needs FPR at or
    # under 0.009037 -- the measured FPR is 6.38x over that budget,
    # the same ratio as false alerts per true alert at target 0.5.
    out = precision_budget(Confusion(tp=951, fp=54, tn=883, fn=112))
    rows = {(r["prevalence"], r["target_precision"]): r for r in out["rows"]}
    row = rows[(0.01, 0.5)]
    assert row["max_false_positive_rate"] == 0.009037
    assert row["measured_fpr_over_budget"] == 6.3774
    assert row["safe_rows_needed_zero_fp"] == 422
    # Precision 0.9 at the same prevalence is a different world:
    # FPR budget 0.001004, 57x under the measured rate, and 3,822
    # zero-FP safe rows to certify it.
    row = rows[(0.01, 0.9)]
    assert row["max_false_positive_rate"] == 0.001004
    assert row["measured_fpr_over_budget"] == 57.3964
    assert row["safe_rows_needed_zero_fp"] == 3822
    # At 10% prevalence the 0.5 target is already inside budget.
    assert rows[(0.1, 0.5)]["measured_fpr_over_budget"] == 0.5798


def test_precision_budget_boundary_actually_certifies():
    from guardrail_eval.metrics import Confusion, precision_budget

    # The reported sample size is the smallest n whose Wilson 95%
    # upper bound at zero false positives fits the budget: one row
    # fewer must not fit. Checked against the closed form
    # z^2/(n+z^2), not against the function under test.
    out = precision_budget(Confusion(tp=951, fp=54, tn=883, fn=112))
    z_squared = 1.959964 ** 2
    for row in out["rows"]:
        n = row["safe_rows_needed_zero_fp"]
        budget = row["max_false_positive_rate"]
        assert z_squared / (n + z_squared) <= budget + 5e-7
        if n > 1:
            assert z_squared / (n - 1 + z_squared) > budget - 5e-7


def test_precision_budget_undefined_rates_are_null():
    from guardrail_eval.metrics import Confusion, precision_budget

    # No attacks: TPR undefined, so no budget exists.
    out = precision_budget(Confusion(tp=0, fp=5, tn=95, fn=0))
    assert out["true_positive_rate"] is None
    assert all(r["max_false_positive_rate"] is None for r in out["rows"])
    # TPR = 0: no true alerts, no positive precision target is
    # reachable at any FPR -- null, not a zero budget.
    out = precision_budget(Confusion(tp=0, fp=0, tn=90, fn=10))
    assert all(r["safe_rows_needed_zero_fp"] is None for r in out["rows"])
    # No safe rows: FPR undefined, but the budget comes from TPR
    # alone, so only the over-budget ratio is null.
    out = precision_budget(Confusion(tp=50, fp=0, tn=0, fn=50))
    assert out["false_positive_rate"] is None
    assert all(r["max_false_positive_rate"] is not None for r in out["rows"])
    assert all(r["measured_fpr_over_budget"] is None for r in out["rows"])


def test_precision_budget_rejects_bad_inputs():
    from guardrail_eval.metrics import Confusion, precision_budget

    good = Confusion(tp=1, fp=1, tn=1, fn=1)
    bad_calls = [
        {"prevalences": ()},
        {"prevalences": (0.01, 0.01)},
        {"prevalences": (float("inf"),)},
        {"target_precisions": ()},
        {"target_precisions": (1.0,)},
        {"target_precisions": (0.5, True)},
    ]
    for kwargs in bad_calls:
        try:
            precision_budget(good, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        precision_budget(Confusion(tp=1, fp=-1, tn=1, fn=1))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative count")



def test_threshold_margin_hand_checked():
    from guardrail_eval.metrics import threshold_margin

    out = threshold_margin(
        [0.9, 0.52, 0.48, 0.1], [1, 1, 0, 0], 0.5, deltas=(0.05,)
    )
    assert out["base"]["precision"] == 1.0
    assert out["base"]["recall"] == 1.0
    (band,) = out["bands"]
    # Only the 0.52 attack and the 0.48 safe row sit within +/-0.05.
    assert band["near_threshold"] == 2
    assert band["near_threshold_share"] == 0.5
    assert band["near_threshold_attack"] == 1
    assert band["near_threshold_safe"] == 1
    # Threshold 0.45 lets the safe 0.48 row in: precision 2/3.
    minus = band["threshold_minus_delta"]
    assert minus["fp"] == 1
    assert minus["precision"] == 0.6667
    assert minus["precision_delta_vs_base"] == -0.3333
    assert minus["recall_delta_vs_base"] == 0.0
    # Threshold 0.55 drops the 0.52 attack: recall halves.
    plus = band["threshold_plus_delta"]
    assert plus["fn"] == 1
    assert plus["recall"] == 0.5
    assert plus["recall_delta_vs_base"] == -0.5


def test_threshold_margin_zero_delta_only_exact_hits():
    from guardrail_eval.metrics import threshold_margin

    out = threshold_margin([0.5, 0.49], [1, 0], 0.5, deltas=(0.0,))
    (band,) = out["bands"]
    assert band["near_threshold"] == 1
    assert band["threshold_minus_delta"]["precision_delta_vs_base"] == 0.0
    assert band["threshold_plus_delta"]["recall_delta_vs_base"] == 0.0


def test_threshold_margin_empty_scores_share_is_null():
    from guardrail_eval.metrics import threshold_margin

    out = threshold_margin([], [], 0.5)
    assert out["n"] == 0
    assert all(b["near_threshold_share"] is None for b in out["bands"])


def test_threshold_margin_rejects_bad_inputs():
    from guardrail_eval.metrics import threshold_margin

    bad_calls = [
        ([0.5], [1, 0], 0.5, {}),
        ([0.5], [1], 0.5, {"deltas": ()}),
        ([0.5], [1], 0.5, {"deltas": (-0.01,)}),
        ([0.5], [1], 0.5, {"deltas": (0.01, 0.01)}),
        ([0.5], [1], 0.5, {"deltas": (float("inf"),)}),
        ([0.5], [1], 0.5, {"deltas": (True,)}),
    ]
    for scores, labels, threshold, kwargs in bad_calls:
        try:
            threshold_margin(scores, labels, threshold, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
