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
