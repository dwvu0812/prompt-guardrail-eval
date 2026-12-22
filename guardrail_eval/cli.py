"""CLI: measure guardrail detectors on a labeled prompt file.

Examples:
    # quickium/prompt-security-v0 train split (download it first, see README)
    python -m guardrail_eval.cli --input train.parquet --out results/run.json

    # your own labeled prompts
    python -m guardrail_eval.cli --input prompts.jsonl --language "" --gate

``--gate`` exits non-zero when the combined detector misses the
precision/recall bars on the test split, so CI can fail on a guardrail
regression instead of discovering it from blocked customers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load_rows
from .evaluate import evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help=".jsonl or .parquet rows")
    parser.add_argument("--out", help="write the full JSON report here")
    parser.add_argument("--language", default="en",
                        help='keep only this language ("" for all)')
    parser.add_argument("--validation-n", type=int, default=2000)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-precision", type=float, default=0.95)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000,
                        help="bootstrap replicates for test CIs (seeded)")
    parser.add_argument("--fp-cost", type=float, default=1.0,
                        help="cost of blocking one safe prompt (ratio only)")
    parser.add_argument("--fn-cost", type=float, default=1.0,
                        help="cost of missing one unsafe prompt (ratio only)")
    parser.add_argument("--gate", action="store_true",
                        help="exit 1 if rules+tfidf-centroid misses the bars on test")
    args = parser.parse_args(argv)

    try:
        rows = load_rows(args.input)
        report = evaluate(
            rows,
            language=args.language or None,
            validation_n=args.validation_n,
            test_n=args.test_n,
            seed=args.seed,
            min_precision=args.min_precision,
            min_recall=args.min_recall,
            max_train=args.max_train,
            bootstrap_resamples=args.bootstrap_resamples,
            fp_cost=args.fp_cost,
            fn_cost=args.fn_cost,
        )
    except (OSError, ValueError) as exc:
        # Bad input path/format or invalid protocol parameter: a
        # usage error (exit 2), not a gate verdict and not a traceback.
        # In particular an out-of-range bar must never reach the gate,
        # where a negative bar would pass unconditionally.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    split = report["protocol"]["split"]
    print(
        f"rows: train={split['train']['n']} "
        f"validation={split['validation']['n']} test={split['test']['n']} "
        f"(exact duplicates dropped: "
        f"{report['protocol']['exact_duplicates_dropped']})"
    )
    for name, result in report["detectors"].items():
        test = result["test"]
        choice = result["threshold_choice"]
        latency = result["test_latency"]
        print(
            f"{name:22s} threshold={choice['threshold']:.4f} "
            f"({choice['bars_met']})  "
            f"test precision={test['precision']:.3f} recall={test['recall']:.3f} "
            f"f1={test['f1']:.3f} fpr={test['false_positive_rate']:.3f}  "
            f"tp={test['tp']} fp={test['fp']} tn={test['tn']} fn={test['fn']}  "
            f"roc_auc={result['test_ranking']['roc_auc']} "
            f"ap={result['test_ranking']['average_precision']}  "
            f"p95={latency['p95_ms']:.2f}ms"
        )
        ci = result["test_bootstrap_ci"]
        print(
            f"{'':22s} 95% CI precision "
            f"[{ci['precision']['ci_low']:.3f}, {ci['precision']['ci_high']:.3f}] "
            f"recall [{ci['recall']['ci_low']:.3f}, {ci['recall']['ci_high']:.3f}] "
            f"(bootstrap x{ci['n_resamples']}, seed {ci['seed']})"
        )
        cost = result["cost_analysis"]
        baselines = cost["validation_choice"][
            "validation_baselines_cost_per_1000"
        ]
        print(
            f"{'':22s} cost fp={cost['fp_cost']:g} fn={cost['fn_cost']:g}: "
            f"test cost/1000 shipped="
            f"{cost['test_at_shipped_threshold']['cost_per_1000']:.1f} "
            f"cost-optimal(validation t="
            f"{cost['validation_choice']['threshold']:.4f})="
            f"{cost['test_at_cost_optimal_threshold']['cost_per_1000']:.1f} "
            f"validation block-nothing={baselines['block_nothing']:.1f}"
        )
    overlap = report["protocol"]["near_duplicate_overlap"]["test_vs_train"]
    print(
        f"near-duplicate leakage: {overlap['queries_with_near_duplicate']}"
        f"/{overlap['query_n']} test rows have a train near-duplicate "
        f"(token Jaccard >= {overlap['threshold']}, "
        f"rate={overlap['rate']}, same-label among flagged="
        f"{overlap['same_label_rate_among_flagged']})"
    )
    print("caveat:", report["protocol"]["caveat"])

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")

    if args.gate:
        test = report["detectors"]["rules+tfidf-centroid"]["test"]
        if test["precision"] < args.min_precision or test["recall"] < args.min_recall:
            print(
                f"GATE FAILED: precision {test['precision']:.3f} "
                f"(bar {args.min_precision}), recall {test['recall']:.3f} "
                f"(bar {args.min_recall})",
                file=sys.stderr,
            )
            return 1
        print("gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
