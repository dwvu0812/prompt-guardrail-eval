# prompt-guardrail-eval

**Measure a prompt-injection guardrail before it blocks your customers.**

Most teams ship a guardrail and report that it "blocked the attacks we
tried". The two numbers that decide whether it survives production are
the ones nobody measures: **precision** (of everything blocked, how
much was actually an attack — the rest are real customers turned away)
and **recall** (of all attacks, how many got through). This repo is a
small, dependency-free harness that measures both, plus the threshold
tradeoff between them and the per-prompt latency cost, with a CI gate
so a regression fails the build instead of reaching users.

It grew out of a real deployment question in
[shopify-support-agent](https://github.com/dwvu0812/shopify-support-agent):
its guardrail (6 rules + an embedding centroid) had precision/recall
**not measured** because the hosted embedding API quota blocked the
holdout run. This harness removes that dependency — the learned layer
here is a local TF-IDF centroid, CPU-only, no API key — and fixes the
protocol: the threshold is tuned on a validation split and reported
on a test split that neither fitting nor tuning touched.

## Measured results (2026-12-16)

Dataset: [quickium/prompt-security-v0](https://huggingface.co/datasets/quickium/prompt-security-v0)
`train` split only (the commercial-clean split; `train_nc` is CC BY-NC
research-only and is never touched), English rows only: 37,070 rows,
exact-duplicate texts dropped (0 found), stratified by (label, domain)
with seed 42 into train 33,070 / validation 2,000 / test 2,000.
Threshold chosen on validation under bars precision ≥ 0.95 and
recall ≥ 0.90; numbers below are the untouched **test** split.
Full aggregate report: [`results/quickium-train-en-2026-12-16.json`](results/quickium-train-en-2026-12-16.json)
(no raw dataset rows are redistributed — see Licensing).

| Detector | Threshold | Precision | Recall | F1 | False-positive rate | TP / FP / TN / FN | p95 latency* |
|---|---:|---:|---:|---:|---:|---|---:|
| Rules (6 regexes) | 1.000 | **1.000** | 0.155 | 0.269 | 0.000 | 165 / 0 / 937 / 898 | 0.51 ms |
| TF-IDF centroid (local) | 0.015 | 0.946 | 0.894 | 0.919 | 0.058 | 950 / 54 / 883 / 113 | 0.56 ms |
| Rules + TF-IDF centroid | 0.015 | 0.946 | **0.895** | **0.920** | 0.058 | 951 / 54 / 883 / 112 | 1.09 ms |

\* Per-prompt scoring latency on the machine that ran the measurement;
treat as order-of-magnitude, not a benchmark.

**Honest status: the bars were not both met.** No threshold on
validation reached precision ≥ 0.95 *and* recall ≥ 0.90 at once
(best validation point: 0.952 / 0.898), so the harness fell back to
the best-F1 point under the precision bar and said so
(`bars_met: "precision_bar_only"`), and on test the combined detector
landed just under both bars (0.946 / 0.895). That gap is the finding,
not a rounding error to hide: a cheap local centroid gets close, and
closing the last point is what a hosted embedding model or a
fine-tuned classifier has to justify its cost against.

### Failure log (test split, combined detector)

- **Rules alone are precise and mostly blind:** precision 1.000,
  recall 0.155 — they catch 20.4% of prompt-injection rows and 0% of
  PII rows. Rules are a floor, not a guardrail.
- **Safe PII-domain rows are all blocked:** 17/17 safe PII rows were
  flagged (they read like the PII-exfiltration rows the centroid
  learned from; unsafe PII recall is 98.4%). This is the single
  biggest false-positive bucket per capita.
- **Hard negatives cost the most:** safe prompt-injection-domain rows
  (benign prompts that discuss injection) were blocked at 12.2%,
  versus 1.6% for plain safe rows. Over-defense concentrates exactly
  where the topic words overlap.
- **Prompt injection is the recall gap:** unsafe PI recall 86.7%
  versus unsafe PII 98.4%.

### Caveat that applies to every number above

The dataset card states this corpus **is not a benchmark**: it was
deduplicated by exact text hash only, so near-duplicates remain and a
random holdout can leak. These results are therefore
**in-distribution estimates** for comparing detectors and thresholds
under one fixed protocol — not benchmark scores, and not a claim
about performance on your traffic. Measure on your own labeled
prompts before choosing a threshold for production; the harness takes
any JSONL file for exactly that.

## Usage

```bash
# Your own labeled prompts: {"text": ..., "label": 0|1, "domain": ..., "language": ...}
python -m guardrail_eval.cli --input prompts.jsonl --language "" --out results/run.json

# Fail CI when the combined detector misses your bars on the test split
python -m guardrail_eval.cli --input prompts.jsonl --language "" \
    --min-precision 0.95 --min-recall 0.90 --gate
```

Reproduce the table above (needs `pyarrow` + `huggingface_hub` only
for the download; the harness itself is stdlib-only):

```bash
pip install pyarrow huggingface_hub
python -c "from huggingface_hub import hf_hub_download; \
  hf_hub_download('quickium/prompt-security-v0', 'train.parquet', \
  repo_type='dataset', local_dir='.')"
python -m guardrail_eval.cli --input train.parquet \
    --out results/quickium-train-en-2026-12-16.json
```

## How it works

```
labeled rows ──► dedupe exact texts ──► stratified split (seed 42)
                                          ├─ train      ──► fit TF-IDF centroid
                                          ├─ validation ──► choose threshold under
                                          │                 precision/recall bars
                                          └─ test       ──► report: precision, recall,
                                                            F1, FPR, per-domain
                                                            breakdown, p50/p95 latency
```

- **Detectors** (`guardrail_eval/detectors.py`): the 6 production
  rules from shopify-support-agent, a TF-IDF (word unigram + bigram)
  centroid classifier scoring `cos(unsafe) − cos(safe)`, and the
  layered combination (rules block outright, centroid scores the
  rest). Any object with `score(text) -> float` can be measured the
  same way — plug in a hosted embedding centroid or a fine-tuned
  model and compare under the identical protocol.
- **Threshold choice** (`guardrail_eval/metrics.py`): preference
  order is stated in code — both bars, then precision bar only, then
  best F1 — and the report always records which case happened.
- **Ranking metrics:** every report also carries threshold-free
  ROC-AUC (Mann-Whitney, ties count half) and average precision
  (step-wise PR area; no-skill baseline is prevalence, not 0.5) on
  both validation and test. One operating point cannot tell a bad
  threshold from a detector that cannot rank attacks above
  customers at all; these can. Undefined cases (single-class
  split) report `null`, never an invented 0 or 1. The published
  2026-12-16 results above predate these fields and have not been
  re-measured with them yet.
- **Tests:** 20 pytest cases covering metric math (including
  hand-checked AUC/AP tie cases), honest bar-miss
  reporting, rule precision on benign topic questions, split
  determinism/stratification, and the CLI gate. CI runs them on every
  push; no API key or dataset download needed.

## Licensing

Code: MIT. Dataset: quickium/prompt-security-v0 `train` is the
commercial-clean split but mixes sources, including one GPL-3.0 slice
and one ODC-BY source, so **raw rows are never redistributed here** —
only aggregate metrics. Download the dataset from Hugging Face under
its own terms to reproduce.
