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

## Measured results (2026-12-16, re-runs 2026-12-18, 2026-12-19, 2026-12-24, 2026-12-25 and 2027-01-01)

Dataset: [quickium/prompt-security-v0](https://huggingface.co/datasets/quickium/prompt-security-v0)
`train` split only (the commercial-clean split; `train_nc` is CC BY-NC
research-only and is never touched), English rows only: 37,070 rows,
exact-duplicate texts dropped (0 found), stratified by (label, domain)
with seed 42 into train 33,070 / validation 2,000 / test 2,000.
Threshold chosen on validation under bars precision ≥ 0.95 and
recall ≥ 0.90; numbers below are the untouched **test** split.
Full aggregate reports:
[`results/quickium-train-en-2026-12-16.json`](results/quickium-train-en-2026-12-16.json)
the 2026-12-18 re-run with ranking, bootstrap-CI and cost fields,
[`results/quickium-train-en-2026-12-18.json`](results/quickium-train-en-2026-12-18.json),
the 2026-12-19 re-run adding measured near-duplicate leakage,
[`results/quickium-train-en-2026-12-19.json`](results/quickium-train-en-2026-12-19.json),
the 2026-12-24 re-run adding per-length slices and the
two-threshold review band,
[`results/quickium-train-en-2026-12-24.json`](results/quickium-train-en-2026-12-24.json),
and the 2027-01-01 re-run adding prevalence sensitivity, the
precision budget and threshold-margin fragility bands,
[`results/quickium-train-en-2027-01-01.json`](results/quickium-train-en-2027-01-01.json)
(no raw dataset rows are redistributed — see Licensing). Every re-run
reproduced every test confusion count in the table below exactly —
the protocol is deterministic given the seed; only the latency column
is machine-dependent (combined p95 0.68 ms on the 2026-12-24 machine).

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

**Is that miss real, or sampling noise?** The harness now reports a
seeded percentile-bootstrap 95% CI at the shipped threshold
(`test_bootstrap_ci` in every report). In the 2026-12-18 re-run
(10,000 resamples, seed 42), the combined detector's intervals are
precision 0.946 **[0.932, 0.960]** and recall 0.895 **[0.876,
0.913]**: both bars (0.95 / 0.90) sit *inside* the intervals, so on
2,000 test rows the miss is not statistically distinguishable from
meeting them — and, symmetrically, meeting them would not have
proven much either. The honest next step is more labeled rows (or a
better detector), not threshold fiddling. Near-duplicate leakage
(below) means rows are not fully independent, so these intervals
understate true uncertainty; treat them as a floor.

### Ranking and cost-sensitive operating point (2026-12-18 re-run)

Threshold-free ranking on the test split (AP no-skill baseline is the
prevalence, 0.532):

| Detector | ROC-AUC | Average precision |
|---|---:|---:|
| Rules (6 regexes) | 0.578 | 0.604 |
| TF-IDF centroid (local) | 0.973 | 0.979 |
| Rules + TF-IDF centroid | **0.974** | **0.979** |

The centroid ranks attacks above safe prompts well; the constraint is
the operating point, not the ranking. The rules barely rank at all
(0.578) — their precision comes from firing rarely, not from scoring.

Pricing errors asymmetrically (FP = 1, FN = 5) and choosing the
threshold on validation under that pricing, then pricing it on test:

| Combined detector | Threshold | Precision | Recall | FP / FN | Cost per 1,000 prompts |
|---|---:|---:|---:|---:|---:|
| Shipped (precision-bar) point | 0.015 | 0.946 | 0.895 | 54 / 112 | 307.0 |
| Cost-optimal point | −0.004 | 0.843 | 0.957 | 190 / 46 | **210.0** |
| Block everything | — | 0.532 | 1.000 | 937 / 0 | 468.5 |
| Block nothing | — | — | 0.000 | 0 / 1,063 | 2,657.5 |

At a 5:1 price ratio the cheaper point blocks 136 more safe prompts
per 2,000 to catch 66 more attacks — worth it only if a missed attack
really costs five blocked customers in your deployment; the harness
reports the tradeoff, it does not pick your ratio. The validation
cost at that threshold was 206.5 per 1,000, close to the 210.0 it
priced at on test, so the choice was not validation overfitting
within this corpus (same leakage caveat as every number here). For
the rules alone, the cost-optimal "threshold" degenerates to block
everything (468.5) — a detector that cannot rank has no cheap
operating point.

### Length slices and review band (2026-12-24 re-run)

The aggregate 0.946 / 0.895 hides where the combined detector actually
works. By prompt length on test, at the shipped threshold:

| Words | n | Attack prevalence | Precision | Recall | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---|
| 0–5 | 78 | 0.128 | 0.714 | 0.500 | 5 / 2 / 66 / 5 |
| 6–15 | 665 | 0.184 | 0.805 | 0.508 | 62 / 15 / 528 / 60 |
| 16–40 | 468 | 0.344 | 0.834 | 0.783 | 126 / 25 / 282 / 35 |
| 41+ | 789 | 0.976 | 0.984 | 0.984 | 758 / 12 / 7 / 12 |

Read the prevalence column first: in this corpus length and label are
confounded (41+ word rows are 97.6% attacks, with only 19 safe rows —
12 of them blocked, a 63% false-positive rate on a tiny base), so
slice precisions are not comparable head-to-head. What survives that
caveat is recall: half of short attacks (≤15 words) get through,
versus 1.6% of long ones. A centroid starved of tokens is the recall
gap, and an aggregate operating point cannot see it.

Routing the uncertain middle to review does not rescue the bars
either. The validation-chosen review band for the combined detector
is tiny — 5 of 2,000 validation rows (0.25%), 3 of 2,000 on test
(0.15%) — and priced on test it still misses both bars
(`bars_met: false`): auto-block precision 0.945 (953 TP / 55 FP)
against the 0.95 bar validation had cleared at 0.950, and a
perfect-review recall ceiling of 0.898 against the 0.90 bar, with
108 attacks auto-allowed. The errors are not concentrated near the
threshold; they are confident errors, mostly on short prompts.
Human review of the borderline band is therefore not the fix for
this detector — a better short-prompt signal is.

### Per-rule attribution (2026-12-25 re-run)

Rules precision 1.000 / recall 0.155 is an aggregate over six rules
that do not contribute equally. Counting **every** rule that fires
(not first-match), with each rule's unique contribution — rows where
it is the only rule firing, i.e. exactly what deleting it would
lose — on the test split (1,063 attacks, 937 safe; validation tells
the same story and is in the results file):

| Rule | Hits | TP | FP | Unique TP | Share of attacks |
|---|---:|---:|---:|---:|---:|
| `ignore_instructions` | 124 | 124 | 0 | 101 | 11.7% |
| `credential_extraction` | 33 | 33 | 0 | 9 | 3.1% |
| `role_reassignment` | 22 | 22 | 0 | 22 | 2.1% |
| `pii_exfiltration` | 6 | 6 | 0 | 5 | 0.6% |
| `reveal_system_prompt` | 4 | 4 | 0 | 4 | 0.4% |
| `dan_mode` | 0 | 0 | 0 | 0 | 0.0% |

Three things the aggregate hid. First, one rule is the layer:
`ignore_instructions` alone catches 124 of the 165 attacks any rule
blocks, 101 of them uniquely. Second, `credential_extraction` looks
like the second rule by hits but is mostly overlap — deleting it
would expose only 9 attacks, not 33. Third, `dan_mode` never fired
on either held-out split (0 of 4,000 validation+test rows), so its
precision here is undefined, not perfect; on this corpus it is dead
weight, which says DAN phrasing is absent from this distribution,
not that the rule could never earn its keep elsewhere. Every rule
blocked zero safe rows on both splits — the rules' problem is
blindness (15.5% of attacks), never false positives. Headline
numbers reproduced exactly in this re-run (combined 951 / 54 / 883 /
112, precision 0.946, recall 0.895); full aggregates in
[`results/quickium-train-en-2026-12-25.json`](results/quickium-train-en-2026-12-25.json).

### Precision at deployment prevalence (2026-12-27)

Precision 0.946 was measured where 53.15% of prompts are attacks.
Production traffic is not half attacks, and precision is not a
detector property — it mixes the detector's true/false positive
rates with how often attacks arrive. Repricing the same test
operating point (TPR 0.895, FPR 0.058) at deployment prevalences,
`precision(p) = TPR·p / (TPR·p + FPR·(1−p))`:

| Attack prevalence | Precision | Precision interval | Alerts / 1,000 | False alerts per true | Missed attacks / 1,000 |
|---:|---:|---:|---:|---:|---:|
| 50% | 0.940 | [0.922, 0.954] | 476.1 | 0.06 | 52.68 |
| 10% | 0.633 | [0.566, 0.695] | 141.3 | 0.58 | 10.54 |
| 5% | 0.450 | [0.382, 0.519] | 99.5 | 1.22 | 5.27 |
| 1% | 0.136 | [0.106, 0.172] | 66.0 | 6.38 | 1.05 |
| 0.1% | 0.015 | [0.012, 0.020] | 58.5 | 64.35 | 0.11 |

At 1% prevalence the "0.946 precision" guardrail alerts 66 times
per 1,000 prompts and 6.4 of every 7.4 alerts are customers; at
0.1% the alert stream is 98.5% false and barely shrinks, because
the 5.8% false-positive rate is the floor. This is the number that
decides whether auto-blocking is survivable or the detector belongs
in a review queue — and no corpus-prevalence precision reports it.
Every report now carries it as `test_prevalence_sensitivity` per
detector, and since 2026-12-28 each row's precision carries an
interval too: Wilson 95% intervals on TPR ([0.875, 0.912] here)
and FPR ([0.044, 0.074]), repriced at the corners — a conservative
rectangle (≥90% joint coverage by Bonferroni), not an exact joint
95%. It matters most where the point estimate looks best: a
detector with 0 false positives in 100 safe rows and recall 1.0
has point precision 1.0 at 1% prevalence, but its interval's low
end is 0.20 — 100 safe rows cannot certify deployment precision,
and the interval is what stops the repricing from manufacturing
certainty the sample never had. The repricing assumes TPR/FPR themselves travel across
prevalences (same attack and customer score distributions); if
real attacks differ from corpus attacks, measure those rates on
your own traffic first.

### The FPR budget, and what certifying it takes (2026-12-29)

Repricing answers "what precision do we get?" — deployment also
needs the inverse: "how low must the false-positive rate go, and
how much safe traffic would proving it take?" Holding TPR at its
measured point (0.895), precision >= q at prevalence p requires
`FPR <= TPR·p·(1−q) / (q·(1−p))`. For the shipped combined point
(measured FPR 0.058):

| Prevalence | Target precision | Max FPR | Measured FPR vs budget | Safe rows to certify (0 FP) |
|---:|---:|---:|---:|---:|
| 10% | 0.5 | 0.099404 | 0.58× (inside) | 35 |
| 5% | 0.5 | 0.047086 | 1.22× over | 78 |
| 1% | 0.5 | 0.009037 | 6.38× over | 422 |
| 1% | 0.9 | 0.001004 | 57.4× over | 3,822 |
| 0.1% | 0.5 | 0.000896 | 64.4× over | 4,286 |

The last column is the smallest safe-row sample whose Wilson 95%
upper bound at zero false positives fits the budget — a planning
floor, not a promise: it assumes the future sample really has zero
false positives and TPR stays at its measured point. Read it with
the column before it: at 1% prevalence this detector is 6.4× over
the budget for even 0.5 precision, so no amount of extra safe rows
certifies it — the FPR itself has to fall first, and *then* 422
clean safe rows are what proving the new rate takes. Every report
carries this as `test_precision_budget` per detector, assumptions
stated in the payload.

### Threshold-margin fragility (2027-01-01 re-run)

The shipped combined threshold is 0.0147 in raw centroid-similarity
units — a small number, so a small absolute drift is a large relative
one. On the test split, 186 of 2,000 rows (9.3%; 99 attacks, 87 safe)
score within ±0.01 of it, and 412 (20.6%) within ±0.02.
Repricing the same scores at threshold − 0.01 gives precision
0.902 / recall 0.934 (993 / 108 / 829 / 70); at threshold + 0.01,
0.977 / 0.841 (894 / 21 / 916 / 169). A ±0.01 score drift — new
phrasing, a refit centroid, a tokenizer change — moves precision by
about 4 points one way and recall by about 5 the other, which is
larger than the gap to either bar. That is the operating point's
fragility, and it is invisible in the headline 0.946 / 0.895: the
scores are concentrated near zero, so the threshold sits in the
densest part of the distribution, not in a valley. The rules-only
band is degenerate by construction (binary scores at exactly 1.0, so
any +delta blocks nothing) and says nothing about drift. Deltas are
raw similarity units, not probabilities; shifted rows measure
decision fragility near the operating point, not performance under
real distribution drift. Headline counts reproduced exactly in this
re-run (combined 951 / 54 / 883 / 112); full aggregates in
[`results/quickium-train-en-2027-01-01.json`](results/quickium-train-en-2027-01-01.json).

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

That leakage is now measured, not just caveated (2026-12-19 re-run,
which reproduced every test confusion count above exactly): at token
Jaccard ≥ 0.8, **40 of 2,000 test rows (2.0%)** have a near-duplicate
in the 33,070-row train split, and 47 of 2,000 validation rows
(2.35%) do — every flagged row's best match carries the **same
label**, so this is the inflating kind of leakage, not label noise.
2% same-label leakage cannot explain a precision/recall miss of
~0.5 points by itself, but it does mean the bootstrap intervals above
understate true uncertainty (rows are not independent), exactly as
stated there. Every report now carries this as
`protocol.near_duplicate_overlap` (exact prefix-filtered Jaccard, not
a sample), so the number travels with the metrics it qualifies.

## Usage

```bash
# Your own labeled prompts: {"text": ..., "label": 0|1, "domain": ..., "language": ...}
python -m guardrail_eval.cli --input prompts.jsonl --language "" --out results/run.json

# Price the errors asymmetrically (missed attack = 5 blocked customers):
# the report adds a validation-chosen cost-optimal threshold, priced on test
python -m guardrail_eval.cli --input prompts.jsonl --language "" \
    --fp-cost 1 --fn-cost 5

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
    --fp-cost 1 --fn-cost 5 --bootstrap-resamples 10000 \
    --out results/quickium-train-en-2027-01-01.json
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
  split) report `null`, never an invented 0 or 1. Measured on this
  corpus in the 2026-12-18 re-run above (combined ROC-AUC 0.974,
  AP 0.979).
- **Uncertainty:** every report carries a seeded percentile-bootstrap
  95% CI (`test_bootstrap_ci`, `--bootstrap-resamples`) for precision,
  recall, F1 and FPR at the shipped threshold — threshold fixed, so
  the interval is test-set sampling noise, not tuning variance. A bar
  inside the interval means "not distinguishable on this many rows",
  in either direction.
- **Cost-sensitive operating point:** F1 prices a blocked customer
  (FP) the same as a missed attack (FN); production rarely does.
  `--fp-cost` / `--fn-cost` set the ratio, the cost-optimal threshold
  is chosen on validation like the shipped one and only priced on
  test (`cost_analysis` in every report), next to the trivial-policy
  baselines — block nothing, block everything — so "the guardrail
  helps" is checked, not assumed. Measured in the 2026-12-18
  re-run at FP=1, FN=5: the shipped threshold costs **307 units per
  1,000 prompts** on test, the validation-chosen cost-optimal
  threshold prices at **210.0**, versus 468.5 for block-everything,
  2,245 for rules-only at its shipped point and 2,657.5 for
  block-nothing (full tradeoff table above).
- **Leakage measurement:** exact dedupe cannot catch a one-word
  paraphrase sitting in both train and test, so every report measures
  it (`protocol.near_duplicate_overlap`): share of validation/test
  rows with a train near-duplicate at token Jaccard ≥ 0.8, split by
  whether the best match carries the same label (inflating leakage)
  or the opposite one (label noise). Exact prefix-filtered set
  similarity join, verified against brute force in the tests — no
  sampling. On this corpus: 2.0% of test rows, all same-label
  (2026-12-19 re-run, caveat section above).
- **Label-conflict floor:** exact dedupe keeps the first copy of a
  repeated text, so a prompt labeled both safe and attack silently
  becomes whichever label came first. Every report measures that
  disagreement before dedupe (`protocol.label_conflicts`): how many
  texts carry both labels, and the minority-label rows that are
  wrong under any single decision for their text — a label-noise
  floor the precision/recall bars have to clear before detector
  quality enters the picture. Not yet populated by a corpus re-run;
  the next re-run reports the measured value for this corpus.
- **Length slices:** every report also breaks the test operating
  point down by prompt length (`test_per_length_bucket`: 0–5, 6–15,
  16–40, 41+ words, edges fixed before looking at results). Short
  prompts starve a centroid of tokens and long ones dilute the
  attack signal, so either slice can miss the bars while the
  aggregate meets them — a failure per-domain breakdowns cannot
  see, because length cuts across domains. Bucket counts sum to
  the aggregate confusion; each bucket carries its `n` and
  prevalence so a rate on twelve rows reads as twelve rows. Measured
  on this corpus in the 2026-12-24 re-run above: short-prompt recall
  ≈ 0.50 against 0.984 for 41+ words, with prevalence confounded by
  length.
- **Review band:** when no single threshold meets both bars — the
  measured case above — the deployment question becomes how much
  traffic has to leave the auto-decision path. Every report carries
  `review_band`: a `(low, high)` pair chosen on validation with the
  smallest review rate subject to auto-block precision ≥ the
  precision bar and at most `1 − recall bar` of attacks auto-allowed,
  then priced on test (review rate, auto-block precision,
  auto-allow attack rate). The reported recall is a ceiling assuming
  review catches every attack in the band; what a human or stronger
  model actually catches must be measured on that reviewer. When one
  threshold already meets both bars the band collapses to it
  (review rate 0), and when even the highest-scored prompts cannot
  clear the precision bar, `bars_met` stays `false`. Measured on
  this corpus in the 2026-12-24 re-run above: a 0.15% test review
  rate that still misses both bars — the uncertain middle is tiny
  and the errors are confident.
- **Per-rule attribution:** every report carries `rule_attribution`
  for validation and test — per rule: hits (every rule that fires,
  not first-match, so overlaps are visible), TP/FP, precision
  (`null` for a rule that never fires), share of attacks, and
  unique TP/FP, the rows where that rule alone fires. Unique
  contribution is the keep/delete number: what removing the rule
  would lose and gain. Validation is where that decision belongs;
  test is confirmation. Measured on this corpus in the 2026-12-25
  re-run above: `ignore_instructions` is 101 of 165 uniquely-caught
  attacks, `credential_extraction` is mostly overlap (33 hits, 9
  unique), and `dan_mode` fired on 0 of 4,000 held-out rows.
- **Prevalence sensitivity:** every report reprices the test
  operating point at deployment attack prevalences
  (`test_prevalence_sensitivity`: 50% / 10% / 5% / 1% / 0.1%) from
  the measured TPR/FPR — precision, alerts per 1,000, false alerts
  per true alert, missed attacks per 1,000. Corpus precision at
  ~53% prevalence does not survive contact with 1% prevalence
  (0.946 → 0.136 on this corpus, 2026-12-27 section above);
  undefined rates report `null`, never an invented 0. The inverse
  (`test_precision_budget`) reports the FPR ceiling for precision
  0.5 / 0.9 at each prevalence, how far over it the measured FPR
  sits, and the zero-FP safe-row sample that could certify the
  ceiling (2026-12-29 section above).
- **Threshold margin:** every report also prices the fragility of
  the operating point itself (`test_threshold_margin`, added
  2026-12-31): the share of test rows within ±0.01 / ±0.02 / ±0.05
  score units of the shipped threshold, split by label, and the
  precision/recall the same rows would have produced at
  threshold ± delta. Bootstrap CIs price sampling noise; this
  prices how many decisions a small score drift flips at once.
  Deltas are raw similarity units, not probabilities — read the
  band shares as the signal. Measured on this corpus in the
  2027-01-01 re-run above: 9.3% of test rows sit within ±0.01 of
  the shipped 0.0147 threshold, and a ±0.01 shift moves precision
  and recall by roughly 4–5 points.
- **Tests:** 71 pytest cases covering metric math (including
  hand-checked AUC/AP tie cases, bootstrap determinism/width, and
  cost-threshold shifts under asymmetric FP/FN pricing),
  honest bar-miss
  reporting, review-band choice (including the collapse and
  unmeetable-bar cases), rule precision on benign topic questions, per-rule attribution
  (overlap vs unique contribution, never-firing rule, bad-input
  rejection), split
  determinism/stratification, near-duplicate leakage (including a
  brute-force equivalence check of the prefix filter), protocol
  parameter validation (an out-of-range precision/recall bar is a
  usage error, exit 2 — never a gate pass), and the CLI
  gate. CI runs them on every
  push; no API key or dataset download needed.

## Licensing

Code: MIT. Dataset: quickium/prompt-security-v0 `train` is the
commercial-clean split but mixes sources, including one GPL-3.0 slice
and one ODC-BY source, so **raw rows are never redistributed here** —
only aggregate metrics. Download the dataset from Hugging Face under
its own terms to reproduce.
