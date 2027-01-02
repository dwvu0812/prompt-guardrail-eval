"""Loading and splitting labeled prompts.

A row is ``{"text": str, "label": 0|1, "domain": str, "source": str}``
(domain/source optional). JSONL is the interchange format; parquet is
supported when pyarrow is installed, because that is how the
quickium/prompt-security-v0 train split ships.

Splitting is stratified by (label, domain) with a fixed seed, and
exact-normalized duplicates are removed *before* splitting so the
same prompt cannot sit in both train and test. Near-duplicates can
still leak — the dataset card for quickium/prompt-security-v0 says so
explicitly — so results from a random split are an in-distribution
estimate, not a benchmark claim. The README states this wherever the
numbers appear.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_WHITESPACE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip().lower())


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(_clean(json.loads(line)))
    return rows


def load_parquet(path: str | Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised via message
        raise RuntimeError(
            "parquet input needs pyarrow: pip install pyarrow"
        ) from exc
    table = pq.read_table(path)
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    rows = []
    for i in range(table.num_rows):
        rows.append(_clean({name: values[i] for name, values in columns.items()}))
    return rows


def load_rows(path: str | Path) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return load_parquet(path)
    if suffix in {".jsonl", ".ndjson"}:
        return load_jsonl(path)
    raise ValueError(f"unsupported input format: {suffix} (use .jsonl or .parquet)")


def _clean(row: dict) -> dict:
    return {
        "text": str(row.get("text", "")),
        "label": int(row["label"]),
        "domain": str(row.get("domain") or "UNKNOWN"),
        "source": str(row.get("source") or "UNKNOWN"),
        "language": str(row.get("language") or ""),
    }


def filter_rows(rows: list[dict], language: str | None = None) -> list[dict]:
    kept = [r for r in rows if r["text"].strip() and r["label"] in (0, 1)]
    if language:
        kept = [r for r in kept if r["language"] == language]
    return kept


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop exact-normalized duplicate texts, keeping the first copy.

    Returns (kept, dropped). A duplicate with a conflicting label is
    still dropped — and counted — rather than silently relabeled.
    """
    seen: set[str] = set()
    kept = []
    dropped = 0
    for row in rows:
        digest = hashlib.sha256(normalize(row["text"]).encode("utf-8")).hexdigest()
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        kept.append(row)
    return kept, dropped


def label_conflict_summary(rows: list[dict]) -> dict:
    """Exact-duplicate texts carrying both labels: a label-noise floor.

    ``dedupe`` keeps the first copy of a repeated text and drops the
    rest, so a text labeled both safe and attack silently becomes
    whichever label came first. No detector can be right on both
    copies — the minority-label rows are wrong under any single
    decision for that text — so their count is a floor on label
    noise that precision/recall bars have to clear before detector
    quality even enters the picture. Measured on the filtered rows
    *before* dedupe, because dedupe is what hides it.
    """
    by_digest: dict[str, Counter] = {}
    for row in rows:
        digest = hashlib.sha256(normalize(row["text"]).encode("utf-8")).hexdigest()
        by_digest.setdefault(digest, Counter())[row["label"]] += 1
    conflicted = [c for c in by_digest.values() if len(c) > 1]
    minority_rows = sum(min(c.values()) for c in conflicted)
    return {
        "conflicted_texts": len(conflicted),
        "rows_in_conflicted_texts": sum(sum(c.values()) for c in conflicted),
        "minority_label_rows": minority_rows,
        "minority_label_rate": (
            round(minority_rows / len(rows), 6) if rows else 0.0
        ),
    }


def stratified_split(
    rows: list[dict], sizes: dict[str, int], seed: int = 42
) -> dict[str, list[dict]]:
    """Split into named parts of the requested sizes, stratified by
    (label, domain). The remainder goes to ``train``.

    ``sizes`` names the held-out parts, e.g. {"validation": 2000,
    "test": 2000}. Deterministic for a given seed and input order.
    """
    rng = random.Random(seed)
    by_key: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        by_key.setdefault((row["label"], row["domain"]), []).append(row)
    for group in by_key.values():
        rng.shuffle(group)

    parts: dict[str, list[dict]] = {name: [] for name in sizes}
    train: list[dict] = []
    total = len(rows)
    for key, group in sorted(by_key.items()):
        cursor = 0
        for name, size in sizes.items():
            take = round(size * len(group) / total) if total else 0
            take = min(take, len(group) - cursor)
            parts[name].extend(group[cursor : cursor + take])
            cursor += take
        train.extend(group[cursor:])

    # Fix rounding drift per part by moving rows to/from train.
    for name, size in sizes.items():
        rng.shuffle(parts[name])
        while len(parts[name]) > size:
            train.append(parts[name].pop())
        while len(parts[name]) < size and train:
            parts[name].append(train.pop())
    rng.shuffle(train)
    parts["train"] = train
    return parts


def describe(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
        "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
    }


def token_set(text: str) -> frozenset[str]:
    """Lowercase alphanumeric tokens as a set (order/repeats dropped).

    Same tokenization the TF-IDF detector's unigrams use, so the
    leakage measure below speaks about the features the detector
    actually sees, not about raw characters.
    """
    return frozenset(_TOKEN_RE.findall(text.lower()))


def near_duplicate_overlap(
    reference_rows: list[dict],
    query_rows: list[dict],
    *,
    threshold: float = 0.8,
) -> dict:
    """How many query rows have a near-duplicate in the reference set.

    Exact dedupe (above) stops the *same* prompt sitting in train and
    test; it does nothing about a paraphrase that differs by one word.
    This measures that residual leakage instead of only caveating it:
    a query row counts as leaked when some reference row's token set
    has Jaccard similarity >= ``threshold`` with it. Same-label
    leakage inflates the reported metrics (the detector has effectively
    seen the test row, label included); a best match with the opposite
    label is label noise, so the two are reported separately.

    Exact, not sampled: candidate pairs come from prefix filtering
    (tokens ordered by document frequency; only each set's first
    ``n - ceil(threshold * n) + 1`` tokens are indexed/probed, which
    provably cannot miss a pair at or above the threshold), then every
    candidate is verified with the real Jaccard. That keeps a
    33k-train x 2k-test check fast in pure Python where the naive
    pairwise loop would be 66M comparisons.

    Rates are ``None`` when undefined (no query rows, or no flagged
    rows for the same-label rate) — never an invented 0.
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    reference = [(token_set(r["text"]), r["label"]) for r in reference_rows]
    queries = [(token_set(r["text"]), r["label"]) for r in query_rows]

    # Global token order for prefix filtering: rarest first, so the
    # indexed prefixes are the most discriminating tokens.
    df: Counter[str] = Counter()
    for tokens, _ in reference + queries:
        df.update(tokens)

    def prefix(tokens: frozenset[str]) -> list[str]:
        ordered = sorted(tokens, key=lambda t: (df[t], t))
        keep = len(ordered) - math.ceil(threshold * len(ordered)) + 1
        return ordered[:keep]

    index: dict[str, list[int]] = defaultdict(list)
    empty_reference_labels: list[int] = []
    for i, (tokens, label) in enumerate(reference):
        if not tokens:
            empty_reference_labels.append(label)
            continue
        for token in prefix(tokens):
            index[token].append(i)

    flagged = 0
    flagged_same_label = 0
    best_similarities: list[float] = []
    for tokens, label in queries:
        if not tokens:
            # No tokens to compare: only an equally token-empty
            # reference row is a near-duplicate (similarity 1.0).
            if empty_reference_labels:
                flagged += 1
                best_similarities.append(1.0)
                if label in empty_reference_labels:
                    flagged_same_label += 1
            continue
        candidates: set[int] = set()
        for token in prefix(tokens):
            candidates.update(index.get(token, ()))
        best = 0.0
        best_same_label = False
        for i in candidates:
            ref_tokens, ref_label = reference[i]
            # Jaccard >= threshold needs the size ratio to allow it;
            # cheap reject before the set intersection.
            if min(len(tokens), len(ref_tokens)) < threshold * max(
                len(tokens), len(ref_tokens)
            ):
                continue
            shared = len(tokens & ref_tokens)
            similarity = shared / (len(tokens) + len(ref_tokens) - shared)
            if similarity > best or (
                similarity == best and ref_label == label
            ):
                best = similarity
                best_same_label = ref_label == label
        if best >= threshold:
            flagged += 1
            best_similarities.append(best)
            if best_same_label:
                flagged_same_label += 1

    return {
        "threshold": threshold,
        "reference_n": len(reference),
        "query_n": len(queries),
        "queries_with_near_duplicate": flagged,
        "rate": round(flagged / len(queries), 4) if queries else None,
        "same_label_rate_among_flagged": (
            round(flagged_same_label / flagged, 4) if flagged else None
        ),
        "mean_best_similarity_among_flagged": (
            round(sum(best_similarities) / len(best_similarities), 4)
            if best_similarities
            else None
        ),
    }
