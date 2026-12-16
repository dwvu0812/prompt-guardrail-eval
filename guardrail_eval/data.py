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
import random
import re
from collections import Counter
from pathlib import Path

_WHITESPACE = re.compile(r"\s+")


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
