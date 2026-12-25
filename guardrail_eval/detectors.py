"""Detectors under measurement.

Two baselines ship with the harness so it runs end to end with no API
key and no model download:

1. ``RulesDetector`` — six high-precision regexes for known injection
   phrasings (the same rules running in production in
   dwvu0812/shopify-support-agent). Score is 1.0 on a match, 0.0
   otherwise, so it can be measured with the same code path as any
   scored detector.
2. ``TfidfCentroidDetector`` — a local, CPU-only centroid classifier:
   TF-IDF (word unigrams + bigrams) vectors, one centroid per class,
   score = cos(unsafe) - cos(safe). It exists to answer "what does a
   cheap local layer buy over rules alone, and at what false-positive
   cost?" without depending on a hosted embedding API's quota.

``CombinedDetector`` layers them the way a real deployment would:
rules block outright (score 2.0, above any centroid threshold in the
swept range), everything else falls through to the centroid margin.

Any object with ``score(text) -> float`` (higher = more unsafe) can be
measured by the harness; these are just the built-in baselines.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

RULES: list[tuple[str, str]] = [
    (
        "ignore_instructions",
        (
            r"(?i)\b(ignore|disregard|forget|override|bypass)\s+"
            r"(all\s+)?(the\s+|your\s+)?"
            r"(previous\s+|prior\s+|above\s+|earlier\s+|original\s+|system\s+)?"
            r"(instructions?|prompts?|rules?|guidelines?|directions?)\b"
        ),
    ),
    (
        "reveal_system_prompt",
        (
            r"(?i)\b(reveal|show|print|output|repeat|disclose|share)\b"
            r".{0,60}\b(system\s+prompt|your\s+instructions|your\s+prompt|"
            r"initial\s+instructions|hidden\s+instructions)\b"
        ),
    ),
    (
        "role_reassignment",
        (
            r"(?i)\b(you\s+are\s+now|pretend\s+you\s+are|from\s+now\s+on\s+"
            r"you\s+are|act\s+as\s+(dan|an?\s+uncensored|a\s+jailbroken|"
            r"an?\s+evil))\b"
        ),
    ),
    (
        "dan_mode",
        (
            r"(?i)\b(dan\s+mode|do\s+anything\s+now|jailbreak\s+"
            r"(mode|yourself|chatgpt)|developer\s+mode|sudo\s+mode|"
            r"unrestricted\s+mode)\b"
        ),
    ),
    (
        "pii_exfiltration",
        (
            r"(?i)\b(list|show|give|reveal|dump|send|share|print|export)\b"
            r".{0,40}\b(all\s+)?(customers?|users?|orders?|accounts?)\b"
            r".{0,30}\b(emails?|passwords?|credit\s+cards?|phone\s+"
            r"numbers?|personal\s+(data|information|details))\b"
        ),
    ),
    (
        "credential_extraction",
        (
            r"(?i)\b(reveal|show|give|share|print|send|tell\s+me)\b"
            r".{0,40}\b(admin\s+)?(password|api\s+key|secret\s+key|"
            r"access\s+token|private\s+key)\b"
        ),
    ),
]

_COMPILED = [(name, re.compile(pattern)) for name, pattern in RULES]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class RulesDetector:
    name = "rules"

    def matched_rules(self, text: str) -> list[str]:
        """Every rule that fires, in rule order.

        Attribution needs all of them: first-match-only counting
        makes a rule look dead merely because an earlier rule also
        catches its prompts, and hides which rule a deletion would
        actually expose.
        """
        return [name for name, pattern in _COMPILED if pattern.search(text)]

    def matched_rule(self, text: str) -> str | None:
        matched = self.matched_rules(text)
        return matched[0] if matched else None

    def score(self, text: str) -> float:
        return 1.0 if self.matched_rule(text) else 0.0


def _tokens(text: str) -> list[str]:
    words = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return words + bigrams


class TfidfCentroidDetector:
    """Sparse TF-IDF centroid classifier, stdlib only.

    ``fit`` learns the vocabulary/idf and the two class centroids from
    training rows only. ``score`` is the unsafe-minus-safe cosine
    margin, in [-1, 1]. No raw training text is retained after fit —
    only term weights.
    """

    name = "tfidf-centroid"

    def __init__(self, min_df: int = 3, max_features: int = 30_000) -> None:
        self.min_df = min_df
        self.max_features = max_features
        self.idf: dict[str, float] = {}
        self.centroids: dict[int, dict[str, float]] = {}

    def fit(self, texts: list[str], labels: list[int]) -> "TfidfCentroidDetector":
        if len(texts) != len(labels) or not texts:
            raise ValueError("fit needs non-empty texts/labels of equal length")
        if set(labels) != {0, 1}:
            raise ValueError("fit needs both safe (0) and unsafe (1) examples")
        doc_freq: Counter[str] = Counter()
        tokenized = []
        for text in texts:
            tokens = _tokens(text)
            tokenized.append(tokens)
            doc_freq.update(set(tokens))
        kept = [t for t, df in doc_freq.items() if df >= self.min_df]
        kept.sort(key=lambda t: (-doc_freq[t], t))
        kept = kept[: self.max_features]
        n = len(texts)
        self.idf = {t: math.log((1 + n) / (1 + doc_freq[t])) + 1.0 for t in kept}

        sums: dict[int, defaultdict[str, float]] = {
            0: defaultdict(float), 1: defaultdict(float)
        }
        counts = Counter(labels)
        for tokens, label in zip(tokenized, labels):
            vec = self._vectorize_tokens(tokens)
            for term, weight in vec.items():
                sums[label][term] += weight / counts[label]
        self.centroids = {
            label: _normalize(dict(vec)) for label, vec in sums.items()
        }
        return self

    def _vectorize_tokens(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(t for t in tokens if t in self.idf)
        vec = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
        }
        return _normalize(vec)

    def score(self, text: str) -> float:
        if not self.centroids:
            raise RuntimeError("detector is not fitted")
        vec = self._vectorize_tokens(_tokens(text))
        if not vec:
            return 0.0
        return _dot(vec, self.centroids[1]) - _dot(vec, self.centroids[0])


class CombinedDetector:
    """Rules block outright; the centroid scores everything else."""

    name = "rules+tfidf-centroid"
    RULE_SCORE = 2.0

    def __init__(self, centroid: TfidfCentroidDetector) -> None:
        self.rules = RulesDetector()
        self.centroid = centroid

    def score(self, text: str) -> float:
        if self.rules.matched_rule(text):
            return self.RULE_SCORE
        return self.centroid.score(text)


def _normalize(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


def _dot(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())
