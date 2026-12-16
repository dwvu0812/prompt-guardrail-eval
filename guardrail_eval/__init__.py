"""Measure prompt-injection guardrails instead of vibing them."""

from .detectors import CombinedDetector, RulesDetector, TfidfCentroidDetector
from .evaluate import evaluate
from .metrics import choose_threshold, confusion_at

__all__ = [
    "CombinedDetector",
    "RulesDetector",
    "TfidfCentroidDetector",
    "choose_threshold",
    "confusion_at",
    "evaluate",
]
