"""Track B (Bản): OCR-Aware & Page-Context Grounded Vietnamese VLM, Confidence Filter,
and Master Evaluation Suite for Talking Pictures for the Blind.
"""

from modules.ban.caption_plugin import CaptionPlugin
from modules.ban.factuality_filter import (
    FactualityReport,
    HistoricalFactualityVerifier,
    calibrate_threshold_on_val,
    compute_ngram_repetition_ratio,
)

__all__ = [
    "CaptionPlugin",
    "FactualityReport",
    "HistoricalFactualityVerifier",
    "calibrate_threshold_on_val",
    "compute_ngram_repetition_ratio",
]
