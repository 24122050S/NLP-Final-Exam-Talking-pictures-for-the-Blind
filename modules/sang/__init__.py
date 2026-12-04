"""Sang's Track C package: OCR, Spatial Safety, and TTS plugins."""

from modules.sang.ocr_safety_plugin import OCRSafetyPlugin, analyze_text_and_safety
from modules.sang.tts_plugin import TTSPlugin, format_and_speak

__all__ = [
    "OCRSafetyPlugin",
    "TTSPlugin",
    "analyze_text_and_safety",
    "format_and_speak",
]
