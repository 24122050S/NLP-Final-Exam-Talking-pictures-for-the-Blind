"""Plugin 2 (Sang): Assistive Narration Formatter & Edge-TTS Engine.

Implements TEAM_ROLES.md contract:
    format_and_speak(
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput],
        lang: str,
        speech_rate: float,
    ) -> SpeechOutput

Features:
- Smart narration fusion: merges caption, OCR text, and spatial safety hints
  without redundant repetition.
- Uncertainty safety phrasing when caption_out.is_uncertain is True.
- Edge-TTS streaming directly in RAM (no temp files written to disk) -> MP3 base64.
- Safe async execution inside both standard Python scripts and active event loops
  (Google Colab / Jupyter / FastAPI).
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import logging
import re
import time
import unicodedata
from typing import Any, Optional, Set

from shared.interfaces import CaptionOutput, OCRSafetyOutput, SpeechOutput

logger = logging.getLogger(__name__)

DEFAULT_VOICES = {
    "vi": "vi-VN-HoaiMyNeural",
    "vi_male": "vi-VN-NamMinhNeural",
    "en": "en-US-JennyNeural",
    "en_male": "en-US-GuyNeural",
}

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_tokens(text: str) -> Set[str]:
    """Normalize text into lowercase accent-folded word tokens for overlap checks."""
    if not text:
        return set()
    decomposed = unicodedata.normalize("NFD", text.lower())
    no_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    no_punct = _PUNCT_RE.sub(" ", no_accents)
    return {tok for tok in no_punct.split() if len(tok) > 1}


def _overlap_ratio(candidate: str, reference: str) -> float:
    """Return fraction of candidate tokens already covered by reference."""
    cand_tokens = _normalize_tokens(candidate)
    if not cand_tokens:
        return 1.0
    ref_tokens = _normalize_tokens(reference)
    if not ref_tokens:
        return 0.0
    return len(cand_tokens & ref_tokens) / float(len(cand_tokens))


def _ensure_period(text: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?":
        return f"{cleaned}."
    return cleaned


def _truncate_cleanly(text: str, max_chars: int) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return cut if cut else cleaned[:max_chars].strip()


def _lowercase_leading_char(text: str) -> str:
    if not text:
        return ""
    # Preserve acronyms like "LED", "USB", "Paracetamol" (only lowercase first char if second is lowercase)
    if len(text) >= 2 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def format_rate_string(speech_rate: float) -> str:
    """Convert float multiplier (0.8..1.5) to Edge-TTS rate string ('-20%'..'+50%')."""
    clamped = max(0.5, min(2.0, float(speech_rate)))
    delta_pct = int(round((clamped - 1.0) * 100))
    return f"{delta_pct:+d}%"


_VI_UNIT_PATTERNS = (
    # Dates & expiry labels first so slashes are spoken naturally
    (re.compile(r"\bHSD\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"hạn sử dụng ngày \1 tháng \2 năm \3"),
    (re.compile(r"\bHSD\s*:?\s*(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"hạn sử dụng tháng \1 năm \2"),
    (re.compile(r"\bNSX\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"ngày sản xuất ngày \1 tháng \2 năm \3"),
    (re.compile(r"\bNSX\s*:?\s*(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"ngày sản xuất tháng \1 năm \2"),
    (re.compile(r"\bHSD\b", re.IGNORECASE), "hạn sử dụng"),
    (re.compile(r"\bNSX\b", re.IGNORECASE), "ngày sản xuất"),
    (re.compile(r"\bEXP\b", re.IGNORECASE), "hạn sử dụng"),
    (re.compile(r"\bMFG\b", re.IGNORECASE), "ngày sản xuất"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), r"ngày \1 tháng \2 năm \3"),
    (re.compile(r"\b(\d{1,2})/(\d{4})\b"), r"tháng \1 năm \2"),
    # Dosage & packaging units
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mcg\b", re.IGNORECASE), r"\1 mi-crô-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mg\b", re.IGNORECASE), r"\1 mi-li-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*ml\b", re.IGNORECASE), r"\1 mi-li-lít"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE), r"\1 ki-lô-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*g\b", re.IGNORECASE), r"\1 gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*kcal\b", re.IGNORECASE), r"\1 ki-lô-ca-lo"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*%"), r"\1 phần trăm"),
    (re.compile(r"\b(\d+)\s*v/(lần|ngày)\b", re.IGNORECASE), r"\1 viên một \2"),
    (re.compile(r"/(lần|ngày|hộp|vỉ|gói)\b", re.IGNORECASE), r" một \1"),
)

_EN_UNIT_PATTERNS = (
    (re.compile(r"\bEXP\s*:?\s*", re.IGNORECASE), "expiration date "),
    (re.compile(r"\bMFG\s*:?\s*", re.IGNORECASE), "manufactured date "),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mcg\b", re.IGNORECASE), r"\1 micrograms"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mg\b", re.IGNORECASE), r"\1 milligrams"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*ml\b", re.IGNORECASE), r"\1 milliliters"),
)


def normalize_text_for_speech(text: str, lang: str = "vi") -> str:
    """Expand common medicine label units, abbreviations, and dates for natural TTS."""
    normalized = _MULTI_SPACE_RE.sub(" ", (text or "")).strip()
    if not normalized:
        return ""
    patterns = _VI_UNIT_PATTERNS if lang.lower().startswith("vi") else _EN_UNIT_PATTERNS
    for regex, replacement in patterns:
        normalized = regex.sub(replacement, normalized)
    return _MULTI_SPACE_RE.sub(" ", normalized).strip()


def format_narration(
    caption_out: Optional[CaptionOutput],
    ocr_out: Optional[OCRSafetyOutput] = None,
    lang: str = "vi",
    max_ocr_chars: int = 160,
    overlap_threshold: float = 0.75,
) -> str:
    """Merge caption, OCR text, and spatial safety hint into a concise spoken prompt."""
    is_vi = lang.lower().startswith("vi")
    parts = []

    raw_caption = (caption_out.caption or "").strip() if caption_out else ""
    is_uncertain = bool(caption_out.is_uncertain) if caption_out else False

    raw_ocr = (ocr_out.ocr_text or "").strip() if ocr_out else ""
    raw_spatial = (ocr_out.spatial_hint or "").strip() if ocr_out else ""

    # 1. Urgent safety warnings go first so blind users react immediately
    is_urgent_hazard = raw_spatial.lower().startswith(("chú ý", "caution"))
    if raw_spatial and is_urgent_hazard:
        parts.append(_ensure_period(raw_spatial))

    # 2. Main visual caption (with uncertainty hedge when confidence is low)
    if raw_caption:
        if is_uncertain:
            prefix = (
                "Ảnh chưa đủ rõ để chắc chắn, có thể là "
                if is_vi
                else "The image is not clear enough to be sure, it might be "
            )
            parts.append(_ensure_period(prefix + _lowercase_leading_char(raw_caption)))
        else:
            parts.append(_ensure_period(raw_caption))

    # 3. OCR text (skip if already redundant with caption)
    if raw_ocr:
        concise_ocr = _truncate_cleanly(raw_ocr, max_ocr_chars)
        if not raw_caption or _overlap_ratio(concise_ocr, raw_caption) < overlap_threshold:
            if raw_caption:
                ocr_prefix = "Trên đó có chữ: " if is_vi else "It says: "
            else:
                ocr_prefix = "Nội dung chữ đọc được: " if is_vi else "Detected text: "
            parts.append(_ensure_period(ocr_prefix + concise_ocr))

    # 4. Non-urgent spatial hint (skip if already mentioned in caption)
    if raw_spatial and not is_urgent_hazard:
        combined_so_far = " ".join(parts)
        if not combined_so_far or _overlap_ratio(raw_spatial, combined_so_far) < overlap_threshold:
            parts.append(_ensure_period(raw_spatial))

    # 5. Safe fallback if everything is empty
    if not parts:
        return (
            "Không nhận diện được nội dung rõ ràng trong ảnh, vui lòng thử chụp lại."
            if is_vi
            else "Could not clearly recognize the image content, please try taking the photo again."
        )

    return _MULTI_SPACE_RE.sub(" ", " ".join(parts)).strip()


async def _synthesize_edge_tts_bytes(
    text: str,
    voice: str,
    rate_str: str,
) -> bytes:
    """Stream MP3 audio bytes from Microsoft Edge-TTS directly into RAM."""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            buffer.extend(chunk["data"])
    return bytes(buffer)


def _run_coro_safely(coro: Any) -> Any:
    """Run an async coroutine safely from both sync scripts and running event loops."""
    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if not loop_running:
        return asyncio.run(coro)

    # Active loop detected (e.g. Google Colab / Jupyter / FastAPI sync worker)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


class TTSPlugin:
    """Assistive Narration Formatter + Edge-TTS speech synthesizer."""

    def __init__(
        self,
        vi_voice: str = DEFAULT_VOICES["vi"],
        en_voice: str = DEFAULT_VOICES["en"],
        max_ocr_chars: int = 160,
        synthesize_audio: bool = True,
    ) -> None:
        self.vi_voice = vi_voice
        self.en_voice = en_voice
        self.max_ocr_chars = int(max_ocr_chars)
        self.synthesize_audio = bool(synthesize_audio)

    def _select_voice(self, lang: str) -> str:
        return self.vi_voice if lang.lower().startswith("vi") else self.en_voice

    async def format_and_speak_async(
        self,
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput] = None,
        lang: str = "vi",
        speech_rate: float = 1.0,
    ) -> SpeechOutput:
        """Async version ideal for FastAPI endpoints."""
        start = time.perf_counter()
        spoken_text = format_narration(
            caption_out=caption_out,
            ocr_out=ocr_out,
            lang=lang,
            max_ocr_chars=self.max_ocr_chars,
        )

        audio_b64: Optional[str] = None
        if self.synthesize_audio and spoken_text:
            voice = self._select_voice(lang)
            rate_str = format_rate_string(speech_rate)
            tts_text = normalize_text_for_speech(spoken_text, lang=lang)
            try:
                audio_bytes = await _synthesize_edge_tts_bytes(
                    text=tts_text,
                    voice=voice,
                    rate_str=rate_str,
                )
                if audio_bytes:
                    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            except Exception as exc:
                logger.warning("Edge-TTS synthesis failed (fallback to text only): %s", exc)
                audio_b64 = None

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SpeechOutput(
            spoken_text=spoken_text,
            audio_base64=audio_b64,
            latency_ms=round(elapsed_ms, 2),
        )

    def format_and_speak(
        self,
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput] = None,
        lang: str = "vi",
        speech_rate: float = 1.0,
    ) -> SpeechOutput:
        """Sync entry point matching TEAM_ROLES.md plugin signature."""
        return _run_coro_safely(
            self.format_and_speak_async(
                caption_out=caption_out,
                ocr_out=ocr_out,
                lang=lang,
                speech_rate=speech_rate,
            )
        )


_DEFAULT_TTS_PLUGIN: Optional[TTSPlugin] = None


def format_and_speak(
    caption_out: CaptionOutput,
    ocr_out: Optional[OCRSafetyOutput] = None,
    lang: str = "vi",
    speech_rate: float = 1.0,
) -> SpeechOutput:
    """Module-level entry point matching TEAM_ROLES.md plugin signature."""
    global _DEFAULT_TTS_PLUGIN
    if _DEFAULT_TTS_PLUGIN is None:
        _DEFAULT_TTS_PLUGIN = TTSPlugin()
    return _DEFAULT_TTS_PLUGIN.format_and_speak(
        caption_out=caption_out,
        ocr_out=ocr_out,
        lang=lang,
        speech_rate=speech_rate,
    )
