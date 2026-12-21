"""Deterministic Mock Plugins for Track D (Tài).

Strictly implements the 4 frozen contracts in `shared/interfaces.py`:
- `mock_check_quality`          -> `QualityOutput`
- `mock_analyze_text_and_safety`-> `OCRSafetyOutput`
- `mock_predict_caption`        -> `CaptionOutput`
- `mock_format_and_speak`       -> `SpeechOutput`

Allows full offline development, testing, and demoing of the FastAPI orchestrator
and accessible Web UI before switching `USE_REAL_PLUGINS=true`.
"""

from __future__ import annotations

import base64
import io
import math
import re
import struct
import time
import wave
from typing import List, Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from shared.interfaces import (
    CaptionOutput,
    OCRSafetyOutput,
    QualityOutput,
    SpeechOutput,
)

_VERBOSITY_WORD_LIMITS = {
    "concise": 38,
    "medium": 90,
    "detailed": 220,
}

_MARKDOWN_RE = re.compile(r"(\*\*|__|\*|_|`|#{1,6}\s*)")
_ROMAN_HISTORY_RE = re.compile(
    r"\b(?:thế\s*k[ỉỷ]|TK)\s*(XXI|XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b",
    re.IGNORECASE,
)
_ROMAN_TO_INT = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7,
    "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13,
    "XIV": 14, "XV": 15, "XVI": 16, "XVII": 17, "XVIII": 18,
    "XIX": 19, "XX": 20, "XXI": 21,
}


def _generate_mock_wav_base64(duration_s: float = 0.25, freq_hz: float = 523.25) -> str:
    """Generate a tiny valid PCM WAV chime encoded in base64 for offline `<audio>` playback."""
    sample_rate = 16000
    n_frames = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            # Gentle fade-in / fade-out envelope so the notification chime is pleasant
            env = min(1.0, i / 400.0, (n_frames - i) / 800.0)
            sample = int(6000 * env * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def mock_check_quality(image_bytes: bytes) -> QualityOutput:
    """Analyze real image resolution, brightness, and Laplacian-like sharpness."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, Exception):
        return QualityOutput(
            is_usable=False,
            issues=["corrupted_image"],
            blur_score=0.0,
            brightness=0.0,
            guidance_text="Không thể đọc được tệp ảnh. Vui lòng chụp lại hoặc chọn ảnh PNG/JPG hợp lệ.",
        )

    w, h = img.size
    # Score sharpness on a bounded size so big phone photos aren't judged unfairly
    scale = 800.0 / max(w, h)
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1 else img
    gray = np.asarray(small.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # Fast 2D Laplacian variance estimate (no OpenCV required)
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        blur_score = float(lap.var())
    else:
        blur_score = 0.0

    issues: List[str] = []
    if min(w, h) < 120:
        issues.append("low_resolution")
    if brightness < 35.0:
        issues.append("too_dark")
    elif brightness > 245.0:
        issues.append("overexposed")
    if contrast < 10.0:
        issues.append("low_contrast")
    if blur_score < 6.0:
        issues.append("too_blurry")

    is_usable = len(issues) == 0
    if is_usable:
        guidance = "Ảnh đạt chất lượng tốt, đang tiến hành nhận diện chữ và mô tả hình ảnh."
    else:
        hints = []
        if "low_resolution" in issues:
            hints.append("đưa camera lại gần hình minh họa hơn")
        if "too_dark" in issues:
            hints.append("bật thêm đèn hoặc đưa trang sách ra nơi đủ sáng")
        if "overexposed" in issues:
            hints.append("tránh ánh sáng chói trực tiếp lên trang sách")
        if "low_contrast" in issues:
            hints.append("giữ trang sách phẳng để tăng độ tương phản")
        if "too_blurry" in issues:
            hints.append("giữ chắc tay và lấy nét lại để ảnh không bị mờ")
        guidance = "Ảnh chưa đạt chuẩn để đọc lịch sử chính xác. Vui lòng " + ", ".join(hints) + "."

    return QualityOutput(
        is_usable=is_usable,
        issues=issues,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        guidance_text=guidance,
    )


def mock_analyze_text_and_safety(image_bytes: bytes, lang: str = "vi") -> OCRSafetyOutput:
    """Mock OCR + XY-Cut reading-order output for Vietnamese historical figures."""
    t0 = time.perf_counter()
    try:
        img = Image.open(io.BytesIO(image_bytes))
        w, h = img.size
        aspect = w / max(h, 1)
    except Exception:
        aspect = 1.0

    if aspect > 1.35:
        ocr_text = "1945: Cách mạng tháng Tám thành công | 1954: Chiến thắng Điện Biên Phủ"
        spatial_hint = "bố cục ngang dạng dòng thời gian từ trái sang phải"
    else:
        ocr_text = "LỊCH SỬ VIỆT NAM BẰNG TRANH — TẬP 6: HAI BÀ TRƯNG (năm 40 SCN)"
        spatial_hint = "bố cục trung tâm gồm tiêu đề phía trên và hình minh họa chính ở giữa"

    latency_ms = round((time.perf_counter() - t0) * 1000.0 + 4.2, 2)
    return OCRSafetyOutput(
        ocr_text=ocr_text,
        spatial_hint=spatial_hint,
        confidence=0.91,
        latency_ms=latency_ms,
    )


def mock_predict_caption(
    image_bytes: bytes,
    mode: str = "medium",
    ocr_context: str = "",
    page_context: str = "",
) -> CaptionOutput:
    """Mock Context/OCR-Grounded Vietnamese Historical VLM caption."""
    t0 = time.perf_counter()
    mode = mode if mode in _VERBOSITY_WORD_LIMITS else "medium"

    if "1945" in ocr_context or "Điện Biên Phủ" in ocr_context:
        base_caption = (
            "Đây là sơ đồ dòng thời gian trong sách giáo khoa Lịch sử Việt Nam trình bày hai mốc sự kiện trọng đại. "
            "Ở phía bên trái là mốc năm 1945 gắn với Cách mạng tháng Tám thành công, khai sinh nước Việt Nam Dân chủ Cộng hòa. "
            "Tiến sang bên phải là mốc năm 1954 đánh dấu chiến thắng lịch sử Điện Biên Phủ lừng lẫy năm châu. "
            "Các mốc thời gian được sắp xếp mạch lạc theo thứ tự từ trái sang phải giúp người học dễ theo dõi tiến trình kháng chiến chống thực dân Pháp."
        )
    else:
        base_caption = (
            "Đây là hình minh họa lịch sử Việt Nam thuộc tập Hai Bà Trưng, nổi bật với bố cục tròn hài hòa ở trung tâm. "
            "Phía trên hình là dòng tiêu đề Lịch sử Việt Nam bằng tranh, Tập 6: Hai Bà Trưng gắn với cuộc khởi nghĩa năm 40 sau Công nguyên. "
            "Ở giữa khung hình khắc họa hình ảnh hai vị nữ anh hùng dân tộc Trưng Trắc và Trưng Nhị với phong thái oai nghiêm, "
            "xung quanh là các họa tiết truyền thống mang đậm bản sắc văn hóa thời kỳ đầu thế kỉ I."
        )

    if page_context.strip():
        snippet = page_context.strip()[:140].rstrip(".")
        base_caption += f" Ngữ cảnh trang sách bổ sung: {snippet}."

    # Adjust verbosity according to requested mode
    max_words = _VERBOSITY_WORD_LIMITS[mode]
    words = base_caption.split()
    if len(words) > max_words:
        trimmed = " ".join(words[:max_words]).rstrip(",;:")
        if not trimmed.endswith("."):
            trimmed += "."
        caption = trimmed
    else:
        caption = base_caption

    latency_ms = round((time.perf_counter() - t0) * 1000.0 + 18.5, 2)
    return CaptionOutput(
        caption=caption,
        confidence=0.89,
        is_uncertain=False,
        latency_ms=latency_ms,
    )


def _normalize_vietnamese_history_speech(text: str) -> str:
    text = _MARKDOWN_RE.sub("", text)
    text = re.sub(r"\bTCN\b", "trước Công nguyên", text)
    text = re.sub(r"\bSCN\b", "sau Công nguyên", text)

    def _repl_roman(match: re.Match[str]) -> str:
        num = _ROMAN_TO_INT.get(match.group(1).upper())
        return f"thế kỉ {num}" if num else match.group(0)

    text = _ROMAN_HISTORY_RE.sub(_repl_roman, text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _truncate_to_sentence_budget(text: str, max_words: int) -> str:
    """Keep only complete sentences within `max_words` so speech never cuts off mid-sentence."""
    text = text.strip()
    if len(text.split()) <= max_words:
        return text

    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    kept: List[str] = []
    word_count = 0
    for sent in sentences:
        sent_words = sent.split()
        if word_count + len(sent_words) <= max_words:
            kept.append(sent)
            word_count += len(sent_words)
        else:
            break

    if kept:
        result = " ".join(kept).strip()
        if result[-1] not in ".!?…":
            result += "."
        return result

    # Fallback only if the very first sentence itself exceeds max_words:
    # cut at the last clause boundary (comma/semicolon) inside budget if possible.
    head = " ".join(text.split()[:max_words])
    last_clause = max(head.rfind(","), head.rfind(";"), head.rfind("–"), head.rfind("-"))
    if last_clause >= len(head) // 2:
        head = head[:last_clause]
    return head.rstrip(",;:–- ") + "."


def mock_format_and_speak(
    caption_out: CaptionOutput,
    ocr_out: Optional[OCRSafetyOutput] = None,
    lang: str = "vi",
    speech_rate: float = 1.0,
    verbosity_mode: str = "medium",
) -> SpeechOutput:
    """Mock Assistive Historical Narration Formatter + offline WAV audio base64."""
    t0 = time.perf_counter()
    parts: List[str] = []

    if caption_out.is_uncertain:
        parts.append("Lưu ý: Mô tả dưới đây có độ tin cậy chưa cao, bạn nên đối chiếu thêm.")

    clean_caption = _normalize_vietnamese_history_speech(caption_out.caption)
    parts.append(clean_caption)

    if ocr_out and ocr_out.ocr_text.strip():
        clean_ocr = _normalize_vietnamese_history_speech(ocr_out.ocr_text)
        # Avoid redundant repetition if key OCR snippet is already inside caption
        if clean_ocr[:25].lower() not in clean_caption.lower():
            parts.append(f"Chữ nhận diện trong hình: {clean_ocr}.")

    spoken_text = " ".join(p.strip() for p in parts if p.strip())
    max_words = _VERBOSITY_WORD_LIMITS.get(verbosity_mode, 90)
    spoken_text = _truncate_to_sentence_budget(spoken_text, max_words)

    audio_b64 = _generate_mock_wav_base64(
        duration_s=max(0.15, min(0.35, 0.25 / max(speech_rate, 0.5))),
        freq_hz=523.25 if not caption_out.is_uncertain else 392.0,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0 + 3.0, 2)

    return SpeechOutput(
        spoken_text=spoken_text,
        audio_base64=audio_b64,
        latency_ms=latency_ms,
    )
