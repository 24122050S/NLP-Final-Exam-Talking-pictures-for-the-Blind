"""Shared plugin input/output contracts (frozen in Phase 0).

Matches TEAM_ROLES.md Section 2.2 so all four tracks (Dat, Ban, Sang, Tai)
can develop and test independently with zero merge conflicts.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class QualityOutput:                  # ĐẠT trả về
    is_usable: bool
    issues: List[str]                 # VD: ["too_blurry", "too_dark", "occluded"]
    blur_score: float
    brightness: float
    guidance_text: str                # Câu nhắc chụp lại khi ảnh lỗi


@dataclass
class CaptionOutput:                  # BẢN trả về (hoặc Đạt nếu chạy fallback Baseline)
    caption: str
    confidence: float                 # 0.0 -> 1.0
    is_uncertain: bool                # True nếu nghi ngờ ảo giác (dưới ngưỡng an toàn)
    latency_ms: float


@dataclass
class OCRSafetyOutput:                # SANG trả về (Plugin 1)
    ocr_text: str                     # Chữ đọc được từ nhãn thuốc/biển báo ("" nếu không có)
    spatial_hint: str                 # Gợi ý vị trí/vật cản: VD "ở giữa", "bên phải" ("" nếu không cần)
    confidence: float
    latency_ms: float


@dataclass
class SpeechOutput:                   # SANG trả về (Plugin 2)
    spoken_text: str                  # Câu hoàn chỉnh đã hợp nhất caption + OCR cho người khiếm thị
    audio_base64: Optional[str]       # File âm thanh mp3/wav dạng base64 từ TTS
    latency_ms: float
