"""Input Quality Gate Plugin for Track A (Đạt — modules/dat/quality_gate_plugin.py).

Pure Python + Pillow + NumPy (no OpenCV dependency), calibrated directly on all 1,629
real Vietnamese historical figures in `Dataset/` (`max_side <= 512` grayscale analysis):
  - Real dataset baseline:
      min_side   : min=91,   p1=92,   p5=266,  p50=733
      blur_var   : min=41.9, p1=92.8, p5=211,  p50=1692
      brightness : min=41.4, p1=82.2, p50=182, p99=237, max=247.3
      std        : min=16.8, p1=23.9, p50=68.1
      p99 - p01  : min=97.0, p1=123,  p50=223

Compatible with both `shared/interfaces.py` (`QualityOutput`) and Tài's
`modules/tai/app/registry.py` (`dat_mod.check_quality(image_bytes)` or
`dat_mod.QualityGatePlugin().check_quality(image_bytes)`).

Also provides `QualityGatePlugin.diagnose(image_bytes)` returning `QualityDiagnostics`
with soft advisory signals (`needs_adaptive_preprocess`, `adaptive_reasons`, `skew_deg`)
so Track C's Adaptive Preprocessing can trigger CLAHE / Deskew / Sharpen selectively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from shared.interfaces import QualityOutput

# Hard-rejection thresholds (calibrated for ~0% FRR on valid book/SGK scans)
MIN_RESOLUTION_PX = 80
TOO_DARK_BRIGHTNESS = 35.0
OVEREXPOSED_BRIGHTNESS = 248.0
OVEREXPOSED_MAX_STD = 20.0
OVEREXPOSED_MAX_SPAN = 60.0
LOW_CONTRAST_STD = 12.0
LOW_CONTRAST_SPAN = 35.0
TOO_BLURRY_VAR = 32.0

# Soft adaptive-preprocessing advisory thresholds (image remains usable)
MILD_LOW_LIGHT_BRIGHTNESS = 90.0
MILD_LOW_CONTRAST_STD = 26.0
MILD_LOW_CONTRAST_SPAN = 110.0
MILD_BLUR_VAR = 120.0
SKEW_ADAPTIVE_DEG = 4.5
SKEW_MIN_IMPROVEMENT_RATIO = 1.18  # Avoid false skew triggers on uniform/radial art

ANALYSIS_MAX_SIDE = 512
SKEW_MAX_SIDE = 160
SKEW_ANGLES = (-12.0, -8.0, -5.0, -3.0, 0.0, 3.0, 5.0, 8.0, 12.0)

_ISSUE_GUIDANCE_VI: Dict[str, str] = {
    "corrupted_image": "Không thể đọc được tệp ảnh. Vui lòng chụp lại hoặc chọn ảnh PNG/JPG hợp lệ.",
    "low_resolution": "Ảnh có độ phân giải quá nhỏ. Vui lòng đưa máy lại gần trang sách hơn và chụp lại.",
    "too_dark": "Ảnh quá tối. Vui lòng bật đèn hoặc di chuyển ra nơi có ánh sáng tốt hơn rồi chụp lại.",
    "overexposed": "Ảnh bị chói sáng hoặc cháy sáng. Vui lòng tránh ánh đèn chiếu trực tiếp và chụp lại.",
    "low_contrast": "Ảnh có độ tương phản quá thấp hoặc ống kính bị che khuất. Vui lòng kiểm tra ống kính và chụp lại.",
    "too_blurry": "Ảnh bị mờ hoặc rung tay. Vui lòng giữ chắc điện thoại, lấy nét vào hình và chụp lại.",
}


@dataclass
class QualityDiagnostics:
    """Rich quality assessment extending `shared.interfaces.QualityOutput`."""

    output: QualityOutput
    width: int
    height: int
    contrast_std: float
    contrast_span: float
    skew_deg: float
    needs_adaptive_preprocess: bool
    adaptive_reasons: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _fast_percentiles_u8(gray_u8: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> Tuple[float, float]:
    """Exact p01/p99 from a 256-bin histogram (~2x faster than np.percentile on uint8)."""
    hist = np.bincount(gray_u8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    total = float(cdf[-1])
    lo = int(np.searchsorted(cdf, total * (p_low / 100.0)))
    hi = int(np.searchsorted(cdf, total * (p_high / 100.0)))
    return float(lo), float(hi)


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    """Fast pure-NumPy 5-point discrete Laplacian variance (no OpenCV needed)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def _estimate_skew_deg(gray_pil: Image.Image) -> float:
    """Fast horizontal-projection skew estimator on a small edge map (<=160px)."""
    w, h = gray_pil.size
    if min(w, h) < 40:
        return 0.0
    scale = min(1.0, SKEW_MAX_SIDE / float(max(w, h)))
    if scale < 1.0:
        small = gray_pil.resize(
            (max(8, int(w * scale)), max(8, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    else:
        small = gray_pil

    arr = np.asarray(small, dtype=np.float32)
    # Horizontal/vertical edge proxy emphasizing text rows
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    thresh = float(np.percentile(gy, 85))
    if thresh < 8.0:
        return 0.0
    edge_bin = (gy >= thresh).astype(np.float32)
    if float(edge_bin.mean()) < 0.02:
        return 0.0

    edge_img = Image.fromarray((edge_bin * 255.0).astype(np.uint8), mode="L")
    scores: Dict[float, float] = {}
    for ang in SKEW_ANGLES:
        rot = edge_img if ang == 0.0 else edge_img.rotate(ang, resample=Image.Resampling.NEAREST, fillcolor=0)
        proj = np.asarray(rot, dtype=np.float32).sum(axis=1)
        scores[ang] = float(proj.var())

    base_score = max(scores.get(0.0, 0.0), 1e-6)
    best_ang = max(scores, key=lambda a: scores[a])
    best_score = scores[best_ang]
    if abs(best_ang) >= SKEW_ADAPTIVE_DEG and (best_score / base_score) >= SKEW_MIN_IMPROVEMENT_RATIO:
        return float(best_ang)
    return 0.0


def _build_guidance_text(issues: List[str], needs_adaptive: bool) -> str:
    if not issues:
        if needs_adaptive:
            return "Ảnh đạt chất lượng sử dụng được. Hệ thống sẽ tự động cải thiện ánh sáng hoặc độ nét trước khi đọc."
        return "Ảnh đạt chất lượng tốt."
    parts = [_ISSUE_GUIDANCE_VI[i] for i in issues if i in _ISSUE_GUIDANCE_VI]
    if not parts:
        return "Ảnh chưa đạt chuẩn chất lượng. Vui lòng chụp lại rõ nét hơn."
    # Keep spoken guidance concise: prioritize up to 2 key issues for blind users
    return " ".join(parts[:2])


class QualityGatePlugin:
    """Calibrated input quality gate for Vietnamese historical book/SGK images."""

    def __init__(
        self,
        min_resolution: int = MIN_RESOLUTION_PX,
        dark_threshold: float = TOO_DARK_BRIGHTNESS,
        overexposed_threshold: float = OVEREXPOSED_BRIGHTNESS,
        overexposed_max_std: float = OVEREXPOSED_MAX_STD,
        overexposed_max_span: float = OVEREXPOSED_MAX_SPAN,
        low_contrast_std: float = LOW_CONTRAST_STD,
        low_contrast_span: float = LOW_CONTRAST_SPAN,
        blur_threshold: float = TOO_BLURRY_VAR,
        estimate_skew: bool = False,
    ) -> None:
        self.min_resolution = min_resolution
        self.dark_threshold = dark_threshold
        self.overexposed_threshold = overexposed_threshold
        self.overexposed_max_std = overexposed_max_std
        self.overexposed_max_span = overexposed_max_span
        self.low_contrast_std = low_contrast_std
        self.low_contrast_span = low_contrast_span
        self.blur_threshold = blur_threshold
        self.estimate_skew = estimate_skew

    def diagnose(self, image_bytes: bytes) -> QualityDiagnostics:
        """Analyze raw image bytes and return hard gate + adaptive preprocessing signals."""
        t0 = time.perf_counter()

        if not image_bytes:
            out = QualityOutput(
                is_usable=False,
                issues=["corrupted_image"],
                blur_score=0.0,
                brightness=0.0,
                guidance_text=_ISSUE_GUIDANCE_VI["corrupted_image"],
            )
            return QualityDiagnostics(
                output=out,
                width=0,
                height=0,
                contrast_std=0.0,
                contrast_span=0.0,
                skew_deg=0.0,
                needs_adaptive_preprocess=False,
                adaptive_reasons=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            with Image.open(io.BytesIO(image_bytes)) as raw_im:
                # Avoid unnecessary full-image copy from exif_transpose when no Orientation tag exists
                exif = raw_im.getexif()
                im = ImageOps.exif_transpose(raw_im) if (exif and exif.get(274, 1) != 1) else raw_im
                w, h = im.size
                gray_pil = im.convert("L")
                scale = min(1.0, ANALYSIS_MAX_SIDE / float(max(w, h, 1)))
                if scale < 1.0:
                    gray_eval = gray_pil.resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.BILINEAR,
                    )
                else:
                    gray_eval = gray_pil
                gray_u8 = np.asarray(gray_eval, dtype=np.uint8)
                gray = gray_u8.astype(np.float32)
        except (UnidentifiedImageError, OSError, ValueError, Exception):
            out = QualityOutput(
                is_usable=False,
                issues=["corrupted_image"],
                blur_score=0.0,
                brightness=0.0,
                guidance_text=_ISSUE_GUIDANCE_VI["corrupted_image"],
            )
            return QualityDiagnostics(
                output=out,
                width=0,
                height=0,
                contrast_std=0.0,
                contrast_span=0.0,
                skew_deg=0.0,
                needs_adaptive_preprocess=False,
                adaptive_reasons=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        brightness = float(gray.mean())
        contrast_std = float(gray.std())
        p01, p99 = _fast_percentiles_u8(gray_u8, 1.0, 99.0)
        contrast_span = float(p99 - p01)
        blur_score = _compute_laplacian_variance(gray)

        issues: List[str] = []
        if min(w, h) < self.min_resolution:
            issues.append("low_resolution")
        if brightness < self.dark_threshold:
            issues.append("too_dark")
        elif brightness > self.overexposed_threshold and (
            contrast_std < self.overexposed_max_std or contrast_span < self.overexposed_max_span
        ):
            issues.append("overexposed")
        if contrast_std < self.low_contrast_std or contrast_span < self.low_contrast_span:
            issues.append("low_contrast")
        if blur_score < self.blur_threshold:
            issues.append("too_blurry")

        is_usable = len(issues) == 0

        # Soft adaptive-preprocessing signals (only computed if image is usable)
        adaptive_reasons: List[str] = []
        skew_deg = 0.0
        if is_usable:
            if self.dark_threshold <= brightness < MILD_LOW_LIGHT_BRIGHTNESS:
                adaptive_reasons.append("mild_low_light")
            if contrast_std < MILD_LOW_CONTRAST_STD or contrast_span < MILD_LOW_CONTRAST_SPAN:
                adaptive_reasons.append("mild_low_contrast")
            if self.blur_threshold <= blur_score < MILD_BLUR_VAR:
                adaptive_reasons.append("mild_blur")
            if self.estimate_skew:
                skew_deg = _estimate_skew_deg(gray_eval)
                if abs(skew_deg) >= SKEW_ADAPTIVE_DEG:
                    adaptive_reasons.append(f"skewed:{skew_deg:+.0f}deg")

        needs_adaptive = len(adaptive_reasons) > 0
        guidance = _build_guidance_text(issues, needs_adaptive)

        out = QualityOutput(
            is_usable=is_usable,
            issues=issues,
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            guidance_text=guidance,
        )
        return QualityDiagnostics(
            output=out,
            width=w,
            height=h,
            contrast_std=round(contrast_std, 2),
            contrast_span=round(contrast_span, 2),
            skew_deg=round(skew_deg, 1),
            needs_adaptive_preprocess=needs_adaptive,
            adaptive_reasons=adaptive_reasons,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def check_quality(self, image_bytes: bytes) -> QualityOutput:
        """Public plugin contract matching `shared.interfaces.QualityOutput`."""
        return self.diagnose(image_bytes).output


_DEFAULT_GATE: Optional[QualityGatePlugin] = None


def check_quality(image_bytes: bytes) -> QualityOutput:
    """Module-level entry point called by `modules/tai/app/registry.py`."""
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = QualityGatePlugin()
    return _DEFAULT_GATE.check_quality(image_bytes)
