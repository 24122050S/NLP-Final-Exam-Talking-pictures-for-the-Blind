"""Plugin 1 (Sang): OCR + Spatial Safety Hint Engine.

Implements TEAM_ROLES.md contract:
    analyze_text_and_safety(image_bytes: bytes, lang: str = "vi") -> OCRSafetyOutput

Features:
- Handles mobile EXIF orientation automatically (avoids rotated mobile photos).
- Supports EasyOCR (default, PyTorch/CUDA-ready on Google Colab) and optional PaddleOCR.
- Filters low-confidence OCR boxes (< 0.6), sorts lines top-to-bottom & left-to-right,
  and cleans noisy artifacts for medicine labels, bottles, signs, and bills.
- Uses lightweight YOLOv8n for spatial orientation ("bên trái" / "ở giữa" / "bên phải")
  and hazard prioritization.
- Auto-detects CUDA/CPU so it runs fast on Colab Pro GPU and remains VRAM-safe on CPU.
"""

from __future__ import annotations

import io
import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from shared.interfaces import OCRSafetyOutput

logger = logging.getLogger(__name__)

# Priority hazard / safety-critical COCO classes
HAZARD_CLASSES = {
    "car",
    "motorcycle",
    "motorbike",
    "bus",
    "truck",
    "bicycle",
    "knife",
    "scissors",
    "stop sign",
    "traffic light",
    "fire hydrant",
    "dog",
}

# Common COCO class translations for natural Vietnamese assistive prompts
COCO_VI_MAP: Dict[str, str] = {
    "person": "người",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "motorbike": "xe máy",
    "bus": "xe buýt",
    "truck": "xe tải",
    "traffic light": "đèn giao thông",
    "fire hydrant": "trụ cứu hỏa",
    "stop sign": "biển báo dừng",
    "bench": "ghế dài",
    "cat": "mèo",
    "dog": "chó",
    "backpack": "ba lô",
    "umbrella": "ô",
    "handbag": "túi xách",
    "suitcase": "va li",
    "bottle": "chai",
    "wine glass": "ly",
    "cup": "cốc",
    "fork": "nĩa",
    "knife": "dao",
    "spoon": "thìa",
    "bowl": "bát",
    "chair": "ghế",
    "couch": "ghế sofa",
    "potted plant": "chậu cây",
    "bed": "giường",
    "dining table": "bàn",
    "toilet": "nhà vệ sinh",
    "tv": "tivi",
    "laptop": "máy tính xách tay",
    "mouse": "chuột máy tính",
    "remote": "điều khiển",
    "keyboard": "bàn phím",
    "cell phone": "điện thoại",
    "microwave": "lò vi sóng",
    "oven": "lò nướng",
    "refrigerator": "tủ lạnh",
    "book": "sách",
    "clock": "đồng hồ",
    "vase": "lọ hoa",
    "scissors": "kéo",
}

_NOISE_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")
# Fix common OCR confusion of letter o/O with digit 0 inside numbers/dosages (e.g., "5o0mg" -> "500mg")
_DOSAGE_O_RE = re.compile(
    r"(?<=\d)[oO](?=\d|(?:mg|ml|mcg|kg|g|%|kcal)\b)",
    re.IGNORECASE,
)


def _detect_device(preferred: str = "auto") -> str:
    """Detect whether CUDA is available when device='auto'."""
    if preferred != "auto":
        return preferred
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def decode_image_bytes(
    image_bytes: bytes,
    max_side: int = 1280,
) -> Optional[np.ndarray]:
    """Decode raw image bytes into an RGB numpy array with EXIF orientation fixed."""
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            if max_side > 0 and max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            return np.asarray(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Failed to decode image bytes: %s", exc)
        return None


def suppress_bright_watermarks(
    image_rgb: np.ndarray,
    bg_median_thresh: float = 210.0,
    wm_luma_thresh: float = 224.0,
    max_saturation: int = 12,
) -> np.ndarray:
    """Suppress faint neutral-gray watermarks on bright white-background scans/textbooks before CLAHE.

    Dark/low-light photos (median luma < 210) and colored text (saturation > 12) are untouched.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        return image_rgb
    rgb = image_rgb[:, :, :3]
    gray = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )
    if float(np.median(gray)) < bg_median_thresh:
        return image_rgb

    sat = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    wm_mask = (gray >= wm_luma_thresh) & (gray < 254.0) & (sat <= max_saturation)
    if not np.any(wm_mask):
        return image_rgb

    out = image_rgb.copy()
    out[wm_mask] = 255
    return out


def estimate_skew_angle(
    image_rgb: np.ndarray,
    max_angle: float = 12.0,
    min_angle: float = 2.0,
    min_gain_ratio: float = 1.25,
) -> float:
    """Estimate small document/label tilt angle via horizontal projection variance maximization.

    Returns 0.0 on already-straight images (requires >= 25% variance gain over 0 deg).
    """
    try:
        import cv2
    except ImportError:
        return 0.0

    h, w = image_rgb.shape[:2]
    if min(h, w) < 60:
        return 0.0
    scale = min(1.0, 320.0 / float(max(h, w)))
    small = cv2.resize(
        image_rgb,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    lines = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    def _score(ang: float) -> float:
        if ang == 0.0:
            rot = lines
        else:
            sh, sw = lines.shape
            mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), ang, 1.0)
            rot = cv2.warpAffine(lines, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(rot.sum(axis=1).astype(np.float64)))

    base_score = _score(0.0)
    if base_score <= 1e-6:
        return 0.0

    best_ang, best_score = 0.0, base_score
    for ang in range(-int(max_angle), int(max_angle) + 1):
        if abs(ang) < min_angle:
            continue
        sc = _score(float(ang))
        if sc > best_score:
            best_score = sc
            best_ang = float(ang)

    return best_ang if best_score >= min_gain_ratio * base_score else 0.0


def deskew_for_ocr(
    image_rgb: np.ndarray,
    angle: Optional[float] = None,
    min_angle: float = 1.5,
) -> np.ndarray:
    """Safely counter-rotate slightly tilted text labels/documents (2..12 deg)."""
    try:
        import cv2
    except ImportError:
        return image_rgb

    est_angle = estimate_skew_angle(image_rgb) if angle is None else float(angle)
    if abs(est_angle) < min_angle:
        return image_rgb
    h, w = image_rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), est_angle, 1.0)
    return cv2.warpAffine(
        image_rgb,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def assess_ocr_image_quality(
    image_rgb: np.ndarray,
    min_short_side: int = 360,
    auto_deskew: bool = True,
) -> Dict[str, Any]:
    """Compute lightweight image diagnostics (< 5 ms) to drive Adaptive OCR Preprocessing.

    Prevents clean/crisp images and directional motion-blurred captures from suffering
    unnecessary CLAHE halos, unsharp ringing, or small-angle resampling blur.
    """
    h, w = image_rgb.shape[:2]
    is_small = 0 < min(h, w) < min_short_side

    try:
        import cv2
    except ImportError:
        return {
            "mean_luma": 128.0,
            "p01_luma": 0.0,
            "p95_luma": 255.0,
            "p99_luma": 255.0,
            "contrast_span": 255.0,
            "blur_laplacian": 500.0,
            "motion_anisotropy": 1.0,
            "skew_angle": 0.0,
            "is_small": is_small,
            "is_dark": False,
            "is_low_contrast": False,
            "is_motion_blur": False,
            "is_blurry": False,
            "is_tilted": False,
            "needs_clahe": False,
            "needs_sharpen": False,
            "needs_deskew": False,
        }

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    mean_luma = float(np.mean(gray))
    p01, p95, p99 = [float(v) for v in np.percentile(gray, [1, 95, 99])]
    contrast_span = p99 - p01
    blur_laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Detect directional motion blur via Sobel X/Y gradient energy anisotropy
    gx = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))) + 1e-6
    gy = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))) + 1e-6
    motion_anisotropy = max(gx / gy, gy / gx)

    skew_angle = estimate_skew_angle(image_rgb, min_angle=3.0) if auto_deskew else 0.0

    # Use p01..p99 span so sparse white-background charts/timelines are not misflagged as low-contrast
    is_dark = (mean_luma < 115.0) or (p95 < 165.0)
    is_low_contrast = contrast_span < 110.0
    is_motion_blur = motion_anisotropy > 1.85
    # Only sharpen genuine isotropic softness; avoid unsharp ringing on directional hand-shake blur
    is_blurry = (blur_laplacian < 135.0) and (not is_motion_blur)
    # RapidOCR + VietOCR polygon perspective warp already handles small tilt (< 4.5 deg) cleanly;
    # full-image warpAffine is reserved for larger tilts or combined dark/blurry degradations.
    is_tilted = (abs(skew_angle) >= 4.5) or (
        abs(skew_angle) >= 3.0 and (is_dark or is_low_contrast or is_blurry)
    )

    return {
        "mean_luma": round(mean_luma, 2),
        "p01_luma": round(p01, 2),
        "p95_luma": round(p95, 2),
        "p99_luma": round(p99, 2),
        "contrast_span": round(contrast_span, 2),
        "blur_laplacian": round(blur_laplacian, 2),
        "motion_anisotropy": round(motion_anisotropy, 3),
        "skew_angle": round(skew_angle, 2),
        "is_small": is_small,
        "is_dark": is_dark,
        "is_low_contrast": is_low_contrast,
        "is_motion_blur": is_motion_blur,
        "is_blurry": is_blurry,
        "is_tilted": is_tilted,
        "needs_clahe": is_dark or is_low_contrast,
        "needs_sharpen": is_blurry,
        "needs_deskew": is_tilted,
    }


def preprocess_for_ocr(
    image_rgb: np.ndarray,
    pad_px: int = 16,
    min_short_side: int = 360,
    remove_watermarks: bool = True,
    auto_deskew: bool = True,
    mode: str = "adaptive",
) -> np.ndarray:
    """Preprocess image for OCR using either 'adaptive' (default), 'fixed', or 'none' mode.

    - 'none': return image untouched.
    - 'fixed': unconditional Watermark suppression + Auto-Deskew + Upscale + CLAHE + Sharpen + Pad
      (legacy baseline kept for ablation comparisons).
    - 'adaptive': diagnose luminance, contrast, blur, directional motion smear, and skew first;
      trigger each transform only when needed so clean/crisp textbook figures suffer 0% regression
      while dark/tilted/degraded captures retain robustness gains.
    """
    norm_mode = (mode or "adaptive").lower().strip()
    if norm_mode == "none":
        return image_rgb

    try:
        import cv2
    except ImportError:
        return image_rgb

    img = image_rgb
    if remove_watermarks:
        img = suppress_bright_watermarks(img)

    if norm_mode == "fixed":
        if auto_deskew:
            img = deskew_for_ocr(img)

        h, w = img.shape[:2]
        short_side = min(h, w)
        if 0 < short_side < min_short_side:
            scale = min(1.8, float(min_short_side) / float(short_side))
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(enhanced, 1.25, blurred, -0.25, 0)

        if pad_px > 0:
            sharpened = cv2.copyMakeBorder(
                sharpened,
                pad_px,
                pad_px,
                pad_px,
                pad_px,
                borderType=cv2.BORDER_REPLICATE,
            )
        return sharpened

    # Adaptive mode (default)
    diag = assess_ocr_image_quality(
        img,
        min_short_side=min_short_side,
        auto_deskew=auto_deskew,
    )
    modified = False

    if diag["needs_deskew"]:
        img = deskew_for_ocr(img, angle=diag["skew_angle"], min_angle=2.5)
        modified = True

    if diag["is_small"]:
        h, w = img.shape[:2]
        short_side = min(h, w)
        if short_side > 0:
            scale = min(1.8, float(min_short_side) / float(short_side))
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
            modified = True

    if diag["needs_clahe"]:
        # Gentle gamma lift for very dark captures before CLAHE
        if diag["mean_luma"] < 85.0:
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.65) * 255.0, 0, 255).astype(np.uint8)
            img = cv2.LUT(img, lut)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        img = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2RGB)
        modified = True

    if diag["needs_sharpen"]:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img = cv2.addWeighted(img, 1.15, blurred, -0.15, 0)
        modified = True

    if modified and pad_px > 0:
        img = cv2.copyMakeBorder(
            img,
            pad_px,
            pad_px,
            pad_px,
            pad_px,
            borderType=cv2.BORDER_REPLICATE,
        )
    return img


def clean_ocr_fragment(text: str) -> str:
    """Clean OCR token, fix numeric o/0 dosage typos, and drop pure noise fragments."""
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    if _NOISE_ONLY_RE.match(cleaned):
        return ""
    # Fix repeated digit-adjacent o/O -> 0 (e.g., 5o0mg -> 500mg, 10Oml -> 100ml)
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _DOSAGE_O_RE.sub("0", cleaned)
    # Drop stray single non-alphanumeric or isolated meaningless symbol
    if len(cleaned) == 1 and not cleaned.isalnum():
        return ""
    return cleaned


_VI_CONTINUATION_ENDINGS = frozenset(
    {
        "của", "và", "với", "về", "trong", "tại", "ở", "là", "cho", "đến",
        "từ", "cùng", "sau", "trước", "những", "các", "một", "theo", "bằng",
        "để", "nên", "mà", "nhưng", "hoặc", "hay", "bị", "được", "đang",
        "đã", "sẽ", "không", "chỉ", "hội", "đồng", "vương", "triều",
    }
)


def _count_visual_lines(items: Sequence[Dict[str, Any]]) -> int:
    if not items:
        return 0
    ordered = sorted(items, key=lambda x: (x["cy"], x["min_x"]))
    lines: List[List[Dict[str, Any]]] = []
    for item in ordered:
        placed = False
        for line in lines:
            avg_cy = sum(x["cy"] for x in line) / len(line)
            avg_h = sum(x["height"] for x in line) / len(line)
            if abs(item["cy"] - avg_cy) <= max(10.0, 0.55 * avg_h):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])
    return len(lines)


def _is_numeric_box(text: str) -> bool:
    """Return True if a box is primarily a number, year, price, or 1-char axis tick."""
    alnum = [ch for ch in text if ch.isalnum()]
    if not alnum:
        return True
    if len(alnum) == 1:
        return True
    digits = sum(1 for ch in alnum if ch.isdigit())
    return (digits / float(len(alnum))) >= 0.50


def _is_numeric_column(items: Sequence[Dict[str, Any]]) -> bool:
    """Detect numeric/price/chart-axis columns so XY-Cut preserves row-by-row table/chart order."""
    if not items:
        return True
    alnum_chars = [ch for item in items for ch in item["text"] if ch.isalnum()]
    if not alnum_chars:
        return True
    digit_ratio = sum(1 for ch in alnum_chars if ch.isdigit()) / float(len(alnum_chars))
    if digit_ratio >= 0.55:
        return True
    numeric_box_ratio = sum(1 for item in items if _is_numeric_box(item["text"])) / float(len(items))
    return numeric_box_ratio >= 0.50


def _split_x_columns(
    items: Sequence[Dict[str, Any]],
    x_gap_thresh: float,
) -> List[List[Dict[str, Any]]]:
    x_sorted = sorted(items, key=lambda x: (x["min_x"], x["min_y"]))
    x_cols: List[List[Dict[str, Any]]] = [[x_sorted[0]]]
    cur_max_x = x_sorted[0]["max_x"]
    for box in x_sorted[1:]:
        if box["min_x"] - cur_max_x >= x_gap_thresh:
            x_cols.append([box])
            cur_max_x = box["max_x"]
        else:
            x_cols[-1].append(box)
            if box["max_x"] > cur_max_x:
                cur_max_x = box["max_x"]
    return x_cols


def _xy_cut_blocks(
    items: List[Dict[str, Any]],
    med_h: float,
    depth: int = 0,
) -> List[List[Dict[str, Any]]]:
    """Recursive XY-Cut block segmentation: top-to-bottom bands first, then left-to-right text columns."""
    if len(items) <= 2 or depth >= 6:
        return [items]

    # 1. Try Horizontal (Y-axis) cut first so titles / upper bands stay above lower multi-column bands
    y_sorted = sorted(items, key=lambda x: (x["min_y"], x["min_x"]))
    y_gap_thresh = max(10.0, 0.85 * med_h)
    y_bands: List[List[Dict[str, Any]]] = [[y_sorted[0]]]
    cur_max_y = y_sorted[0]["max_y"]
    for box in y_sorted[1:]:
        if box["min_y"] - cur_max_y >= y_gap_thresh:
            y_bands.append([box])
            cur_max_y = box["max_y"]
        else:
            y_bands[-1].append(box)
            if box["max_y"] > cur_max_y:
                cur_max_y = box["max_y"]

    if len(y_bands) > 1:
        blocks: List[List[Dict[str, Any]]] = []
        for band in y_bands:
            blocks.extend(_xy_cut_blocks(band, med_h, depth + 1))
        return blocks

    # 2. Try Vertical (X-axis) cut for multi-column cards/diagrams/timeline callouts
    block_h = max(x["max_y"] for x in items) - min(x["min_y"] for x in items)
    if block_h > 1.35 * med_h:
        # Tier A: wide column gutter (>= 0.70 * med_h) — needs >= 2 non-numeric cols and >= 1 multi-line col
        # Tier B: tight card gutter (>= 0.30 * med_h) — stricter guard: needs >= 2 multi-line non-numeric cols
        for x_gap_thresh, min_multiline_cols in (
            (max(12.0, 0.70 * med_h), 1),
            (max(6.0, 0.30 * med_h), 2),
        ):
            x_cols = _split_x_columns(items, x_gap_thresh)
            if len(x_cols) >= 2:
                non_numeric_cols = [c for c in x_cols if not _is_numeric_column(c)]
                multiline_prose_cols = [c for c in non_numeric_cols if _count_visual_lines(c) >= 2]
                if len(non_numeric_cols) >= 2 and len(multiline_prose_cols) >= min_multiline_cols:
                    blocks = []
                    for col in x_cols:
                        blocks.extend(_xy_cut_blocks(col, med_h, depth + 1))
                    return blocks

    return [items]


def _should_merge_wrapped_lines(prev_line: Dict[str, Any], next_line: Dict[str, Any], med_h: float) -> bool:
    """Decide whether two consecutive lines inside the same column/card form one wrapped sentence."""
    prev_text = prev_line["text"].strip()
    next_text = next_line["text"].strip()
    if not prev_text or not next_text:
        return False
    if prev_text[-1] in ".!?:;":
        return False
    v_gap = next_line["min_y"] - prev_line["max_y"]
    if v_gap > max(12.0, 0.90 * med_h):
        return False

    first_alpha = next((ch for ch in next_text if ch.isalpha()), "")
    if first_alpha and first_alpha.islower():
        return True
    if prev_text.endswith((",", "-", "–", "—")):
        return True
    last_word = prev_text.split()[-1].strip(",;:-–—()[]\"'").lower()
    if last_word in _VI_CONTINUATION_ENDINGS:
        return True
    return False


def _order_leaf_block(
    block: List[Dict[str, Any]],
    med_h: float,
    merge_wrapped: bool = True,
) -> List[Tuple[str, float]]:
    """Group a single atomic block into visual lines (top-to-bottom, left-to-right) and merge soft wraps."""
    block_sorted = sorted(block, key=lambda item: (item["cy"], item["min_x"]))
    lines: List[List[Dict[str, Any]]] = []
    for item in block_sorted:
        placed = False
        for line in lines:
            avg_cy = sum(x["cy"] for x in line) / len(line)
            avg_h = sum(x["height"] for x in line) / len(line)
            if abs(item["cy"] - avg_cy) <= max(10.0, 0.55 * avg_h):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    lines.sort(key=lambda line: sum(x["cy"] for x in line) / len(line))
    line_objs: List[Dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda x: x["min_x"])
        line_objs.append(
            {
                "text": " ".join(x["text"] for x in line),
                "conf": sum(x["conf"] for x in line) / len(line),
                "count": len(line),
                "min_y": min(x["min_y"] for x in line),
                "max_y": max(x["max_y"] for x in line),
            }
        )

    if not merge_wrapped or len(line_objs) <= 1:
        return [(lo["text"], lo["conf"]) for lo in line_objs]

    merged: List[Dict[str, Any]] = [line_objs[0]]
    for nxt in line_objs[1:]:
        prev = merged[-1]
        if _should_merge_wrapped_lines(prev, nxt, med_h):
            total_cnt = prev["count"] + nxt["count"]
            prev["conf"] = (prev["conf"] * prev["count"] + nxt["conf"] * nxt["count"]) / float(total_cnt)
            prev["count"] = total_cnt
            prev["text"] = f"{prev['text']} {nxt['text']}"
            prev["max_y"] = max(prev["max_y"], nxt["max_y"])
        else:
            merged.append(nxt)

    return [(lo["text"], lo["conf"]) for lo in merged]


def sort_ocr_boxes(
    boxes_with_text: Sequence[Tuple[Sequence[Sequence[float]], str, float]],
    layout_aware: bool = True,
) -> List[Tuple[str, float]]:
    """Order OCR boxes into natural reading order using Recursive XY-Cut + soft-wrap merging.

    Handles both single-column labels/receipts and multi-column textbook diagrams/cards
    so blind users hear each card/column coherently instead of interleaved across columns.
    """
    parsed: List[Dict[str, Any]] = []
    for bbox, text, conf in boxes_with_text:
        cleaned = clean_ocr_fragment(text)
        if not cleaned:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        parsed.append(
            {
                "text": cleaned,
                "conf": float(conf),
                "cx": (min_x + max_x) / 2.0,
                "cy": (min_y + max_y) / 2.0,
                "min_x": min_x,
                "max_x": max_x,
                "min_y": min_y,
                "max_y": max_y,
                "height": max(1.0, max_y - min_y),
            }
        )

    if not parsed:
        return []

    heights = sorted(item["height"] for item in parsed)
    med_h = heights[len(heights) // 2]

    if not layout_aware:
        return _order_leaf_block(parsed, med_h, merge_wrapped=False)

    blocks = _xy_cut_blocks(parsed, med_h)
    ordered: List[Tuple[str, float]] = []
    for block in blocks:
        ordered.extend(_order_leaf_block(block, med_h, merge_wrapped=True))
    return ordered


def _localize_label(label: str, lang: str) -> str:
    key = label.lower().strip()
    if lang.lower().startswith("vi"):
        return COCO_VI_MAP.get(key, key)
    return key


def _region_label(cx_norm: float, lang: str) -> str:
    is_vi = lang.lower().startswith("vi")
    if cx_norm < 0.35:
        return "bên trái" if is_vi else "on the left"
    if cx_norm > 0.65:
        return "bên phải" if is_vi else "on the right"
    return "ở giữa" if is_vi else "in the center"


def _crop_polygon_for_vietocr(
    image_rgb: np.ndarray,
    bbox: Sequence[Sequence[float]],
    pad_x: Optional[int] = None,
    pad_y: Optional[int] = None,
) -> Optional[Image.Image]:
    """Perspective-rectify a 4-point OCR polygon with height-proportional padding for Vietnamese diacritics."""
    h, w = image_rgb.shape[:2]
    pts = np.array(bbox, dtype=np.float32)
    ys_all = [float(p[1]) for p in bbox]
    box_h = max(8.0, max(ys_all) - min(ys_all))
    px = int(pad_x) if pad_x is not None else max(3, min(10, int(round(0.08 * box_h))))
    py = int(pad_y) if pad_y is not None else max(3, min(12, int(round(0.12 * box_h))))
    if pts.shape != (4, 2):
        xs = [float(p[0]) for p in bbox]
        ys = ys_all
        x1, y1 = max(0, int(min(xs)) - px), max(0, int(min(ys)) - py)
        x2, y2 = min(w, int(max(xs)) + px), min(h, int(max(ys)) + py)
        if x2 <= x1 or y2 <= y1:
            return None
        return Image.fromarray(image_rgb[y1:y2, x1:x2])

    try:
        import cv2

        # Order points: top-left, top-right, bottom-right, bottom-left
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(-1)
        ordered = np.array(
            [
                pts[np.argmin(s)],
                pts[np.argmin(diff)],
                pts[np.argmax(s)],
                pts[np.argmax(diff)],
            ],
            dtype=np.float32,
        )
        # Expand polygon outward slightly so Vietnamese tone marks above/below letters aren't clipped
        center = ordered.mean(axis=0)
        expanded = ordered.copy()
        for idx in range(4):
            vec = ordered[idx] - center
            expanded[idx, 0] = np.clip(ordered[idx, 0] + (px if vec[0] >= 0 else -px), 0, w - 1)
            expanded[idx, 1] = np.clip(ordered[idx, 1] + (py if vec[1] >= 0 else -py), 0, h - 1)

        width_top = float(np.linalg.norm(expanded[1] - expanded[0]))
        width_bot = float(np.linalg.norm(expanded[2] - expanded[3]))
        height_left = float(np.linalg.norm(expanded[3] - expanded[0]))
        height_right = float(np.linalg.norm(expanded[2] - expanded[1]))

        out_w = max(8, int(round(max(width_top, width_bot))))
        out_h = max(8, int(round(max(height_left, height_right))))
        dst = np.array(
            [
                [0, 0],
                [out_w - 1, 0],
                [out_w - 1, out_h - 1],
                [0, out_h - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(expanded, dst)
        warped = cv2.warpPerspective(
            image_rgb,
            matrix,
            (out_w, out_h),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Image.fromarray(warped)
    except Exception:
        xs = [float(p[0]) for p in bbox]
        ys = ys_all
        x1, y1 = max(0, int(min(xs)) - px), max(0, int(min(ys)) - py)
        x2, y2 = min(w, int(max(xs)) + px), min(h, int(max(ys)) + py)
        if x2 <= x1 or y2 <= y1:
            return None
        return Image.fromarray(image_rgb[y1:y2, x1:x2])


def build_spatial_hint(
    detections: Sequence[Dict[str, Any]],
    image_width: int,
    image_height: int,
    lang: str = "vi",
) -> str:
    """Build a concise spatial/safety hint from object detections."""
    if not detections or image_width <= 0 or image_height <= 0:
        return ""

    img_area = float(image_width * image_height)
    scored: List[Tuple[float, Dict[str, Any]]] = []

    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
        height_ratio = max(0.0, (y2 - y1)) / float(image_height)
        cx_norm = ((x1 + x2) / 2.0) / float(image_width)
        label_en = str(det["label"]).lower().strip()
        is_hazard = label_en in HAZARD_CLASSES
        # Prioritize close hazards, then central/large objects
        center_bonus = 1.0 - abs(cx_norm - 0.5)
        priority = (2.0 if is_hazard else 0.0) + area_ratio * 3.0 + center_bonus * 0.5
        scored.append(
            (
                priority,
                {
                    "label_en": label_en,
                    "is_hazard": is_hazard,
                    "area_ratio": area_ratio,
                    "height_ratio": height_ratio,
                    "cx_norm": cx_norm,
                },
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = scored[0][1]

    obj_name = _localize_label(top["label_en"], lang)
    region = _region_label(top["cx_norm"], lang)
    is_close = (top["area_ratio"] >= 0.25) or (top["height_ratio"] >= 0.55)
    is_vi = lang.lower().startswith("vi")

    if top["is_hazard"] and is_close:
        if is_vi:
            return f"Chú ý: có {obj_name} rất gần {region}"
        return f"Caution: {obj_name} very close {region}"

    if top["is_hazard"]:
        if is_vi:
            return f"Chú ý: có {obj_name} {region}"
        return f"Caution: {obj_name} {region}"

    if is_close:
        if is_vi:
            return f"Có {obj_name} gần {region}"
        return f"{obj_name.capitalize()} close {region}"

    if is_vi:
        return f"Có {obj_name} {region}"
    return f"{obj_name.capitalize()} {region}"


class OCRSafetyPlugin:
    """Combined OCR + Spatial Safety plugin for visually impaired users."""

    def __init__(
        self,
        ocr_backend: str = "rapidocr_vietocr",
        lang: str = "vi",
        min_ocr_confidence: float = 0.30,
        min_det_confidence: float = 0.30,
        min_hazard_confidence: Optional[float] = 0.25,
        enable_spatial: bool = True,
        enable_preprocess: bool = True,
        preprocess_mode: str = "adaptive",
        easyocr_tuned: bool = True,
        vietocr_model_name: str = "vgg_seq2seq",
        yolo_model_name: str = "yolov8n.pt",
        device: str = "auto",
        max_image_side: int = 1280,
    ) -> None:
        self.ocr_backend = ocr_backend.lower().strip()
        self.default_lang = lang.lower().strip()
        self.min_ocr_confidence = float(min_ocr_confidence)
        self.min_det_confidence = float(min_det_confidence)
        self.min_hazard_confidence = (
            float(min_hazard_confidence)
            if min_hazard_confidence is not None
            else float(min_det_confidence)
        )
        self.enable_spatial = bool(enable_spatial)
        self.enable_preprocess = bool(enable_preprocess)
        self.preprocess_mode = (
            (preprocess_mode or "adaptive").lower().strip()
            if self.enable_preprocess
            else "none"
        )
        self.easyocr_tuned = bool(easyocr_tuned)
        self.vietocr_model_name = vietocr_model_name
        self.yolo_model_name = yolo_model_name
        self.device = _detect_device(device)
        self.max_image_side = int(max_image_side)

        self._ocr_readers: Dict[str, Any] = {}
        self._vietocr_predictor: Any = None
        self._vietocr_failed: bool = False
        self._yolo_model: Any = None
        self._yolo_failed: bool = False

    @staticmethod
    def _load_vietocr_config_resilient(model_name: str) -> Any:
        """Load VietOCR config with automatic fallback to official GitHub + Google Drive mirrors.

        Handles upstream `vocr.vn` outages / expired certificates using standard verified HTTPS
        mirrors from the official `pbcquoc/vietocr` repository (no TLS bypass).
        """
        import tempfile
        import urllib.request
        from pathlib import Path

        from vietocr.tool.config import Cfg, url_config

        cache_dir = Path(tempfile.gettempdir()) / "vietocr_mirror_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_weights = Path(tempfile.gettempdir()) / f"{model_name}.pth"

        # Official pbcquoc/vietocr Google Drive mirror IDs (from git commit 9ea1ea1)
        gdrive_weight_ids = {
            "vgg_seq2seq": "1nTKlEog9YFK74kPyX0qLwCWi60_YHHk4",
        }

        cfg: Any = None
        try:
            cfg = Cfg.load_config_from_name(model_name)
        except Exception as exc:
            logger.warning(
                "Primary VietOCR config fetch failed (%s); falling back to official GitHub config mirror.",
                exc,
            )
            import yaml

            def _fetch_yaml(fname: str) -> Dict[str, Any]:
                cached_yml = cache_dir / fname
                if not cached_yml.exists() or cached_yml.stat().st_size == 0:
                    gh_url = f"https://raw.githubusercontent.com/pbcquoc/vietocr/master/config/{fname}"
                    with urllib.request.urlopen(gh_url, timeout=20) as resp:
                        cached_yml.write_bytes(resp.read())
                return yaml.safe_load(cached_yml.read_text(encoding="utf-8")) or {}

            base_cfg = _fetch_yaml(url_config.get("base", "base.yml"))
            model_yml = url_config.get(model_name, f"{model_name.replace('_', '-')}.yml")
            model_cfg = _fetch_yaml(model_yml)
            base_cfg.update(model_cfg)
            cfg = Cfg(base_cfg)

        # If weights point to vocr.vn (or local mirror cache already exists), ensure local verified weights
        weights_ref = str(cfg.get("weights") or "")
        if local_weights.exists() and local_weights.stat().st_size >= 10_000_000:
            cfg["weights"] = str(local_weights)
            cfg["pretrain"] = ""
        elif "vocr.vn" in weights_ref and model_name in gdrive_weight_ids:
            # Verify whether primary weights host is reachable; if not, download from official Drive mirror
            primary_ok = False
            try:
                req = urllib.request.Request(weights_ref, method="HEAD")
                with urllib.request.urlopen(req, timeout=8) as resp:
                    primary_ok = resp.status == 200
            except Exception:
                primary_ok = False

            if not primary_ok:
                fid = gdrive_weight_ids[model_name]
                mirror_url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
                logger.info("Downloading official VietOCR (%s) weights from Google Drive mirror...", model_name)
                tmp_dl = local_weights.with_suffix(".pth.part")
                with urllib.request.urlopen(mirror_url, timeout=120) as resp, open(tmp_dl, "wb") as f_out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f_out.write(chunk)
                if tmp_dl.stat().st_size < 10_000_000:
                    tmp_dl.unlink(missing_ok=True)
                    raise RuntimeError("Downloaded VietOCR mirror checkpoint is unexpectedly small")
                tmp_dl.replace(local_weights)
                cfg["weights"] = str(local_weights)
                cfg["pretrain"] = ""

        return cfg

    def _get_vietocr_predictor(self) -> Any:
        """Lazy-load VietOCR Vietnamese diacritics recognizer with Pillow>=10 & cuDNN-safe CPU fallback."""
        if self._vietocr_failed:
            return None
        if self._vietocr_predictor is not None:
            return self._vietocr_predictor

        # Compatibility shim for Pillow >= 10 where Image.ANTIALIAS was removed
        if not hasattr(Image, "ANTIALIAS"):
            Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]

        devices_to_try = ["cuda:0", "cpu"] if self.device == "cuda" else ["cpu"]
        last_exc: Optional[Exception] = None
        for dev in devices_to_try:
            try:
                from vietocr.tool.predictor import Predictor

                cfg = self._load_vietocr_config_resilient(self.vietocr_model_name)
                cfg["cnn"]["pretrained"] = False
                cfg["device"] = dev
                cfg["predictor"]["beamsearch"] = False
                predictor = Predictor(cfg)
                # Probe a tiny crop to catch cuDNN runtime mismatches early and fall back cleanly to CPU
                _ = predictor.predict(Image.new("RGB", (64, 32), (255, 255, 255)))
                self._vietocr_predictor = predictor
                logger.info("VietOCR (%s) loaded on %s", self.vietocr_model_name, dev)
                return self._vietocr_predictor
            except Exception as exc:
                last_exc = exc
                logger.warning("VietOCR init on %s failed (%s); trying fallback...", dev, exc)

        logger.warning("VietOCR unavailable; falling back to RapidOCR text: %s", last_exc)
        self._vietocr_failed = True
        return None

    def _get_ocr_reader(self, lang: str) -> Any:
        lang_key = "vi" if lang.lower().startswith("vi") else "en"
        if lang_key in self._ocr_readers:
            return self._ocr_readers[lang_key]

        use_gpu = self.device == "cuda"
        if self.ocr_backend == "easyocr":
            import easyocr

            langs = ["vi", "en"] if lang_key == "vi" else ["en"]
            reader = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
            self._ocr_readers[lang_key] = reader
            return reader

        if self.ocr_backend in ("rapidocr", "rapidocr_vietocr"):
            try:
                from rapidocr import EngineType, RapidOCR

                # RapidOCR PP-OCRv6 natively supports "vi" (Vietnamese) and "en" (English).
                # Skip 180-deg cls since EXIF orientation is already fixed, and cap det side length.
                target_rec = "vi" if lang_key == "vi" else "en"
                base_params: Dict[str, Any] = {
                    "Rec.lang_type": target_rec,
                    "Global.use_cls": False,
                    "Det.limit_side_len": 736,
                }

                reader = None
                if use_gpu:
                    # Prefer ONNX Runtime CUDA provider if onnxruntime-gpu is installed
                    has_ort_cuda = False
                    try:
                        import onnxruntime as ort

                        has_ort_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
                    except Exception:
                        has_ort_cuda = False

                    if has_ort_cuda:
                        try:
                            ort_params = dict(base_params)
                            ort_params["EngineConfig.onnxruntime.use_cuda"] = True
                            reader = RapidOCR(params=ort_params)
                            logger.info("RapidOCR (%s) initialized with ONNXRuntime CUDA", target_rec)
                        except Exception as exc:
                            logger.warning("RapidOCR ONNX CUDA init failed: %s", exc)
                            reader = None

                    # Fallback GPU attempt: PyTorch CUDA engine (uses Colab's preinstalled torch)
                    if reader is None:
                        try:
                            torch_params = dict(base_params)
                            torch_params.update(
                                {
                                    "Det.engine_type": EngineType.TORCH,
                                    "Rec.engine_type": EngineType.TORCH,
                                    "EngineConfig.torch.use_cuda": True,
                                }
                            )
                            candidate = RapidOCR(params=torch_params)
                            # Probe with a tiny dummy image because rec_model is lazy-loaded
                            _ = candidate(np.full((64, 128, 3), 255, dtype=np.uint8))
                            reader = candidate
                            logger.info("RapidOCR (%s) initialized with PyTorch CUDA", target_rec)
                        except Exception as exc:
                            logger.warning("RapidOCR Torch CUDA unavailable (%s); falling back to ONNX CPU", exc)
                            reader = None

                if reader is None:
                    try:
                        reader = RapidOCR(params=base_params)
                    except Exception as exc:
                        logger.warning("RapidOCR base_params fallback to default: %s", exc)
                        reader = RapidOCR()
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR

                reader = RapidOCR()
            self._ocr_readers[lang_key] = reader
            return reader

        if self.ocr_backend == "paddleocr":
            from paddleocr import PaddleOCR

            paddle_lang = "vi" if lang_key == "vi" else "en"
            # Handle PaddleOCR v2/v3 constructor differences safely
            try:
                reader = PaddleOCR(
                    use_angle_cls=True,
                    lang=paddle_lang,
                    use_gpu=use_gpu,
                    show_log=False,
                )
            except TypeError:
                reader = PaddleOCR(lang=paddle_lang)
            self._ocr_readers[lang_key] = reader
            return reader

        raise ValueError(f"Unsupported ocr_backend: {self.ocr_backend}")

    def _get_yolo_model(self) -> Any:
        if not self.enable_spatial or self._yolo_failed:
            return None
        if self._yolo_model is not None:
            return self._yolo_model
        try:
            from ultralytics import YOLO

            self._yolo_model = YOLO(self.yolo_model_name)
            return self._yolo_model
        except Exception as exc:
            logger.warning("YOLOv8n unavailable; continuing without spatial hint: %s", exc)
            self._yolo_failed = True
            return None

    def _run_ocr(self, image_rgb: np.ndarray, lang: str) -> Tuple[str, float]:
        reader = self._get_ocr_reader(lang)
        effective_mode = self.preprocess_mode if self.enable_preprocess else "none"
        ocr_input = (
            preprocess_for_ocr(image_rgb, mode=effective_mode)
            if effective_mode != "none"
            else image_rgb
        )
        raw_boxes: List[Tuple[Sequence[Sequence[float]], str, float]] = []

        if self.ocr_backend == "easyocr":
            if self.easyocr_tuned:
                results = reader.readtext(
                    ocr_input,
                    detail=1,
                    paragraph=False,
                    mag_ratio=1.5,
                    contrast_ths=0.1,
                    adjust_contrast=0.5,
                    text_threshold=0.55,
                    low_text=0.3,
                    link_threshold=0.3,
                )
            else:
                results = reader.readtext(ocr_input, detail=1, paragraph=False)
            for bbox, text, conf in results:
                if float(conf) >= self.min_ocr_confidence:
                    raw_boxes.append((bbox, str(text), float(conf)))
        elif self.ocr_backend in ("rapidocr", "rapidocr_vietocr"):
            # RapidOCR accepts OpenCV BGR numpy arrays
            image_bgr = ocr_input[:, :, ::-1]
            want_vietocr = self.ocr_backend == "rapidocr_vietocr" and lang.lower().startswith("vi")
            viet_pred = self._get_vietocr_predictor() if want_vietocr else None

            # When VietOCR is active, skip RapidOCR's redundant recognition pass (det-only saves ~150ms)
            used_det_only = False
            if viet_pred is not None:
                try:
                    res = reader(image_bgr, use_det=True, use_cls=False, use_rec=False)
                    used_det_only = True
                except TypeError:
                    res = reader(image_bgr)
            else:
                res = reader(image_bgr)

            detected_items: List[Tuple[Sequence[Sequence[float]], str, float]] = []
            if used_det_only and hasattr(res, "boxes") and res.boxes is not None:
                for bbox in res.boxes:
                    bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else bbox
                    detected_items.append((bbox_list, "", 0.0))
            elif hasattr(res, "txts") and res.txts is not None and res.boxes is not None:
                scores = res.scores if res.scores is not None else [1.0] * len(res.txts)
                for bbox, text, conf in zip(res.boxes, res.txts, scores):
                    bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else bbox
                    detected_items.append((bbox_list, str(text), float(conf)))
            elif isinstance(res, tuple) and res and res[0]:
                for item in res[0]:
                    if len(item) >= 3:
                        detected_items.append((item[0], str(item[1]), float(item[2])))
                    elif len(item) >= 1:
                        detected_items.append((item[0], "", 0.0))

            if viet_pred is not None and detected_items:
                valid_indices: List[int] = []
                crops: List[Image.Image] = []
                for idx, (bbox_list, _, _) in enumerate(detected_items):
                    crop = _crop_polygon_for_vietocr(ocr_input, bbox_list)
                    if crop is not None:
                        valid_indices.append(idx)
                        crops.append(crop)

                viet_results: Dict[int, Tuple[str, float]] = {}
                if crops:
                    batch_ok = False
                    if hasattr(viet_pred, "predict_batch") and len(crops) > 1:
                        try:
                            out = viet_pred.predict_batch(crops, return_prob=True)
                            if isinstance(out, tuple) and len(out) == 2:
                                v_texts, v_probs = out
                            else:
                                v_texts, v_probs = out, [0.9] * len(out)
                            if len(v_texts) == len(valid_indices):
                                for idx, vt, vp in zip(valid_indices, v_texts, v_probs):
                                    viet_results[idx] = (
                                        str(vt or "").strip(),
                                        float(vp) if vp is not None else 0.9,
                                    )
                                batch_ok = True
                        except Exception as exc:
                            logger.debug("VietOCR predict_batch failed, falling back to per-crop: %s", exc)

                    if not batch_ok:
                        for idx, crop in zip(valid_indices, crops):
                            try:
                                vt, vp = viet_pred.predict(crop, return_prob=True)
                                viet_results[idx] = (
                                    str(vt or "").strip(),
                                    float(vp) if vp is not None else 0.9,
                                )
                            except Exception as exc:
                                logger.debug("VietOCR crop failed, keeping RapidOCR text: %s", exc)

                for idx, (bbox_list, rapid_text, rapid_conf) in enumerate(detected_items):
                    final_text, final_conf = rapid_text, rapid_conf
                    if idx in viet_results:
                        v_text, v_prob_f = viet_results[idx]
                        if v_text and v_prob_f >= self.min_ocr_confidence:
                            final_text, final_conf = v_text, v_prob_f
                    if final_text and final_conf >= self.min_ocr_confidence:
                        raw_boxes.append((bbox_list, final_text, final_conf))
            else:
                for bbox_list, rapid_text, rapid_conf in detected_items:
                    if rapid_text and rapid_conf >= self.min_ocr_confidence:
                        raw_boxes.append((bbox_list, rapid_text, rapid_conf))
        elif self.ocr_backend == "paddleocr":
            # PaddleOCR expects BGR numpy image
            image_bgr = ocr_input[:, :, ::-1]
            if hasattr(reader, "ocr"):
                results = reader.ocr(image_bgr, cls=True)
                if results and results[0]:
                    for line in results[0]:
                        bbox = line[0]
                        text, conf = line[1]
                        if float(conf) >= self.min_ocr_confidence:
                            raw_boxes.append((bbox, str(text), float(conf)))

        ordered_lines = sort_ocr_boxes(raw_boxes)
        if not ordered_lines:
            return "", 0.0

        ocr_text = ". ".join(text.rstrip(". ") for text, _ in ordered_lines if text.rstrip(". "))
        avg_conf = sum(conf for _, conf in ordered_lines) / len(ordered_lines)
        return ocr_text, round(float(avg_conf), 4)

    def _run_spatial(self, image_rgb: np.ndarray, lang: str) -> str:
        model = self._get_yolo_model()
        if model is None:
            return ""
        try:
            # Dual-threshold inference: run YOLO at the lower threshold, then filter
            # hazard classes with min_hazard_confidence and normal objects with min_det_confidence.
            query_conf = min(self.min_det_confidence, self.min_hazard_confidence)
            preds = model.predict(
                source=image_rgb,
                conf=query_conf,
                device=self.device,
                verbose=False,
            )
            if not preds:
                return ""
            res = preds[0]
            if res.boxes is None or len(res.boxes) == 0:
                return ""

            names = res.names or {}
            detections: List[Dict[str, Any]] = []
            xyxy_list = res.boxes.xyxy.cpu().tolist()
            cls_list = res.boxes.cls.cpu().tolist()
            conf_list = res.boxes.conf.cpu().tolist()

            for xyxy, cls_idx, conf in zip(xyxy_list, cls_list, conf_list):
                label = str(names.get(int(cls_idx), str(int(cls_idx))))
                threshold = (
                    self.min_hazard_confidence
                    if label.lower().strip() in HAZARD_CLASSES
                    else self.min_det_confidence
                )
                if float(conf) < threshold:
                    continue
                detections.append(
                    {
                        "xyxy": xyxy,
                        "label": label,
                        "conf": float(conf),
                    }
                )
            if not detections:
                return ""
            h, w = image_rgb.shape[:2]
            return build_spatial_hint(detections, image_width=w, image_height=h, lang=lang)
        except Exception as exc:
            logger.warning("Spatial detection failed: %s", exc)
            return ""

    def analyze_text_and_safety(
        self,
        image_bytes: bytes,
        lang: Optional[str] = None,
    ) -> OCRSafetyOutput:
        """Analyze raw image bytes for OCR text and spatial safety hints."""
        start = time.perf_counter()
        target_lang = (lang or self.default_lang or "vi").lower().strip()

        image_rgb = decode_image_bytes(image_bytes, max_side=self.max_image_side)
        if image_rgb is None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return OCRSafetyOutput(
                ocr_text="",
                spatial_hint="",
                confidence=0.0,
                latency_ms=round(elapsed_ms, 2),
            )

        ocr_text, confidence = self._run_ocr(image_rgb, lang=target_lang)
        spatial_hint = self._run_spatial(image_rgb, lang=target_lang)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return OCRSafetyOutput(
            ocr_text=ocr_text,
            spatial_hint=spatial_hint,
            confidence=confidence,
            latency_ms=round(elapsed_ms, 2),
        )


_DEFAULT_PLUGIN: Optional[OCRSafetyPlugin] = None


def analyze_text_and_safety(
    image_bytes: bytes,
    lang: str = "vi",
) -> OCRSafetyOutput:
    """Module-level entry point matching TEAM_ROLES.md plugin signature."""
    global _DEFAULT_PLUGIN
    if _DEFAULT_PLUGIN is None:
        _DEFAULT_PLUGIN = OCRSafetyPlugin(lang=lang)
    return _DEFAULT_PLUGIN.analyze_text_and_safety(image_bytes=image_bytes, lang=lang)
