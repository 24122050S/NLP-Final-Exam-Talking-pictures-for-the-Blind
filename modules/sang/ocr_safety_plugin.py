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


def preprocess_for_ocr(
    image_rgb: np.ndarray,
    pad_px: int = 16,
    min_short_side: int = 360,
) -> np.ndarray:
    """Enhance contrast (CLAHE on LAB L-channel), gently sharpen, upscale small text, and pad."""
    try:
        import cv2
    except ImportError:
        return image_rgb

    img = image_rgb
    h, w = img.shape[:2]
    short_side = min(h, w)
    if 0 < short_side < min_short_side:
        scale = min(1.8, float(min_short_side) / float(short_side))
        img = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

    # Local contrast enhancement on lightness channel (helps low-light & white-on-dark labels)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

    # Gentle unsharp mask to crisp up slightly blurred mobile photos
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


def sort_ocr_boxes(
    boxes_with_text: Sequence[Tuple[Sequence[Sequence[float]], str, float]],
) -> List[Tuple[str, float]]:
    """Group OCR boxes into visual lines (top-to-bottom) and sort left-to-right."""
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
                "height": max(1.0, max_y - min_y),
            }
        )

    if not parsed:
        return []

    parsed.sort(key=lambda item: (item["cy"], item["min_x"]))

    lines: List[List[Dict[str, Any]]] = []
    for item in parsed:
        placed = False
        for line in lines:
            avg_cy = sum(x["cy"] for x in line) / len(line)
            avg_h = sum(x["height"] for x in line) / len(line)
            if abs(item["cy"] - avg_cy) <= max(12.0, 0.6 * avg_h):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    # Sort each line left-to-right and lines top-to-bottom
    lines.sort(key=lambda line: sum(x["cy"] for x in line) / len(line))
    ordered: List[Tuple[str, float]] = []
    for line in lines:
        line.sort(key=lambda x: x["min_x"])
        line_text = " ".join(x["text"] for x in line)
        line_conf = sum(x["conf"] for x in line) / len(line)
        ordered.append((line_text, line_conf))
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
                from vietocr.tool.config import Cfg
                from vietocr.tool.predictor import Predictor

                cfg = Cfg.load_config_from_name(self.vietocr_model_name)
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
        ocr_input = preprocess_for_ocr(image_rgb) if self.enable_preprocess else image_rgb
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

        ocr_text = ". ".join(text for text, _ in ordered_lines)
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
