"""Gemini Vision API adapter for Track D Web Demo (Tài).

Allows the local Accessible Web Demo to analyze ANY uploaded image with real
Vietnamese OCR + dense historical description on a CPU laptop (no GPU needed)
when `GEMINI_API_KEY` is provided via environment variable, `.env`, or the Web UI.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps
import requests

from shared.interfaces import CaptionOutput, OCRSafetyOutput

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_MODE_INSTRUCTIONS = {
    "concise": "Ngắn gọn khoảng 25–35 từ (tuyệt đối không quá 38 từ), kết thúc bằng câu hoàn chỉnh trọn ý.",
    "medium": "Độ dài trung bình khoảng 55–85 từ (tuyệt đối không quá 90 từ), nêu tổng quan bố cục rồi đến chi tiết quan trọng, kết thúc bằng câu hoàn chỉnh trọn ý.",
    "detailed": "Mô tả chi tiết khoảng 140–200 từ (tuyệt đối không quá 220 từ), đi từ tổng quan đến từng phần, nhân vật, bối cảnh, mốc thời gian và chữ viết trong hình, kết thúc bằng câu hoàn chỉnh trọn ý.",
}


_RR_LOCK = threading.Lock()
_RR_INDEX = 0


def load_env_gemini_keys() -> List[str]:
    """Read all GEMINI_API_KEY* / GEMINI_API_KEYS from process env and project-root `.env`."""
    if os.getenv("DISABLE_GEMINI_VISION", "").strip().lower() in {"1", "true", "yes"}:
        return []

    raw_pairs: List[Tuple[str, str]] = []
    # 1. Process environment
    for k, v in sorted(os.environ.items()):
        if k == "GEMINI_API_KEYS" or k == "GEMINI_API_KEY" or k.startswith("GEMINI_API_KEY_"):
            raw_pairs.append((k, v))

    # 2. Project-root `.env`
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k == "GEMINI_API_KEYS" or k == "GEMINI_API_KEY" or k.startswith("GEMINI_API_KEY_"):
                raw_pairs.append((k, v))

    keys: List[str] = []
    seen = set()
    for k, v in raw_pairs:
        items = v.split(",") if k == "GEMINI_API_KEYS" else [v]
        for item in items:
            cleaned = item.strip().strip('"').strip("'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def load_env_gemini_key() -> str:
    """Return the first available Gemini API key (or empty string)."""
    keys = load_env_gemini_keys()
    return keys[0] if keys else ""


def _next_round_robin_order(keys: List[str]) -> List[str]:
    """Rotate `keys` using a thread-safe round-robin pointer."""
    global _RR_INDEX
    if len(keys) <= 1:
        return list(keys)
    with _RR_LOCK:
        start = _RR_INDEX % len(keys)
        _RR_INDEX = (start + 1) % len(keys)
    return keys[start:] + keys[:start]


def _prepare_jpeg_base64(image_bytes: bytes, max_side: int = 1280) -> Tuple[str, str]:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL)
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1 and e > s:
        text = text[s : e + 1]
    return json.loads(text)


def describe_with_gemini_vision(
    image_bytes: bytes,
    api_key: str,
    mode: str = "medium",
    page_context: str = "",
    model: Optional[str] = None,
    timeout_s: int = 45,
) -> Tuple[OCRSafetyOutput, CaptionOutput]:
    """Call Gemini Vision API and return `(OCRSafetyOutput, CaptionOutput)`."""
    t0 = time.perf_counter()
    b64_img, mime_type = _prepare_jpeg_base64(image_bytes)
    model_name = (model or DEFAULT_GEMINI_MODEL).strip()
    mode_hint = _MODE_INSTRUCTIONS.get(mode, _MODE_INSTRUCTIONS["medium"])

    ctx_block = (
        f"\nNgữ cảnh trang sách do người dùng cung cấp: {page_context.strip()[:500]}"
        if page_context.strip()
        else ""
    )

    prompt = (
        "Bạn là trợ lý mô tả hình ảnh cho người khiếm thị Việt Nam (chuyên sách tranh, SGK Lịch sử và tài liệu học tập). "
        "Hãy quan sát KỸ bức ảnh được gửi kèm và trả về DUY NHẤT một JSON hợp lệ gồm đúng 5 trường:\n"
        "{\n"
        '  "ocr_text": "Toàn bộ chữ viết, tiêu đề, mốc năm, số liệu đọc được trong hình theo đúng thứ tự đọc tự nhiên (để chuỗi rỗng nếu không có chữ)",\n'
        '  "spatial_hint": "Mô tả rất ngắn (<= 15 từ) về bố cục chính của hình (VD: tranh vẽ nhân vật ở giữa, hoặc bản đồ có chú thích góc dưới phải)",\n'
        '  "caption": "Mô tả trung thực, chính xác nội dung thật của bức ảnh bằng tiếng Việt tự nhiên để đọc thành tiếng. KHÔNG dùng Markdown (**/#/*), KHÔNG lời mở đầu thừa, KHÔNG bịa thông tin không có trong hình.",\n'
        '  "confidence": 0.9,\n'
        '  "is_uncertain": false\n'
        "}\n"
        f"Yêu cầu độ dài cho trường caption: {mode_hint}"
        f"{ctx_block}"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_img}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    # Build round-robin key rotation list (explicit key first if not already in env pool)
    pool = load_env_gemini_keys()
    explicit = (api_key or "").strip()
    if explicit and explicit not in pool:
        pool = [explicit] + pool
    if not pool:
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEY trong .env.")

    ordered_keys = _next_round_robin_order(pool)
    last_err: Optional[Exception] = None
    resp = None

    # Try up to 2 full passes across all keys (instant failover on 429/5xx/403)
    for round_idx in range(2):
        for k_idx, cur_key in enumerate(ordered_keys):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={cur_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=timeout_s)
                if resp.status_code == 200:
                    last_err = None
                    break
                if resp.status_code in {429, 500, 502, 503, 504, 403}:
                    try:
                        msg = resp.json().get("error", {}).get("message", resp.text)
                    except Exception:
                        msg = resp.text
                    last_err = RuntimeError(f"Gemini key #{k_idx + 1} lỗi ({resp.status_code}): {msg}")
                    # Immediately try next key in round-robin pool
                    continue
                if resp.status_code == 400:
                    try:
                        msg = resp.json().get("error", {}).get("message", resp.text)
                    except Exception:
                        msg = resp.text
                    raise RuntimeError(f"Gemini API từ chối yêu cầu (400): {msg}")
                resp.raise_for_status()
            except requests.RequestException as exc:
                last_err = exc
                continue
        if resp is not None and resp.status_code == 200:
            break
        if round_idx == 0:
            time.sleep(1.5)

    if resp is None or resp.status_code != 200:
        raise RuntimeError(f"Tất cả {len(ordered_keys)} Gemini API key đều đang bận/lỗi: {last_err}")

    body = resp.json()
    raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
    parsed = _extract_json(raw_text)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ocr_text = str(parsed.get("ocr_text", "") or "").strip()
    spatial_hint = str(parsed.get("spatial_hint", "") or "").strip()
    caption = str(parsed.get("caption", "") or "").strip()
    conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.88))))
    is_uncertain = bool(parsed.get("is_uncertain", conf < 0.60))

    ocr_out = OCRSafetyOutput(
        ocr_text=ocr_text,
        spatial_hint=spatial_hint,
        confidence=round(conf, 3),
        latency_ms=round(elapsed_ms * 0.25, 2),
    )
    cap_out = CaptionOutput(
        caption=caption,
        confidence=round(conf, 3),
        is_uncertain=is_uncertain,
        latency_ms=round(elapsed_ms * 0.75, 2),
    )
    return ocr_out, cap_out
