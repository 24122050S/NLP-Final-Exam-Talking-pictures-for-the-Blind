"""Self-test script for Sang's Track C plugins (required before Week 6 Merge).

Verifies TEAM_ROLES.md DoD checklist:
1. OCRSafetyPlugin returns valid OCRSafetyOutput, reads a sample medicine label
   accurately, handles invalid image bytes safely, and measures latency (< 500ms goal).
2. TTSPlugin formats narration cleanly without repeating OCR/caption content,
   inserts safety hedge when is_uncertain=True, prioritizes urgent hazards, and
   synthesizes valid MP3 audio encoded as base64 via Edge-TTS.

Usage:
    python modules/sang/self_test.py
    python modules/sang/self_test.py --save-audio /content/test_tts.mp3
    python modules/sang/self_test.py --image path/to/medicine_label.jpg
    python modules/sang/self_test.py --skip-tts-network   # Offline unit check
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.ocr_safety_plugin import (
    OCRSafetyPlugin,
    assess_ocr_image_quality,
    estimate_skew_angle,
    preprocess_for_ocr,
    sort_ocr_boxes,
    suppress_bright_watermarks,
)
from modules.sang.tts_plugin import TTSPlugin, format_narration, normalize_text_for_speech
from shared.interfaces import CaptionOutput, OCRSafetyOutput, SpeechOutput


def _load_font(size: int) -> ImageFont.ImageFont:
    candidate_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidate_paths:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def create_synthetic_medicine_label() -> bytes:
    """Generate a clear synthetic medicine label image in RAM for repeatable self-tests."""
    img = Image.new("RGB", (800, 420), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)

    # Outer label border
    draw.rectangle([(24, 24), (776, 396)], outline=(30, 80, 160), width=6)
    draw.rectangle([(24, 24), (776, 115)], fill=(30, 80, 160))

    title_font = _load_font(48)
    body_font = _load_font(36)

    draw.text((55, 42), "PARACETAMOL 500mg", fill=(255, 255, 255), font=title_font)
    draw.text((55, 160), "Giam dau ha sot", fill=(20, 20, 20), font=body_font)
    draw.text((55, 240), "Uong 1 vien sau an", fill=(20, 20, 20), font=body_font)
    draw.text((55, 315), "HSD: 12/2028", fill=(180, 30, 30), font=body_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_formatter_unit_tests() -> List[Tuple[str, bool, str]]:
    """Verify Assistive Narration Formatter rules without external network/GPU."""
    checks: List[Tuple[str, bool, str]] = []

    # 1. Merge distinct caption + OCR + spatial hint
    cap = CaptionOutput("Một hộp thuốc màu trắng trên bàn", 0.92, False, 110.0)
    ocr = OCRSafetyOutput("PARACETAMOL 500mg", "Có chai ở bên phải", 0.91, 150.0)
    text_1 = format_narration(cap, ocr, lang="vi")
    ok_1 = ("PARACETAMOL 500mg" in text_1) and ("Trên đó có chữ:" in text_1)
    checks.append(("Formatter merges caption + OCR", ok_1, text_1))

    # 2. Avoid repetition when OCR text is already inside caption
    cap_dup = CaptionOutput("Biển báo có chữ PARACETAMOL 500mg", 0.95, False, 100.0)
    ocr_dup = OCRSafetyOutput("PARACETAMOL 500mg", "", 0.9, 100.0)
    text_2 = format_narration(cap_dup, ocr_dup, lang="vi")
    ok_2 = "Trên đó có chữ:" not in text_2
    checks.append(("Formatter removes duplicate OCR", ok_2, text_2))

    # 3. Safety hedge when is_uncertain=True
    cap_unc = CaptionOutput("Một chai nước màu xanh", 0.41, True, 120.0)
    text_3 = format_narration(cap_unc, None, lang="vi")
    ok_3 = text_3.startswith("Ảnh chưa đủ rõ để chắc chắn")
    checks.append(("Formatter adds uncertainty hedge", ok_3, text_3))

    # 4. Urgent hazard placed first
    cap_road = CaptionOutput("Một con đường vào buổi tối", 0.85, False, 130.0)
    ocr_haz = OCRSafetyOutput("", "Chú ý: có ô tô rất gần ở giữa", 0.0, 80.0)
    text_4 = format_narration(cap_road, ocr_haz, lang="vi")
    ok_4 = text_4.startswith("Chú ý: có ô tô rất gần ở giữa")
    checks.append(("Formatter prioritizes urgent hazard", ok_4, text_4))

    # 5. Medical label text normalization for Vietnamese TTS
    raw_label = "Paracetamol 500mg, uống 1v/lần, HSD: 12/2028"
    norm_label = normalize_text_for_speech(raw_label, lang="vi")
    ok_5 = (
        "500 mi-li-gam" in norm_label
        and "1 viên một lần" in norm_label
        and "hạn sử dụng tháng 12 năm 2028" in norm_label
    )
    checks.append(("TTS normalizes units and expiry dates", ok_5, norm_label))

    # 6. Vietnamese History Markdown caption cleanup & Roman numeral / TCN normalization
    raw_hist = (
        "Dưới đây là mô tả chi tiết hình ảnh:\n\n**1. Tổng quan:**\n"
        "* Lược đồ nước Đại Việt thế kỉ XI - XIII (1009 - 1225), mốc 7 – 1776 và giữa TK XIX theo SGK."
    )
    cap_hist = CaptionOutput(raw_hist, 0.93, False, 110.0)
    spoken_hist = format_narration(cap_hist, lang="vi", detail_mode="medium")
    norm_hist = normalize_text_for_speech(spoken_hist, lang="vi")
    ok_6 = (
        "**" not in spoken_hist
        and "Dưới đây là" not in spoken_hist
        and "thế kỉ 11 đến 13" in norm_hist
        and "1009 đến 1225" in norm_hist
        and "tháng 7 năm 1776" in norm_hist
        and "thế kỉ 19" in norm_hist
        and "sách giáo khoa" in norm_hist
    )
    checks.append(("TTS cleans History Markdown & normalizes eras/Roman numerals", ok_6, norm_hist))

    # 7. Layout-aware Recursive XY-Cut reading order (multi-column cards vs receipt prices)
    def _box(x1: float, y1: float, x2: float, y2: float) -> list:
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    diagram_boxes = [
        (_box(150, 10, 450, 40), "NỘI DUNG CẢI CÁCH", 0.95),
        # Left card (x: 10..190)
        (_box(10, 90, 190, 115), "Phê phán những", 0.94),
        (_box(10, 122, 190, 147), "hành vi sai của", 0.93),
        (_box(10, 154, 190, 179), "Giáo hoàng.", 0.95),
        # Right card (x: 260..460)
        (_box(260, 90, 460, 115), "Đòi bãi bỏ những", 0.92),
        (_box(260, 122, 460, 147), "hủ tục phiền toái.", 0.94),
    ]
    ordered_diagram = [t for t, _ in sort_ocr_boxes(diagram_boxes, layout_aware=True)]
    receipt_boxes = [
        (_box(10, 20, 140, 44), "ICED COFFEE", 0.95),
        (_box(300, 20, 390, 44), "25,000", 0.95),
        (_box(10, 56, 140, 80), "GREEN TEA", 0.95),
        (_box(300, 56, 390, 80), "15,000", 0.95),
    ]
    ordered_receipt = [t for t, _ in sort_ocr_boxes(receipt_boxes, layout_aware=True)]
    ok_7 = (
        ordered_diagram == [
            "NỘI DUNG CẢI CÁCH",
            "Phê phán những hành vi sai của Giáo hoàng.",
            "Đòi bãi bỏ những hủ tục phiền toái.",
        ]
        and ordered_receipt == ["ICED COFFEE 25,000", "GREEN TEA 15,000"]
    )
    checks.append(
        (
            "OCR XY-Cut separates multi-column cards & preserves receipts",
            ok_7,
            f"diagram={ordered_diagram} | receipt={ordered_receipt}",
        )
    )

    # 8. Watermark suppression + FastAPI mode aliases (fast / ocr / detail)
    import numpy as np

    wm_canvas = np.full((120, 240, 3), 255, dtype=np.uint8)
    wm_canvas[20:50, 20:100] = 232  # faint gray watermark on white
    wm_canvas[70:100, 20:100] = 40  # real dark text
    cleaned_wm = suppress_bright_watermarks(wm_canvas)
    wm_cleared = int(cleaned_wm[35, 60, 0]) == 255 and int(cleaned_wm[85, 60, 0]) == 40

    long_cap = CaptionOutput(" ".join(["Một bức ảnh mô tả khung cảnh rất chi tiết với nhiều vật thể"] * 12), 0.9, False, 100.0)
    fast_txt = format_narration(long_cap, lang="vi", detail_mode="fast")
    detail_txt = format_narration(long_cap, lang="vi", detail_mode="detail")
    ok_8 = wm_cleared and (len(fast_txt.split()) <= 38) and (len(detail_txt.split()) > len(fast_txt.split()))
    checks.append(
        (
            "Watermark filter & FastAPI mode aliases (fast/ocr/detail)",
            ok_8,
            f"wm_cleared={wm_cleared}, fast_words={len(fast_txt.split())}, detail_words={len(detail_txt.split())}",
        )
    )

    # 9. Adaptive Preprocessing avoids clean-image distortion while fixing dark/tilted captures
    clean_rgb = np.asarray(Image.open(io.BytesIO(create_synthetic_medicine_label())).convert("RGB"))
    clean_diag = assess_ocr_image_quality(clean_rgb)
    clean_out = preprocess_for_ocr(clean_rgb, mode="adaptive")
    clean_untouched = (
        not clean_diag["needs_clahe"]
        and not clean_diag["needs_deskew"]
        and not clean_diag["needs_sharpen"]
        and clean_out.shape == clean_rgb.shape
        and np.array_equal(clean_out, suppress_bright_watermarks(clean_rgb))
    )
    dark_rgb = np.clip(clean_rgb.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    dark_diag = assess_ocr_image_quality(dark_rgb)
    dark_out = preprocess_for_ocr(dark_rgb, mode="adaptive")
    dark_lifted = dark_diag["needs_clahe"] and (float(dark_out.mean()) > float(dark_rgb.mean()) + 20.0)

    import cv2

    h_c, w_c = clean_rgb.shape[:2]
    tilt_mat = cv2.getRotationMatrix2D((w_c / 2.0, h_c / 2.0), 8.0, 1.0)
    tilted_rgb = cv2.warpAffine(clean_rgb, tilt_mat, (w_c, h_c), borderMode=cv2.BORDER_REPLICATE)
    tilt_diag = assess_ocr_image_quality(tilted_rgb)

    mb_kernel = np.zeros((7, 7), dtype=np.float32)
    mb_kernel[3, :] = 1.0 / 7.0
    motion_rgb = cv2.filter2D(clean_rgb, -1, mb_kernel)
    motion_diag = assess_ocr_image_quality(motion_rgb)
    motion_safe = not motion_diag["needs_sharpen"]

    ok_9 = clean_untouched and dark_lifted and bool(tilt_diag["needs_deskew"]) and motion_safe
    checks.append(
        (
            "Adaptive Preprocessing keeps clean untouched & fixes dark/tilted",
            ok_9,
            f"clean_untouched={clean_untouched}, dark_lifted={dark_lifted}, "
            f"tilt_deg={tilt_diag['skew_angle']}, motion_safe={motion_safe}",
        )
    )

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-test for Sang's OCR + TTS plugins")
    parser.add_argument("--image", type=Path, default=None, help="Optional real test image")
    parser.add_argument("--lang", type=str, default="vi", help="Language: vi or en")
    parser.add_argument(
        "--backend",
        type=str,
        default="rapidocr_vietocr",
        choices=["rapidocr_vietocr", "rapidocr", "easyocr", "paddleocr"],
    )
    parser.add_argument("--no-spatial", action="store_true", help="Skip YOLOv8n spatial check")
    parser.add_argument("--skip-tts-network", action="store_true", help="Skip Edge-TTS network call")
    parser.add_argument("--save-audio", type=Path, default=None, help="Save MP3 sample to path")
    args = parser.parse_args()

    results: List[Tuple[str, bool, str]] = []

    print("=== [1/3] Testing Narration Formatter (offline rules) ===")
    results.extend(run_formatter_unit_tests())

    print("=== [2/3] Testing OCRSafetyPlugin ===")
    ocr_plugin = OCRSafetyPlugin(
        ocr_backend=args.backend,
        lang=args.lang,
        enable_spatial=not args.no_spatial,
    )

    # Check invalid bytes safety
    bad_out = ocr_plugin.analyze_text_and_safety(b"not-a-valid-image", lang=args.lang)
    results.append(
        (
            "OCRSafety handles corrupt bytes safely",
            isinstance(bad_out, OCRSafetyOutput) and bad_out.ocr_text == "",
            f"output={bad_out}",
        )
    )

    # Prepare sample label image
    using_synthetic = args.image is None
    if args.image is not None:
        image_bytes = args.image.read_bytes()
    else:
        image_bytes = create_synthetic_medicine_label()

    # Warm-up pass (loads EasyOCR + YOLOv8n weights once)
    _ = ocr_plugin.analyze_text_and_safety(image_bytes, lang=args.lang)

    # Measured pass
    ocr_out = ocr_plugin.analyze_text_and_safety(image_bytes, lang=args.lang)
    is_valid_type = isinstance(ocr_out, OCRSafetyOutput)
    if using_synthetic:
        read_ok = "paracetamol" in ocr_out.ocr_text.lower() and "500" in ocr_out.ocr_text.lower()
    else:
        read_ok = len(ocr_out.ocr_text.strip()) > 0

    results.append(
        (
            "OCRSafety reads medicine label text",
            is_valid_type and read_ok,
            f"device={ocr_plugin.device}, latency={ocr_out.latency_ms:.1f}ms, "
            f"conf={ocr_out.confidence:.2f}, text='{ocr_out.ocr_text}', "
            f"spatial='{ocr_out.spatial_hint}'",
        )
    )

    latency_note = f"{ocr_out.latency_ms:.1f}ms (target < 500ms on GPU)"
    if ocr_plugin.device == "cuda":
        results.append(("OCRSafety GPU latency < 500ms", ocr_out.latency_ms < 500.0, latency_note))
    else:
        print(f"[NOTE] Running on CPU; measured OCRSafety latency: {latency_note}")

    print("=== [3/3] Testing TTSPlugin (Edge-TTS) ===")
    tts_plugin = TTSPlugin(synthesize_audio=not args.skip_tts_network)
    sample_caption = CaptionOutput(
        caption="Một hộp thuốc đặt trên bàn",
        confidence=0.91,
        is_uncertain=False,
        latency_ms=115.0,
    )
    speech_out = tts_plugin.format_and_speak(
        caption_out=sample_caption,
        ocr_out=ocr_out,
        lang=args.lang,
        speech_rate=1.1,
    )

    tts_type_ok = isinstance(speech_out, SpeechOutput) and len(speech_out.spoken_text) > 0
    audio_ok = True
    decoded_len = 0
    if not args.skip_tts_network:
        audio_ok = bool(speech_out.audio_base64)
        if speech_out.audio_base64:
            raw_mp3 = base64.b64decode(speech_out.audio_base64)
            decoded_len = len(raw_mp3)
            audio_ok = decoded_len > 1000
            if args.save_audio is not None:
                args.save_audio.parent.mkdir(parents=True, exist_ok=True)
                args.save_audio.write_bytes(raw_mp3)
                print(f"[SAVED] Sample audio -> {args.save_audio} ({decoded_len} bytes)")

    results.append(
        (
            "TTSPlugin returns SpeechOutput + audio",
            tts_type_ok and audio_ok,
            f"latency={speech_out.latency_ms:.1f}ms, audio_bytes={decoded_len}, "
            f"spoken='{speech_out.spoken_text}'",
        )
    )

    print("\n================ SELF-TEST SUMMARY ================")
    all_passed = True
    for name, passed, detail in results:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}\n       -> {detail}")
        if not passed:
            all_passed = False

    print("===================================================")
    print("OVERALL:", "PASS 100%" if all_passed else "FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
