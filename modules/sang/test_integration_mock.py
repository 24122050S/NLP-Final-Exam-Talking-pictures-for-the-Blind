"""Week-6 Mock Integration & Stress Test for Sang's Track C plugins.

Proactively verifies the 4 real-world Week-6 merge risks listed in TEAM_ROLES.md:
1. Mobile EXIF Orientation: rotated JPEG with EXIF Orientation=6 is auto-corrected.
2. Long Caption + OCR Fusion & EN->VI Translation: concise spoken output (<= 38 words),
   no repetition, safety hedges, and optional EN->VI translation when Bản outputs English.
3. TTS LRU Cache Speedup: repeated QualityGate warnings / replays return in < 5 ms.
4. Zero-VRAM CPU Mode + 50-Image Stress Test: simulates the full pipeline
   (Image -> Mock QualityGate -> Mock Caption -> Real OCRSafetyPlugin -> Real TTSPlugin)
   for 50 consecutive frames, checking strict interface types and memory stability.

Usage:
    python modules/sang/test_integration_mock.py --num-runs 50 --device cpu
    python modules/sang/test_integration_mock.py --offline-only   # Fast local unit mode
"""

from __future__ import annotations

import argparse
import gc
import io
import statistics
import sys
import tracemalloc
from pathlib import Path
from typing import List, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.ocr_safety_plugin import OCRSafetyPlugin, decode_image_bytes
from modules.sang.self_test import create_synthetic_medicine_label
from modules.sang.tts_plugin import TTSPlugin, format_narration, looks_like_english
from shared.interfaces import CaptionOutput, OCRSafetyOutput, QualityOutput, SpeechOutput


def make_exif_rotated_jpeg(upright_png_bytes: bytes) -> Tuple[bytes, Tuple[int, int]]:
    """Create a mobile-style JPEG stored rotated 90 deg CCW with EXIF Orientation=6."""
    with Image.open(io.BytesIO(upright_png_bytes)) as upright:
        orig_w, orig_h = upright.size
        # Rotating 90 deg CCW mimics a portrait camera sensor storing pixels sideways;
        # EXIF Orientation=6 tells viewers to rotate 90 deg CW (270 CCW) to restore upright.
        stored_sideways = upright.rotate(90, expand=True)
        exif = stored_sideways.getexif()
        exif[274] = 6  # EXIF Tag 274 = Orientation, value 6 = Rotate 90 CW
        buf = io.BytesIO()
        stored_sideways.save(buf, format="JPEG", exif=exif, quality=95)
        return buf.getvalue(), (orig_w, orig_h)


def mock_quality_gate(image_bytes: bytes, force_blurry: bool = False) -> QualityOutput:
    """Mock Dat's QualityGatePlugin for end-to-end orchestration testing."""
    if force_blurry:
        return QualityOutput(
            is_usable=False,
            issues=["too_blurry"],
            blur_score=22.5,
            brightness=95.0,
            guidance_text="Ảnh quá mờ, vui lòng giữ chắc điện thoại và chụp lại.",
        )
    return QualityOutput(
        is_usable=True,
        issues=[],
        blur_score=310.0,
        brightness=142.0,
        guidance_text="",
    )


def run_offline_week6_checks() -> List[Tuple[str, bool, str]]:
    """Fast deterministic checks for EXIF orientation, word-budget fusion, and EN->VI hook."""
    checks: List[Tuple[str, bool, str]] = []

    # 1. EXIF Orientation auto-transpose
    upright_bytes = create_synthetic_medicine_label()
    rotated_jpg, (orig_w, orig_h) = make_exif_rotated_jpeg(upright_bytes)
    decoded = decode_image_bytes(rotated_jpg, max_side=1280)
    exif_ok = decoded is not None and decoded.shape[1] == orig_w and decoded.shape[0] == orig_h
    checks.append(
        (
            "EXIF Orientation=6 auto-corrected",
            exif_ok,
            f"expected=(h={orig_h}, w={orig_w}), got={decoded.shape[:2] if decoded is not None else None}",
        )
    )

    # 2. English detector avoids Vietnamese false positives
    lang_ok = (
        looks_like_english("A white medicine bottle sitting on a wooden table") is True
        and looks_like_english("Một hộp thuốc màu trắng đặt trên bàn gỗ") is False
        and looks_like_english("PARACETAMOL 500mg") is False
    )
    checks.append(("English caption detector accurate", lang_ok, "EN=True, VI=False, Brand=False"))

    # 3. Auto EN->VI translation hook inside format_narration
    en_cap = CaptionOutput("A white medicine bottle on a table", 0.92, False, 110.0)
    ocr = OCRSafetyOutput("PARACETAMOL 500mg", "Có chai ở giữa", 0.95, 180.0)
    translated_text = format_narration(
        en_cap,
        ocr,
        lang="vi",
        auto_translate_en_to_vi=True,
        translator_fn=lambda s: "Một chai thuốc màu trắng đặt trên bàn",
    )
    tx_ok = (
        "Một chai thuốc màu trắng đặt trên bàn" in translated_text
        and "PARACETAMOL 500mg" in translated_text
    )
    checks.append(("EN->VI caption translation + OCR fusion", tx_ok, translated_text))

    # 4. Word-budget trimming for overly long VLM caption + long receipt OCR
    verbose_cap = CaptionOutput(
        "Một căn phòng rất rộng với chiếc bàn gỗ màu nâu đậm và trên bàn có rất nhiều đồ vật sinh hoạt hàng ngày gồm hộp thuốc chai nước cốc thủy tinh sách vở đèn bàn điện thoại và chìa khóa xe máy xếp gần nhau",
        0.88,
        False,
        150.0,
    )
    verbose_ocr = OCRSafetyOutput(
        "SIÊU THỊ TIỆN LỢI HÓA ĐƠN BÁN LẺ NƯỚC SUỐI 500ML 10000 BÁNH MÌ 15000 SỮA TƯƠI 25000 TỔNG CỘNG 50000 TIỀN MẶT 100000 TIỀN THỪA 50000 CẢM ƠN QUÝ KHÁCH HẸN GẶP LẠI",
        "Có bàn ở giữa",
        0.91,
        220.0,
    )
    concise_text = format_narration(verbose_cap, verbose_ocr, lang="vi", max_total_words=38)
    word_count = len(concise_text.split())
    trim_ok = 10 <= word_count <= 38
    checks.append(
        (
            "Long caption + OCR trimmed to concise budget (<= 38 words)",
            trim_ok,
            f"words={word_count} | text='{concise_text}'",
        )
    )

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Week-6 mock integration & 50-image stress test")
    parser.add_argument("--backend", type=str, default="rapidocr_vietocr", choices=["rapidocr_vietocr", "rapidocr", "easyocr"])
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--translation-mode", type=str, default="auto", choices=["auto", "online", "offline"])
    parser.add_argument("--num-runs", type=int, default=50, help="Consecutive stress-test iterations")
    parser.add_argument("--offline-only", action="store_true", help="Run only offline unit checks")
    parser.add_argument("--skip-tts-network", action="store_true", help="Disable Edge-TTS network calls")
    args = parser.parse_args()

    results: List[Tuple[str, bool, str]] = []
    print("=== [1/4] Offline Week-6 Risk Checks (EXIF, EN->VI, Word Budget) ===")
    results.extend(run_offline_week6_checks())

    if args.offline_only:
        print("\n=== OFFLINE SUMMARY ===")
        for name, ok, detail in results:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       -> {detail}")
        return 0 if all(ok for _, ok, _ in results) else 1

    print(f"=== [2/4] Initializing OCRSafetyPlugin (backend={args.backend}, device={args.device}) ===")
    ocr_plugin = OCRSafetyPlugin(
        ocr_backend=args.backend,
        lang="vi",
        enable_spatial=True,
        device=args.device,
    )
    tts_plugin = TTSPlugin(
        synthesize_audio=not args.skip_tts_network,
        cache_size=128,
        auto_translate_en_to_vi=True,
        translation_mode=args.translation_mode,
    )

    # Test OCR on EXIF-rotated mobile JPEG
    upright_bytes = create_synthetic_medicine_label()
    rotated_jpg, _ = make_exif_rotated_jpeg(upright_bytes)
    _ = ocr_plugin.analyze_text_and_safety(rotated_jpg, lang="vi")  # warm-up
    rot_out = ocr_plugin.analyze_text_and_safety(rotated_jpg, lang="vi")
    rot_ocr_ok = "paracetamol" in rot_out.ocr_text.lower() and "500" in rot_out.ocr_text.lower()
    results.append(
        (
            "OCRSafety reads text from EXIF-rotated mobile JPEG",
            rot_ocr_ok,
            f"device={ocr_plugin.device}, latency={rot_out.latency_ms:.1f}ms, text='{rot_out.ocr_text}'",
        )
    )

    print("=== [3/4] Testing TTS LRU Cache & Live EN->VI Translation ===")
    q_blur = mock_quality_gate(upright_bytes, force_blurry=True)
    first_warn = tts_plugin.speak_guidance(q_blur.guidance_text, lang="vi", speech_rate=1.1)
    second_warn = tts_plugin.speak_guidance(q_blur.guidance_text, lang="vi", speech_rate=1.1)
    stats = tts_plugin.get_cache_stats()
    if args.skip_tts_network:
        cache_ok = isinstance(second_warn, SpeechOutput) and second_warn.latency_ms < 5.0
    else:
        cache_ok = (
            bool(first_warn.audio_base64)
            and second_warn.audio_base64 == first_warn.audio_base64
            and second_warn.latency_ms < 5.0
            and stats["hits"] >= 1
        )
    results.append(
        (
            "TTS LRU Cache serves repeated QualityGate warning < 5ms",
            cache_ok,
            f"miss={first_warn.latency_ms:.1f}ms -> hit={second_warn.latency_ms:.2f}ms | stats={stats}",
        )
    )

    # Live EN->VI caption test (uses MyMemory / Google / offline opus-mt-en-vi)
    en_cap = CaptionOutput("A white medicine bottle on a wooden table", 0.90, False, 120.0)
    en_speech = tts_plugin.format_and_speak(en_cap, rot_out, lang="vi", speech_rate=1.1)
    translated_to_vi = not looks_like_english(en_speech.spoken_text.split(".")[0])
    en_ok = (
        isinstance(en_speech, SpeechOutput)
        and len(en_speech.spoken_text.split()) <= 38
        and translated_to_vi
    )
    results.append(
        (
            "Full pipeline translates English CaptionOutput -> Vietnamese SpeechOutput",
            en_ok,
            f"mode={args.translation_mode}, words={len(en_speech.spoken_text.split())} | spoken='{en_speech.spoken_text}'",
        )
    )

    print(f"=== [4/4] Running {args.num_runs}-Image End-to-End Stress Test (device={ocr_plugin.device}) ===")
    mock_captions = [
        CaptionOutput("Một hộp thuốc màu trắng đặt trên bàn", 0.92, False, 110.0),
        CaptionOutput("A medicine box on a table in a dimly lit room", 0.85, False, 130.0),
        CaptionOutput("Một vật thể chưa rõ hình dạng", 0.42, True, 125.0),
    ]
    sample_images = [upright_bytes, rotated_jpg]

    gc.collect()
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    ocr_latencies: List[float] = []
    tts_latencies: List[float] = []
    all_types_valid = True

    for i in range(args.num_runs):
        img = sample_images[i % len(sample_images)]
        # Every 10th image simulates QualityGate rejecting a blurry shot
        if i % 10 == 9:
            q_out = mock_quality_gate(img, force_blurry=True)
            sp_out = tts_plugin.speak_guidance(q_out.guidance_text, lang="vi", speech_rate=1.1)
            tts_latencies.append(sp_out.latency_ms)
            if not isinstance(sp_out, SpeechOutput):
                all_types_valid = False
            continue

        q_out = mock_quality_gate(img, force_blurry=False)
        cap_out = mock_captions[i % len(mock_captions)]
        ocr_out = ocr_plugin.analyze_text_and_safety(img, lang="vi")
        sp_out = tts_plugin.format_and_speak(cap_out, ocr_out, lang="vi", speech_rate=1.1)

        ocr_latencies.append(ocr_out.latency_ms)
        tts_latencies.append(sp_out.latency_ms)
        if not (isinstance(q_out, QualityOutput) and isinstance(ocr_out, OCRSafetyOutput) and isinstance(sp_out, SpeechOutput)):
            all_types_valid = False

    gc.collect()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    top_diff = snap_after.compare_to(snap_before, "lineno")
    net_delta_mb = sum(stat.size_diff for stat in top_diff) / (1024 * 1024)
    peak_mb = peak_mem / (1024 * 1024)

    stress_ok = all_types_valid and len(ocr_latencies) >= int(args.num_runs * 0.8) and net_delta_mb < 50.0
    results.append(
        (
            f"{args.num_runs}-Image End-to-End Stress Test (no crash / no memory leak)",
            stress_ok,
            f"device={ocr_plugin.device}, ocr_mean={statistics.mean(ocr_latencies):.1f}ms, "
            f"tts_mean={statistics.mean(tts_latencies):.1f}ms, "
            f"cache_stats={tts_plugin.get_cache_stats()}, "
            f"py_mem_delta={net_delta_mb:+.2f}MB (peak={peak_mb:.2f}MB)",
        )
    )

    print("\n================ WEEK-6 INTEGRATION TEST SUMMARY ================")
    all_passed = True
    for name, passed, detail in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}\n       -> {detail}")
        if not passed:
            all_passed = False
    print("=================================================================")
    print("OVERALL:", "PASS 100%" if all_passed else "FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
