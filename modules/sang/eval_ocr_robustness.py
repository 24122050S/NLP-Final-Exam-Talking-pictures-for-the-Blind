"""Blind-Photography OCR Robustness Benchmark for Sang (Track C).

Simulates realistic camera degradations encountered by blind users (ROADMAP.md Section 2.4):
1. clean         : Unmodified Vietnamese label images
2. low_light     : Dim/dark room capture (gamma=2.6, low luminance)
3. motion_blur   : Hand-shake motion blur (horizontal 7px kernel)
4. tilted_8deg   : Slanted phone angle (+8 deg camera tilt)
5. hard_combined : Combined dark (gamma=2.0) + blur (5px) + tilt (-7 deg)

Compares RapidOCR + VietOCR Hybrid across 3 preprocessing strategies:
- Raw input (`preprocess_mode="none"`)
- Fixed preprocessing (`preprocess_mode="fixed"`: unconditional Watermark + Deskew + CLAHE + Sharpen)
- Adaptive preprocessing (`preprocess_mode="adaptive"`: quality-gated Watermark + Deskew + CLAHE + Sharpen)

Usage (on Google Colab T4 GPU):
    python3 modules/sang/eval_ocr_robustness.py --device cuda
    python3 modules/sang/eval_ocr_robustness.py --dataset history --device cuda
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.eval_ocr_tts import compute_cer, compute_word_accuracy
from modules.sang.ocr_safety_plugin import OCRSafetyPlugin


def _to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _apply_gamma(img_rgb: np.ndarray, gamma: float) -> np.ndarray:
    inv = np.clip((img_rgb.astype(np.float32) / 255.0) ** gamma * 255.0, 0, 255)
    return inv.astype(np.uint8)


def _apply_motion_blur(img_rgb: np.ndarray, ksize: int = 7) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / float(ksize)
    return cv2.filter2D(img_rgb, -1, kernel)


def _apply_tilt(img_rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        img_rgb,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _apply_hard_combined(img_rgb: np.ndarray) -> np.ndarray:
    out = _apply_gamma(img_rgb, gamma=2.0)
    out = _apply_motion_blur(out, ksize=5)
    out = _apply_tilt(out, angle_deg=-7.0)
    return out


CONDITIONS: List[Tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = [
    ("clean", "Clean (Original)", lambda im: im),
    ("low_light", "Low-Light (Gamma 2.6)", lambda im: _apply_gamma(im, 2.6)),
    ("motion_blur", "Motion Blur (7px Hand-Shake)", lambda im: _apply_motion_blur(im, 7)),
    ("tilted_8deg", "Camera Tilt (+8°)", lambda im: _apply_tilt(im, 8.0)),
    ("hard_combined", "Hard Combined (Dark + Blur + -7° Tilt)", _apply_hard_combined),
]


def load_vi_labels(gt_json: Path, img_dir: Path, lang_filter: str = "vi") -> List[Dict[str, Any]]:
    raw = json.loads(gt_json.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    else:
        items = raw.get("samples") or raw.get("ocr_samples") or []
    selected: List[Dict[str, Any]] = []
    for row in items:
        row_lang = str(row.get("lang", "vi")).lower()
        if lang_filter and lang_filter != "all" and not row_lang.startswith(lang_filter):
            continue
        rel = row.get("image") or row.get("image_path") or ""
        img_path = Path(rel) if Path(rel).is_absolute() else img_dir / rel
        if not img_path.exists():
            alt = gt_json.parent / rel
            if alt.exists():
                img_path = alt
        if not img_path.exists():
            alt_root = PROJECT_ROOT / rel
            if alt_root.exists():
                img_path = alt_root
        if img_path.exists():
            selected.append(
                {
                    "id": row.get("id", img_path.stem),
                    "image_path": img_path,
                    "gt_text": row.get("gt_text") or row.get("ground_truth") or "",
                    "lang": row_lang,
                }
            )
    return selected


def run_robustness_eval(
    samples: List[Dict[str, Any]],
    device: str = "auto",
    backend: str = "rapidocr_vietocr",
) -> Dict[str, Any]:
    # Share a single loaded OCR engine across all 3 arms to save VRAM & startup time
    plugin = OCRSafetyPlugin(
        ocr_backend=backend,
        device=device,
        min_ocr_confidence=0.30,
        enable_preprocess=True,
        preprocess_mode="adaptive",
        enable_spatial=False,
    )

    # Warmup once so timing reflects steady-state inference
    if samples:
        warm_bytes = samples[0]["image_path"].read_bytes()
        plugin.analyze_text_and_safety(warm_bytes, lang="vi")

    rows: List[Dict[str, Any]] = []
    for cond_key, cond_label, transform in CONDITIONS:
        raw_cers, raw_waccs, raw_lats = [], [], []
        fix_cers, fix_waccs, fix_lats = [], [], []
        adp_cers, adp_waccs, adp_lats = [], [], []

        for s in samples:
            base_rgb = np.asarray(Image.open(s["image_path"]).convert("RGB"))
            degraded_rgb = transform(base_rgb)
            degraded_bytes = _to_png_bytes(degraded_rgb)
            gt = s["gt_text"]

            plugin.enable_preprocess = False
            plugin.preprocess_mode = "none"
            out_raw = plugin.analyze_text_and_safety(degraded_bytes, lang=s["lang"])
            raw_cers.append(compute_cer(gt, out_raw.ocr_text))
            raw_waccs.append(compute_word_accuracy(gt, out_raw.ocr_text))
            raw_lats.append(out_raw.latency_ms)

            plugin.enable_preprocess = True
            plugin.preprocess_mode = "fixed"
            out_fix = plugin.analyze_text_and_safety(degraded_bytes, lang=s["lang"])
            fix_cers.append(compute_cer(gt, out_fix.ocr_text))
            fix_waccs.append(compute_word_accuracy(gt, out_fix.ocr_text))
            fix_lats.append(out_fix.latency_ms)

            plugin.enable_preprocess = True
            plugin.preprocess_mode = "adaptive"
            out_adp = plugin.analyze_text_and_safety(degraded_bytes, lang=s["lang"])
            adp_cers.append(compute_cer(gt, out_adp.ocr_text))
            adp_waccs.append(compute_word_accuracy(gt, out_adp.ocr_text))
            adp_lats.append(out_adp.latency_ms)

        raw_cer_m, raw_wacc_m = statistics.mean(raw_cers), statistics.mean(raw_waccs)
        fix_cer_m, fix_wacc_m = statistics.mean(fix_cers), statistics.mean(fix_waccs)
        adp_cer_m, adp_wacc_m = statistics.mean(adp_cers), statistics.mean(adp_waccs)

        row = {
            "condition": cond_key,
            "label": cond_label,
            "num_samples": len(samples),
            "raw_cer": round(raw_cer_m, 4),
            "raw_word_acc": round(raw_wacc_m, 4),
            "raw_latency_ms": round(statistics.mean(raw_lats), 2),
            "fixed_cer": round(fix_cer_m, 4),
            "fixed_word_acc": round(fix_wacc_m, 4),
            "fixed_latency_ms": round(statistics.mean(fix_lats), 2),
            "delta_fixed_word_acc": round(fix_wacc_m - raw_wacc_m, 4),
            # Keep improved_* aliases mapped to Adaptive (Ours) for downstream chart compatibility
            "improved_cer": round(adp_cer_m, 4),
            "improved_word_acc": round(adp_wacc_m, 4),
            "improved_latency_ms": round(statistics.mean(adp_lats), 2),
            "delta_cer": round(adp_cer_m - raw_cer_m, 4),
            "delta_word_acc": round(adp_wacc_m - raw_wacc_m, 4),
        }
        rows.append(row)
        print(
            f"[{cond_label:38s}] "
            f"Raw={row['raw_word_acc']*100:5.1f}% | "
            f"Fixed={row['fixed_word_acc']*100:5.1f}% ({row['delta_fixed_word_acc']*100:+5.1f}%) | "
            f"Adaptive={row['improved_word_acc']*100:5.1f}% ({row['delta_word_acc']*100:+5.1f}%) "
            f"[CER {row['raw_cer']:.4f} -> {row['improved_cer']:.4f}]"
        )

    return {
        "backend": backend,
        "device": plugin.device,
        "num_samples_per_condition": len(samples),
        "conditions": rows,
    }


def write_markdown_report(result: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Sang (Track C) — Blind-Photography OCR Robustness Breakdown (Raw vs Fixed vs Adaptive)",
        "",
        f"Backend: `{result['backend']}` | Device: `{result['device']}` | Samples per condition: `{result['num_samples_per_condition']}` Vietnamese images.",
        "",
        "Compares **Raw OCR** (`none`) vs **Fixed Preprocessing** (`fixed`, unconditional CLAHE+Sharpen+Deskew) vs **Adaptive Preprocessing (Ours)** (`adaptive`, quality-gated).",
        "",
        "| Condition | Raw CER ↓ | Fixed CER ↓ | Adaptive CER ↓ | Raw WAcc ↑ | Fixed WAcc ↑ (Δ) | Adaptive WAcc ↑ (Δ) | Adaptive Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in result["conditions"]:
        lines.append(
            f"| {r['label']} | {r['raw_cer']:.4f} | {r['fixed_cer']:.4f} | **{r['improved_cer']:.4f}** "
            f"| {r['raw_word_acc']*100:.2f}% | {r['fixed_word_acc']*100:.2f}% ({r['delta_fixed_word_acc']*100:+.2f}%) "
            f"| **{r['improved_word_acc']*100:.2f}% ({r['delta_word_acc']*100:+.2f}%)** "
            f"| {r['improved_latency_ms']:.1f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind-photography OCR robustness benchmark (Raw vs Fixed vs Adaptive)")
    parser.add_argument(
        "--dataset",
        type=str,
        default="labels",
        choices=["labels", "history"],
        help="Preset dataset: 'labels' (sample_labels) or 'history' (history_eval_samples)",
    )
    parser.add_argument("--gt-json", type=Path, default=None)
    parser.add_argument("--img-dir", type=Path, default=None)
    parser.add_argument("--lang", type=str, default="vi", help="Filter language (vi or all)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", type=str, default="rapidocr_vietocr")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--report-prefix", type=str, default=None, help="Override output file prefix")
    args = parser.parse_args()

    if args.dataset == "history":
        gt_json = args.gt_json or (
            PROJECT_ROOT / "modules" / "sang" / "history_eval_samples" / "history_ground_truth.json"
        )
        img_dir = args.img_dir or (PROJECT_ROOT / "modules" / "sang" / "history_eval_samples" / "images")
        prefix = args.report_prefix or "sang_history_robustness"
    else:
        gt_json = args.gt_json or (
            PROJECT_ROOT / "modules" / "sang" / "sample_labels" / "ground_truth.json"
        )
        img_dir = args.img_dir or (PROJECT_ROOT / "modules" / "sang" / "sample_labels" / "images")
        prefix = args.report_prefix or "sang_ocr_robustness"

    samples = load_vi_labels(gt_json, img_dir, lang_filter=args.lang)
    if not samples:
        print(f"[ERROR] No samples found in {gt_json} / {img_dir}")
        return 1

    print(
        f"Running Blind-Photography OCR Robustness Benchmark ({args.dataset}) "
        f"on {len(samples)} images x {len(CONDITIONS)} conditions..."
    )
    res = run_robustness_eval(samples, device=args.device, backend=args.backend)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{prefix}.json"
    out_md = args.out_dir / f"{prefix}.md"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(res, out_md)
    print(f"\n[SAVED] Markdown -> {out_md}")
    print(f"[SAVED] JSON     -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
