"""Blind-Photography OCR Robustness Benchmark for Sang (Track C).

Simulates realistic camera degradations encountered by blind users (ROADMAP.md Section 2.4):
1. clean         : Unmodified Vietnamese label images
2. low_light     : Dim/dark room capture (gamma=2.6, low luminance)
3. motion_blur   : Hand-shake motion blur (horizontal 7px kernel)
4. tilted_8deg   : Slanted phone angle (+8 deg camera tilt)
5. hard_combined : Combined dark (gamma=2.0) + blur (5px) + tilt (-7 deg)

Compares RapidOCR + VietOCR Hybrid with:
- Raw input (`enable_preprocess=False`)
- Full assistive preprocessing (`enable_preprocess=True`: Watermark suppression + Auto-Deskew + CLAHE + Sharpen)

Usage (on Google Colab T4 GPU):
    python3 modules/sang/eval_ocr_robustness.py --device cuda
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
    items = raw if isinstance(raw, list) else raw.get("samples", [])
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
    raw_plugin = OCRSafetyPlugin(
        ocr_backend=backend,
        device=device,
        min_ocr_confidence=0.30,
        enable_preprocess=False,
        enable_spatial=False,
    )
    imp_plugin = OCRSafetyPlugin(
        ocr_backend=backend,
        device=device,
        min_ocr_confidence=0.30,
        enable_preprocess=True,
        enable_spatial=False,
    )

    # Warmup once so timing reflects steady-state inference
    if samples:
        warm_bytes = samples[0]["image_path"].read_bytes()
        imp_plugin.analyze_text_and_safety(warm_bytes, lang="vi")

    rows: List[Dict[str, Any]] = []
    for cond_key, cond_label, transform in CONDITIONS:
        raw_cers, raw_waccs, raw_lats = [], [], []
        imp_cers, imp_waccs, imp_lats = [], [], []

        for s in samples:
            base_rgb = np.asarray(Image.open(s["image_path"]).convert("RGB"))
            degraded_rgb = transform(base_rgb)
            degraded_bytes = _to_png_bytes(degraded_rgb)
            gt = s["gt_text"]

            out_raw = raw_plugin.analyze_text_and_safety(degraded_bytes, lang=s["lang"])
            raw_cers.append(compute_cer(out_raw.ocr_text, gt))
            raw_waccs.append(compute_word_accuracy(out_raw.ocr_text, gt))
            raw_lats.append(out_raw.latency_ms)

            out_imp = imp_plugin.analyze_text_and_safety(degraded_bytes, lang=s["lang"])
            imp_cers.append(compute_cer(out_imp.ocr_text, gt))
            imp_waccs.append(compute_word_accuracy(out_imp.ocr_text, gt))
            imp_lats.append(out_imp.latency_ms)

        row = {
            "condition": cond_key,
            "label": cond_label,
            "num_samples": len(samples),
            "raw_cer": round(statistics.mean(raw_cers), 4),
            "raw_word_acc": round(statistics.mean(raw_waccs), 4),
            "raw_latency_ms": round(statistics.mean(raw_lats), 2),
            "improved_cer": round(statistics.mean(imp_cers), 4),
            "improved_word_acc": round(statistics.mean(imp_waccs), 4),
            "improved_latency_ms": round(statistics.mean(imp_lats), 2),
            "delta_cer": round(statistics.mean(imp_cers) - statistics.mean(raw_cers), 4),
            "delta_word_acc": round(statistics.mean(imp_waccs) - statistics.mean(raw_waccs), 4),
        }
        rows.append(row)
        print(
            f"[{cond_label:38s}] "
            f"Raw: CER={row['raw_cer']:.4f} WAcc={row['raw_word_acc']*100:5.1f}% | "
            f"Improved: CER={row['improved_cer']:.4f} WAcc={row['improved_word_acc']*100:5.1f}% "
            f"(ΔWAcc={row['delta_word_acc']*100:+5.1f}%)"
        )

    return {
        "backend": backend,
        "device": imp_plugin.device,
        "num_samples_per_condition": len(samples),
        "conditions": rows,
    }


def write_markdown_report(result: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Sang (Track C) — Blind-Photography OCR Robustness Breakdown",
        "",
        f"Backend: `{result['backend']}` | Device: `{result['device']}` | Samples per condition: `{result['num_samples_per_condition']}` Vietnamese labels.",
        "",
        "Compares **Raw OCR** (`enable_preprocess=False`) vs **Assistive Preprocessed OCR** (`Watermark suppression + Auto-Deskew + CLAHE + Sharpen`).",
        "",
        "| Condition | Raw CER ↓ | Improved CER ↓ | Δ CER | Raw Word Acc ↑ | Improved Word Acc ↑ | Δ Word Acc | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in result["conditions"]:
        lines.append(
            f"| {r['label']} | {r['raw_cer']:.4f} | **{r['improved_cer']:.4f}** | {r['delta_cer']:+.4f} "
            f"| {r['raw_word_acc']*100:.2f}% | **{r['improved_word_acc']*100:.2f}%** | {r['delta_word_acc']*100:+.2f}% "
            f"| {r['improved_latency_ms']:.1f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind-photography OCR robustness benchmark")
    parser.add_argument(
        "--gt-json",
        type=Path,
        default=PROJECT_ROOT / "modules" / "sang" / "sample_labels" / "ground_truth.json",
    )
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=PROJECT_ROOT / "modules" / "sang" / "sample_labels" / "images",
    )
    parser.add_argument("--lang", type=str, default="vi", help="Filter language (vi or all)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", type=str, default="rapidocr_vietocr")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    samples = load_vi_labels(args.gt_json, args.img_dir, lang_filter=args.lang)
    if not samples:
        print(f"[ERROR] No samples found in {args.gt_json} / {args.img_dir}")
        return 1

    print(f"Running Blind-Photography OCR Robustness Benchmark on {len(samples)} images x {len(CONDITIONS)} conditions...")
    res = run_robustness_eval(samples, device=args.device, backend=args.backend)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "sang_ocr_robustness.json"
    out_md = args.out_dir / "sang_ocr_robustness.md"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(res, out_md)
    print(f"\n[SAVED] Markdown -> {out_md}")
    print(f"[SAVED] JSON     -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
