"""Helper to prepare and evaluate Sang's real mobile-camera photos (TEAM_ROLES.md).

Workflow for Sang:
1. Snap 10-15 real photos (medicine boxes, drink bottles, banknotes, street signs,
   including tilted / dim-light / EXIF-rotated phone photos) and put them in:
       modules/sang/real_photos/images/
2. Generate ground-truth JSON template:
       python modules/sang/eval_real_photos.py --init-template
3. Fill in `"gt_text"` for each image in `modules/sang/real_photos/ground_truth.json`
   (or leave empty for qualitative OCR + latency inspection).
4. Run evaluation:
       python modules/sang/eval_real_photos.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.eval_ocr_tts import compute_cer, compute_word_accuracy
from modules.sang.ocr_safety_plugin import OCRSafetyPlugin

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def init_template(photos_dir: Path) -> int:
    img_dir = photos_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_path = photos_dir / "ground_truth.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if gt_path.exists():
        raw = json.loads(gt_path.read_text(encoding="utf-8"))
        for row in raw if isinstance(raw, list) else raw.get("samples", []):
            existing[row.get("image", "")] = row

    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rows: List[Dict[str, Any]] = []
    for idx, p in enumerate(images, start=1):
        prev = existing.get(p.name, {})
        rows.append(
            {
                "id": prev.get("id", f"real_{idx:02d}"),
                "image": p.name,
                "category": prev.get("category", "medicine_or_sign"),
                "lang": prev.get("lang", "vi"),
                "gt_text": prev.get("gt_text", ""),
                "notes": prev.get("notes", ""),
            }
        )

    gt_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INIT] Found {len(rows)} image(s) in {img_dir} -> wrote template {gt_path}")
    if not rows:
        print("       Put 10-15 phone photos (.jpg/.png) into that folder and re-run --init-template.")
    return 0


def run_eval(photos_dir: Path, device: str, backend: str, out_dir: Path) -> int:
    img_dir = photos_dir / "images"
    gt_path = photos_dir / "ground_truth.json"
    if not gt_path.exists():
        print(f"[ERROR] {gt_path} not found. Run with --init-template first.")
        return 1

    rows = json.loads(gt_path.read_text(encoding="utf-8"))
    if not rows:
        print(f"[ERROR] No image entries in {gt_path}.")
        return 1

    plugin = OCRSafetyPlugin(
        ocr_backend=backend,
        device=device,
        min_ocr_confidence=0.30,
        enable_preprocess=True,
        enable_spatial=True,
    )

    details: List[Dict[str, Any]] = []
    cers, waccs, lats = [], [], []
    for row in rows:
        img_path = img_dir / row["image"]
        if not img_path.exists():
            print(f"[WARN] Missing image: {img_path}")
            continue
        out = plugin.analyze_text_and_safety(img_path.read_bytes(), lang=row.get("lang", "vi"))
        gt = (row.get("gt_text") or "").strip()
        cer = round(compute_cer(out.ocr_text, gt), 4) if gt else None
        wacc = round(compute_word_accuracy(out.ocr_text, gt), 4) if gt else None
        if cer is not None:
            cers.append(cer)
        if wacc is not None:
            waccs.append(wacc)
        lats.append(out.latency_ms)

        details.append(
            {
                "id": row.get("id", img_path.stem),
                "image": row["image"],
                "category": row.get("category", ""),
                "cer": cer,
                "word_accuracy": wacc,
                "confidence": out.confidence,
                "latency_ms": out.latency_ms,
                "spatial_hint": out.spatial_hint,
                "ground_truth": gt,
                "prediction": out.ocr_text,
            }
        )
        print(
            f"[{row.get('id', img_path.stem)}] lat={out.latency_ms:5.1f}ms | conf={out.confidence:.2f} | "
            f"CER={cer if cer is not None else 'N/A'} | text={out.ocr_text[:70]}"
        )

    summary = {
        "backend": backend,
        "device": plugin.device,
        "num_evaluated": len(details),
        "num_with_gt": len(cers),
        "mean_cer": round(statistics.mean(cers), 4) if cers else None,
        "mean_word_accuracy": round(statistics.mean(waccs), 4) if waccs else None,
        "latency_mean_ms": round(statistics.mean(lats), 2) if lats else None,
        "details": details,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "sang_real_photos_eval.json"
    out_md = out_dir / "sang_real_photos_eval.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    wacc_str = f"{summary['mean_word_accuracy']*100:.2f}%" if summary["mean_word_accuracy"] is not None else "N/A"
    md = [
        "# Sang (Track C) — Real Mobile-Camera Photos Evaluation",
        "",
        f"- Backend: `{backend}` | Device: `{plugin.device}` | Images: `{len(details)}` (`{len(cers)}` with GT)",
        f"- Mean CER: `{summary['mean_cer']}` | Mean Word Accuracy: `{wacc_str}` | Mean Latency: `{summary['latency_mean_ms']} ms`",
        "",
        "| ID | Category | CER ↓ | Word Acc ↑ | Latency (ms) | Spatial Hint | OCR Prediction |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for d in details:
        cer_s = f"{d['cer']:.4f}" if d["cer"] is not None else "-"
        wacc_s = f"{d['word_accuracy']*100:.1f}%" if d["word_accuracy"] is not None else "-"
        pred_s = d["prediction"].replace("|", "/")[:80]
        sp_s = d["spatial_hint"].replace("|", "/")
        md.append(f"| {d['id']} | {d['category']} | {cer_s} | {wacc_s} | {d['latency_ms']:.1f} | {sp_s} | {pred_s} |")

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_md}\n[SAVED] {out_json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and evaluate real phone camera photos")
    parser.add_argument("--photos-dir", type=Path, default=PROJECT_ROOT / "modules" / "sang" / "real_photos")
    parser.add_argument("--init-template", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", type=str, default="rapidocr_vietocr")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    if args.init_template:
        return init_template(args.photos_dir)
    return run_eval(args.photos_dir, device=args.device, backend=args.backend, out_dir=args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
