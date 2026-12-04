"""Helper to scaffold & validate Sang's 30-image real-world OCR dataset.

Scans `modules/sang/sample_labels/images/` and:
1. Creates or updates `modules/sang/sample_labels/ground_truth.json` with any new
   image files found (preserving existing manual annotations).
2. Checks how many images have valid non-empty `ground_truth` text and prints
   a clear readiness summary before running `eval_ocr_tts.py`.

Usage:
    python modules/sang/prepare_labels.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent / "sample_labels"
IMAGES_DIR = BASE_DIR / "images"
GT_PATH = BASE_DIR / "ground_truth.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    existing_rows: List[Dict[str, str]] = []
    if GT_PATH.exists():
        raw = json.loads(GT_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            existing_rows = raw

    by_image: Dict[str, Dict[str, str]] = {
        str(row.get("image", "")): row for row in existing_rows if row.get("image")
    }

    disk_images = sorted(
        p.name for p in IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    added = 0
    for idx, fname in enumerate(disk_images, start=1):
        if fname not in by_image:
            by_image[fname] = {
                "id": f"sang_lbl_{len(by_image) + 1:02d}",
                "image": fname,
                "category": "medicine",
                "condition": "clear",
                "lang": "vi",
                "ground_truth": "",
            }
            added += 1

    merged = list(by_image.values())
    if disk_images or not GT_PATH.exists():
        GT_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    missing_files = [r["image"] for r in merged if r.get("image") not in disk_images]
    annotated = [r for r in merged if str(r.get("ground_truth", "")).strip() and r.get("image") in disk_images]
    unannotated = [r["image"] for r in merged if not str(r.get("ground_truth", "")).strip() and r.get("image") in disk_images]

    print("=== SANG OCR DATASET STATUS ===")
    print(f"Images folder       : {IMAGES_DIR}")
    print(f"Ground truth JSON   : {GT_PATH}")
    print(f"Images on disk      : {len(disk_images)} (newly added to JSON: {added})")
    print(f"Ready for eval      : {len(annotated)} / 30 recommended")
    if unannotated:
        print(f"Need ground_truth   : {len(unannotated)} -> {unannotated[:5]}")
    if missing_files and disk_images:
        print(f"Missing image files : {missing_files}")
    elif not disk_images:
        print("Note: 'images/' is empty. Template entries in ground_truth.json are examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
