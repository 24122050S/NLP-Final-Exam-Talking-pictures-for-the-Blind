"""Quantitative benchmark for Sang's Spatial Safety module (YOLOv8n).

Evaluates spatial direction accuracy ("bên trái" / "ở giữa" / "bên phải"),
hazard alert detection (Precision / Recall / F1), primary object match rate,
and inference latency (mean / P50 / P95 ms) against ground-truth COCO bounding
boxes from Ultralytics' official COCO128 dataset (6.66 MB, 128 real images).

Usage on Google Colab / local:
    python modules/sang/eval_spatial_safety.py --ablation --data-dir /content/coco128
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.ocr_safety_plugin import (
    OCRSafetyPlugin,
    build_spatial_hint,
    decode_image_bytes,
)

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
REGIONS = ("left", "center", "right")


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def ensure_coco128(data_dir: Path) -> Tuple[Path, Path]:
    """Download and extract official COCO128 dataset if not already present."""
    images_dir = data_dir / "images" / "train2017"
    labels_dir = data_dir / "labels" / "train2017"
    if images_dir.is_dir() and labels_dir.is_dir() and any(images_dir.glob("*.jpg")):
        return images_dir, labels_dir

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir.parent / "coco128.zip"
    if not zip_path.exists():
        print(f"[DOWNLOAD] Fetching COCO128 ({COCO128_URL})...")
        req = urllib.request.Request(COCO128_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zip_path.write_bytes(resp.read())

    print(f"[EXTRACT] Unzipping {zip_path} -> {data_dir.parent}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir.parent)

    # Ultralytics zip extracts to <parent>/coco128
    extracted = data_dir.parent / "coco128"
    if extracted.is_dir() and extracted != data_dir:
        images_dir = extracted / "images" / "train2017"
        labels_dir = extracted / "labels" / "train2017"
    return images_dir, labels_dir


def extract_region(hint: str) -> str:
    """Parse normalized spatial region ('left' / 'center' / 'right' / 'none') from hint."""
    low = (hint or "").lower()
    if "bên trái" in low or "on the left" in low:
        return "left"
    if "bên phải" in low or "on the right" in low:
        return "right"
    if "ở giữa" in low or "in the center" in low:
        return "center"
    return "none"


def is_hazard_hint(hint: str) -> bool:
    low = (hint or "").lower().strip()
    return low.startswith(("chú ý", "caution"))


def extract_object_phrase(hint: str) -> str:
    """Extract primary object name from Vietnamese spatial hint for match scoring."""
    low = (hint or "").lower().strip()
    if not low:
        return ""
    # Format: "[chú ý: ]có <obj> [rất gần |gần ](bên trái|ở giữa|bên phải)"
    m = re.search(
        r"có\s+(.+?)\s+(?:rất gần\s+|gần\s+)?(?:bên trái|ở giữa|bên phải)",
        low,
    )
    return m.group(1).strip() if m else low


def load_gt_detections(
    label_path: Path,
    img_w: int,
    img_h: int,
    class_names: Dict[int, str],
) -> List[Dict[str, Any]]:
    """Parse YOLO .txt ground-truth boxes into build_spatial_hint detection format."""
    if not label_path.exists():
        return []
    detections: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        x1 = max(0.0, (cx - bw / 2.0) * img_w)
        y1 = max(0.0, (cy - bh / 2.0) * img_h)
        x2 = min(float(img_w), (cx + bw / 2.0) * img_w)
        y2 = min(float(img_h), (cy + bh / 2.0) * img_h)
        detections.append(
            {
                "xyxy": [x1, y1, x2, y2],
                "label": class_names.get(cls_id, str(cls_id)),
                "conf": 1.0,
            }
        )
    return detections


def evaluate_spatial_conf(
    image_paths: Sequence[Path],
    labels_dir: Path,
    min_det_conf: float = 0.30,
    min_hazard_conf: float | None = None,
    exp_name: str | None = None,
    lang: str = "vi",
) -> Dict[str, Any]:
    """Benchmark YOLOv8n spatial hints against ground-truth COCO boxes at a given threshold."""
    haz_conf = min_det_conf if min_hazard_conf is None else min_hazard_conf
    plugin = OCRSafetyPlugin(
        min_det_confidence=min_det_conf,
        min_hazard_confidence=haz_conf,
        enable_spatial=True,
    )
    model = plugin._get_yolo_model()
    if model is None:
        raise RuntimeError("YOLOv8n model could not be loaded.")
    class_names: Dict[int, str] = {int(k): str(v) for k, v in (model.names or {}).items()}

    # Warm-up 2 images so model/CUDA initialization doesn't pollute latency metrics
    for warm_path in image_paths[:2]:
        warm_rgb = decode_image_bytes(warm_path.read_bytes(), max_side=1280)
        if warm_rgb is not None:
            plugin._run_spatial(warm_rgb, lang=lang)

    details: List[Dict[str, Any]] = []
    latencies: List[float] = []
    confusion: Dict[str, Dict[str, int]] = {
        gt_r: {pred_r: 0 for pred_r in (*REGIONS, "none")} for gt_r in REGIONS
    }

    region_correct = 0
    obj_correct = 0
    exact_correct = 0
    tp_haz = fp_haz = fn_haz = tn_haz = 0

    for img_path in image_paths:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        img_rgb = decode_image_bytes(img_path.read_bytes(), max_side=1280)
        if img_rgb is None:
            continue
        h, w = img_rgb.shape[:2]
        gt_dets = load_gt_detections(lbl_path, img_w=w, img_h=h, class_names=class_names)
        if not gt_dets:
            continue

        gt_hint = build_spatial_hint(gt_dets, image_width=w, image_height=h, lang=lang)
        gt_region = extract_region(gt_hint)
        gt_hazard = is_hazard_hint(gt_hint)
        gt_obj = extract_object_phrase(gt_hint)

        t0 = time.perf_counter()
        pred_hint = plugin._run_spatial(img_rgb, lang=lang)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        pred_region = extract_region(pred_hint)
        pred_hazard = is_hazard_hint(pred_hint)
        pred_obj = extract_object_phrase(pred_hint)

        if gt_region in confusion:
            confusion[gt_region][pred_region] += 1

        reg_ok = pred_region == gt_region
        obj_ok = bool(gt_obj) and (pred_obj == gt_obj)
        ex_ok = pred_hint == gt_hint

        if reg_ok:
            region_correct += 1
        if obj_ok:
            obj_correct += 1
        if ex_ok:
            exact_correct += 1

        if gt_hazard and pred_hazard:
            tp_haz += 1
        elif (not gt_hazard) and pred_hazard:
            fp_haz += 1
        elif gt_hazard and (not pred_hazard):
            fn_haz += 1
        else:
            tn_haz += 1

        details.append(
            {
                "image": img_path.name,
                "gt_hint": gt_hint,
                "pred_hint": pred_hint,
                "gt_region": gt_region,
                "pred_region": pred_region,
                "region_match": int(reg_ok),
                "object_match": int(obj_ok),
                "gt_hazard": int(gt_hazard),
                "pred_hazard": int(pred_hazard),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    n = len(details)
    haz_prec = tp_haz / float(tp_haz + fp_haz) if (tp_haz + fp_haz) > 0 else 0.0
    haz_rec = tp_haz / float(tp_haz + fn_haz) if (tp_haz + fn_haz) > 0 else 0.0
    haz_f1 = (2 * haz_prec * haz_rec / (haz_prec + haz_rec)) if (haz_prec + haz_rec) > 0 else 0.0

    per_region_acc: Dict[str, float] = {}
    for reg in REGIONS:
        total_reg = sum(confusion[reg].values())
        per_region_acc[reg] = round(confusion[reg][reg] / float(total_reg), 4) if total_reg > 0 else 0.0

    summary = {
        "exp_name": exp_name or f"YOLOv8n Spatial (conf={min_det_conf:.2f})",
        "min_det_conf": min_det_conf,
        "min_hazard_conf": haz_conf,
        "device": plugin.device,
        "num_samples": n,
        "region_accuracy": round(region_correct / float(n), 4) if n else 0.0,
        "left_acc": per_region_acc["left"],
        "center_acc": per_region_acc["center"],
        "right_acc": per_region_acc["right"],
        "object_match_rate": round(obj_correct / float(n), 4) if n else 0.0,
        "exact_hint_match": round(exact_correct / float(n), 4) if n else 0.0,
        "hazard_precision": round(haz_prec, 4),
        "hazard_recall": round(haz_rec, 4),
        "hazard_f1": round(haz_f1, 4),
        "hazard_counts": {"TP": tp_haz, "FP": fp_haz, "FN": fn_haz, "TN": tn_haz},
        "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
        "confusion_matrix": confusion,
    }
    return {"summary": summary, "details": details}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Sang's YOLOv8n Spatial Safety module")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/content/coco128") if Path("/content").exists() else PROJECT_ROOT / "data" / "coco128",
        help="Path to COCO128 folder (downloaded automatically if missing)",
    )
    parser.add_argument("--conf", type=float, default=0.40, help="Detection confidence threshold")
    parser.add_argument("--ablation", action="store_true", help="Compare conf=0.25, 0.40, 0.55")
    parser.add_argument("--max-images", type=int, default=128, help="Max images to evaluate")
    parser.add_argument("--lang", type=str, default="vi", help="Hint language (vi or en)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Output directory for CSV/JSON/MD reports",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images_dir, labels_dir = ensure_coco128(args.data_dir)
    image_paths = sorted(images_dir.glob("*.jpg"))[: args.max_images]
    print(f"[INFO] Loaded {len(image_paths)} COCO128 images from {images_dir}")

    if args.ablation:
        configs = [
            ("YOLOv8n Single-Thresh (conf=0.25)", 0.25, 0.25),
            ("YOLOv8n Single-Thresh (conf=0.40)", 0.40, 0.40),
            ("YOLOv8n Single-Thresh (conf=0.55)", 0.55, 0.55),
            ("YOLOv8n Dual-Thresh (haz=0.25, norm=0.30)", 0.30, 0.25),
        ]
    else:
        configs = [(f"YOLOv8n Spatial (conf={args.conf:.2f})", args.conf, args.conf)]

    summaries: List[Dict[str, Any]] = []

    for label, norm_c, haz_c in configs:
        print(f"\n--- Benchmarking {label} ---")
        res = evaluate_spatial_conf(
            image_paths,
            labels_dir,
            min_det_conf=norm_c,
            min_hazard_conf=haz_c,
            exp_name=label,
            lang=args.lang,
        )
        summaries.append(res["summary"])
        if "Dual-Thresh" in label or len(configs) == 1:
            detail_csv = args.out_dir / f"sang_spatial_details_norm{norm_c:.2f}_haz{haz_c:.2f}.csv"
            if res["details"]:
                with detail_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(res["details"][0].keys()))
                    writer.writeheader()
                    writer.writerows(res["details"])
                print(f"[SAVED] Spatial details -> {detail_csv}")

    # Save summary CSV (flat scalar fields)
    flat_fields = [
        "exp_name",
        "min_det_conf",
        "device",
        "num_samples",
        "region_accuracy",
        "left_acc",
        "center_acc",
        "right_acc",
        "object_match_rate",
        "exact_hint_match",
        "hazard_precision",
        "hazard_recall",
        "hazard_f1",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    csv_path = args.out_dir / "sang_spatial_ablation.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=flat_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\n[SAVED] Spatial Ablation CSV -> {csv_path}")

    # Save Markdown table + confusion matrix for the default conf=0.40 run
    md_lines = [
        "# Sang (Track C) — Spatial Safety (`YOLOv8n`) Quantitative Benchmark",
        "",
        f"Evaluated on official **COCO128** ground-truth bounding boxes (`N = {summaries[0]['num_samples']}` labeled real images, device: `{summaries[0]['device']}`).",
        "",
        "## 1. Threshold Ablation (`conf = 0.25 / 0.40 / 0.55`)",
        "",
        "| Configuration | Region Acc (All) ↑ | Left ↑ | Center ↑ | Right ↑ | Object Match ↑ | Hazard Prec ↑ | Hazard Rec ↑ | Hazard F1 ↑ | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['exp_name']} | {s['region_accuracy']*100:.2f}% | "
            f"{s['left_acc']*100:.2f}% | {s['center_acc']*100:.2f}% | {s['right_acc']*100:.2f}% | "
            f"{s['object_match_rate']*100:.2f}% | "
            f"{s['hazard_precision']*100:.2f}% | {s['hazard_recall']*100:.2f}% | {s['hazard_f1']*100:.2f}% | "
            f"{s['latency_mean_ms']:.2f} |"
        )

    ref = next((s for s in summaries if "Dual-Thresh" in s["exp_name"]), summaries[0])
    cm = ref["confusion_matrix"]
    md_lines.extend(
        [
            "",
            f"## 2. Spatial Region Confusion Matrix (`{ref['exp_name']}`)",
            "",
            "| Ground Truth \\ Predicted | Left (`bên trái`) | Center (`ở giữa`) | Right (`bên phải`) | None |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for gt_r in REGIONS:
        row = cm[gt_r]
        md_lines.append(f"| **{gt_r.capitalize()}** | {row['left']} | {row['center']} | {row['right']} | {row['none']} |")

    md_path = args.out_dir / "sang_spatial_ablation.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[SAVED] Spatial Ablation MD -> {md_path}")

    json_path = args.out_dir / "sang_spatial_eval_summary.json"
    json_path.write_text(json.dumps({"spatial_ablation": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] Spatial Summary JSON -> {json_path}")
    print("\n" + "\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
