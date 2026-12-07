"""Batch OCR Cache Builder for all 1,629 Vietnamese History figures (Sang — Track C).

Produces `outputs/ocr_cache_all.json` so Track B (Bản) can inject verified
`ocr_text` (RapidOCR + VietOCR + Recursive XY-Cut + Adaptive Preprocessing)
directly into Experiment E2 (OCR-Aware & Page-Context Grounded VLM).

Features:
- Works seamlessly with either `data/manifest.jsonl` (once frozen by Đạt),
  extracted `Dataset/` folder (14 books, 1,629 figures), or raw `Dataset-*.zip`.
- Resumable checkpointing (`--resume`, `--checkpoint-every 50`) for safe Colab runs.
- O(1) lookup by both `sample_id` (`Hai_Ba_Trung__figure_page2_0`) and relative `image_path`.
- Includes `--dry-run` mode to verify 100% dataset indexing & Adaptive Preprocessing stats locally.

Usage:
    # Local verification (no OCR weights needed)
    python modules/sang/build_ocr_cache.py --dry-run

    # Full GPU run on Google Colab (resumable)
    python3 modules/sang/build_ocr_cache.py --device cuda --resume
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.ocr_safety_plugin import (
    OCRSafetyPlugin,
    assess_ocr_image_quality,
    decode_image_bytes,
)

DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "ocr_cache_all.json"


def make_sample_id(book: str, image_path: str) -> str:
    """Build TEAM_ROLES.md standard sample_id, e.g. 'Hai_Ba_Trung__figure_page2_0'."""
    book_slug = "_".join(book.strip().split())
    stem = Path(image_path.replace("\\", "/")).stem
    return f"{book_slug}__{stem}"


def infer_doc_type(book: str) -> str:
    return "SGK" if "lich su va dia li" in book.lower() else "Picture Book"


def collect_items_from_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Read image index from frozen `data/manifest.jsonl`."""
    items: List[Dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rel_path = str(obj.get("image_path") or obj.get("path") or "").replace("\\", "/")
        book = str(obj.get("book") or (rel_path.split("/")[1] if "/" in rel_path else "unknown"))
        sid = str(obj.get("sample_id") or make_sample_id(book, rel_path))
        items.append(
            {
                "sample_id": sid,
                "book": book,
                "doc_type": str(obj.get("doc_type") or obj.get("collection") or infer_doc_type(book)),
                "image_path": rel_path,
                "record_id": str(obj.get("record_id") or obj.get("id") or ""),
                "split": str(obj.get("split") or ""),
            }
        )
    return items


def collect_items_from_dataset_dir(dataset_dir: Path) -> List[Dict[str, Any]]:
    """Scan all 14 books in extracted `Dataset/` and match every figure_detail PNG."""
    items: List[Dict[str, Any]] = []
    seen_sids: set = set()

    for book_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        book = book_dir.name
        doc_type = infer_doc_type(book)
        crop_dirs = sorted(d for d in book_dir.iterdir() if d.is_dir())
        png_by_name = {
            png.name: png for cd in crop_dirs for png in sorted(cd.glob("*.png"))
        }

        matched_names: set = set()
        for jf in sorted(book_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                rec_id = str(obj.get("id") or "")
                for fd in obj.get("figure_detail") or []:
                    raw_p = str(fd.get("path") or "").replace("\\", "/")
                    fname = Path(raw_p).name
                    png_path = png_by_name.get(fname)
                    if png_path is None:
                        continue
                    matched_names.add(fname)
                    rel_path = png_path.relative_to(PROJECT_ROOT).as_posix()
                    sid = make_sample_id(book, rel_path)
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)
                    items.append(
                        {
                            "sample_id": sid,
                            "book": book,
                            "doc_type": doc_type,
                            "image_path": rel_path,
                            "record_id": rec_id,
                            "split": "",
                        }
                    )

        # Fallback: include any unmatched PNG in crop folders so nothing is missed
        for fname, png_path in sorted(png_by_name.items()):
            if fname in matched_names:
                continue
            rel_path = png_path.relative_to(PROJECT_ROOT).as_posix()
            sid = make_sample_id(book, rel_path)
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            items.append(
                {
                    "sample_id": sid,
                    "book": book,
                    "doc_type": doc_type,
                    "image_path": rel_path,
                    "record_id": "",
                    "split": "",
                }
            )

    return items


def collect_items_from_zip(zip_path: Path) -> List[Dict[str, Any]]:
    """Scan all PNG figures directly inside `Dataset-*.zip`."""
    items: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith(".png"):
                continue
            parts = name.replace("\\", "/").split("/")
            book = parts[1] if len(parts) >= 3 else "unknown"
            items.append(
                {
                    "sample_id": make_sample_id(book, name),
                    "book": book,
                    "doc_type": infer_doc_type(book),
                    "image_path": name,
                    "record_id": "",
                    "split": "",
                }
            )
    return items


def _read_image_bytes(
    image_path: str,
    zf: Optional[zipfile.ZipFile] = None,
) -> Optional[bytes]:
    if zf is not None:
        try:
            return zf.read(image_path)
        except KeyError:
            return None
    p = Path(image_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        return None
    return p.read_bytes()


def _atomic_save_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)


def lookup_ocr(
    cache: Dict[str, Any],
    sample_id: Optional[str] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Helper for Track B (Bản) to retrieve cached OCR by sample_id or relative image_path."""
    by_sid = cache.get("by_sample_id", {})
    if sample_id and sample_id in by_sid:
        return by_sid[sample_id]
    if image_path:
        norm = image_path.replace("\\", "/")
        mapped_sid = cache.get("by_image_path", {}).get(norm)
        if mapped_sid and mapped_sid in by_sid:
            return by_sid[mapped_sid]
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OCR cache for all 1,629 Vietnamese History figures")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional fallback Dataset-*.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--backend", type=str, default="rapidocr_vietocr")
    parser.add_argument(
        "--preprocess-mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "fixed", "none"],
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of images (0 = all)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify dataset indexing & Adaptive Preprocessing stats locally without loading OCR weights",
    )
    args = parser.parse_args()

    zf: Optional[zipfile.ZipFile] = None
    source_desc = ""
    if args.manifest.exists():
        items = collect_items_from_manifest(args.manifest)
        source_desc = str(args.manifest.relative_to(PROJECT_ROOT).as_posix())
    elif args.dataset_dir.exists():
        items = collect_items_from_dataset_dir(args.dataset_dir)
        source_desc = "Dataset/"
    else:
        zip_path = args.zip_path
        if zip_path is None:
            zips = sorted(PROJECT_ROOT.glob("Dataset-*.zip"))
            zip_path = zips[0] if zips else None
        if zip_path is None or not zip_path.exists():
            print("[ERROR] Could not find data/manifest.jsonl, Dataset/, or Dataset-*.zip")
            return 1
        items = collect_items_from_zip(zip_path)
        zf = zipfile.ZipFile(zip_path)
        source_desc = zip_path.name

    if args.limit > 0:
        items = items[: args.limit]

    print(f"[INFO] Source: {source_desc} | Indexed figures: {len(items)}")

    if args.dry_run:
        readable = 0
        dark_cnt = lowc_cnt = tilt_cnt = blur_cnt = small_cnt = 0
        t0 = time.perf_counter()
        sample_diag_limit = min(len(items), 100)
        for idx, it in enumerate(items):
            raw = _read_image_bytes(it["image_path"], zf=zf)
            if raw:
                readable += 1
                if idx < sample_diag_limit:
                    rgb = decode_image_bytes(raw)
                    if rgb is not None:
                        d = assess_ocr_image_quality(rgb)
                        dark_cnt += int(d["is_dark"])
                        lowc_cnt += int(d["is_low_contrast"])
                        tilt_cnt += int(d["is_tilted"])
                        blur_cnt += int(d["is_blurry"])
                        small_cnt += int(d["is_small"])
        elapsed = time.perf_counter() - t0
        if zf is not None:
            zf.close()
        print(f"[DRY-RUN] Verified readable images: {readable}/{len(items)} in {elapsed:.2f}s")
        print(
            f"[DRY-RUN] Adaptive quality audit (first {sample_diag_limit} figs): "
            f"dark={dark_cnt}, low_contrast={lowc_cnt}, tilted={tilt_cnt}, blurry={blur_cnt}, small={small_cnt}"
        )
        print(f"[DRY-RUN] Example sample_ids: {[it['sample_id'] for it in items[:3]]}")
        return 0 if readable == len(items) else 1

    by_sample_id: Dict[str, Dict[str, Any]] = {}
    by_image_path: Dict[str, str] = {}

    if args.resume and args.output.exists():
        try:
            existing = json.loads(args.output.read_text(encoding="utf-8"))
            by_sample_id = dict(existing.get("by_sample_id", {}))
            by_image_path = dict(existing.get("by_image_path", {}))
            print(f"[RESUME] Loaded {len(by_sample_id)} cached entries from {args.output}")
        except Exception as exc:
            print(f"[WARN] Failed to load existing cache ({exc}); starting fresh.")

    plugin = OCRSafetyPlugin(
        ocr_backend=args.backend,
        lang="vi",
        min_ocr_confidence=0.30,
        enable_spatial=False,
        enable_preprocess=(args.preprocess_mode != "none"),
        preprocess_mode=args.preprocess_mode,
        device=args.device,
    )

    # Warm-up on first item
    if items:
        warm = _read_image_bytes(items[0]["image_path"], zf=zf)
        if warm:
            _ = plugin.analyze_text_and_safety(warm, lang="vi")

    t_start = time.perf_counter()
    processed_now = 0
    errors = 0

    def _build_payload() -> Dict[str, Any]:
        entries = list(by_sample_id.values())
        lats = [float(e["latency_ms"]) for e in entries if e.get("latency_ms", 0) > 0]
        non_empty = sum(1 for e in entries if e.get("has_text"))
        return {
            "meta": {
                "source": source_desc,
                "backend": args.backend,
                "preprocess_mode": args.preprocess_mode,
                "device": plugin.device,
                "total_indexed": len(items),
                "total_cached": len(entries),
                "non_empty_ocr": non_empty,
                "non_empty_ratio": round(non_empty / float(max(1, len(entries))), 4),
                "mean_latency_ms": round(statistics.mean(lats), 2) if lats else 0.0,
                "median_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            },
            "by_sample_id": by_sample_id,
            "by_image_path": by_image_path,
        }

    try:
        for idx, it in enumerate(items, start=1):
            sid = it["sample_id"]
            rel_path = it["image_path"]
            if sid in by_sample_id:
                by_image_path[rel_path] = sid
                continue

            img_bytes = _read_image_bytes(rel_path, zf=zf)
            if not img_bytes:
                errors += 1
                continue

            out = plugin.analyze_text_and_safety(img_bytes, lang="vi")
            text_clean = (out.ocr_text or "").strip()
            by_sample_id[sid] = {
                "sample_id": sid,
                "book": it["book"],
                "doc_type": it["doc_type"],
                "image_path": rel_path,
                "record_id": it["record_id"],
                "split": it["split"],
                "ocr_text": text_clean,
                "confidence": round(float(out.confidence), 4),
                "latency_ms": round(float(out.latency_ms), 2),
                "has_text": bool(text_clean),
                "word_count": len(text_clean.split()) if text_clean else 0,
            }
            by_image_path[rel_path] = sid
            processed_now += 1

            if processed_now % max(1, args.checkpoint_every) == 0:
                elapsed = time.perf_counter() - t_start
                rate = processed_now / max(1e-6, elapsed)
                remaining = len(items) - len(by_sample_id)
                eta_min = (remaining / max(1e-6, rate)) / 60.0
                _atomic_save_json(_build_payload(), args.output)
                print(
                    f"[{len(by_sample_id):4d}/{len(items)}] "
                    f"speed={rate:.2f} img/s | ETA={eta_min:.1f} min | saved checkpoint -> {args.output}"
                )
    finally:
        if zf is not None:
            zf.close()

    payload = _build_payload()
    _atomic_save_json(payload, args.output)
    total_sec = time.perf_counter() - t_start
    print(
        f"\n[DONE] Cached {payload['meta']['total_cached']}/{len(items)} figures "
        f"(non-empty OCR: {payload['meta']['non_empty_ocr']}, "
        f"mean latency: {payload['meta']['mean_latency_ms']} ms, errors: {errors}) "
        f"in {total_sec/60.0:.2f} min -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
