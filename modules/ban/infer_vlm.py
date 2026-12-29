"""Resumable Batch Inference & Decoding Ablation CLI for Track B (Bản — modules/ban/).

Exports predictions in the exact TEAM_ROLES.md Section 2.2 schema:
    outputs/preds_<exp>_ban.json

Supports:
- Resumable checkpointing (`--resume`, `--checkpoint-every 20`) for safe Colab sessions.
- Grounding ablation (`image_only`, `ocr_grounded`, `full_grounded`).
- Decoding ablation (`greedy`, `balanced`, `beam`).
- Both `qwen25vl`, `qwen2vl`, `vintern`, and `mock` backends.

Usage:
    # Exp E2 inference on Test split (resumable)
    python modules/ban/infer_vlm.py \
        --backbone qwen25vl \
        --adapter-path checkpoints/e2_qwen25vl_grounded \
        --grounding-mode full_grounded \
        --decoding-preset balanced \
        --split test \
        --output outputs/preds_e2_ban.json \
        --resume
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ban.caption_plugin import CaptionPlugin
from modules.ban.data_utils import DEFAULT_OCR_CACHE, load_manifest


def _save_json(path: Path, data: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch VLM inference for Track B predictions.")
    parser.add_argument("--backbone", choices=["qwen25vl", "qwen2vl", "vintern", "mock"], default="qwen25vl")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--grounding-mode",
        choices=["image_only", "ocr_grounded", "full_grounded"],
        default="full_grounded",
    )
    parser.add_argument("--detail-mode", choices=["fast", "medium", "detail"], default="detail")
    parser.add_argument("--decoding-preset", choices=["greedy", "balanced", "prompt_exempt", "beam"], default="balanced")
    parser.add_argument("--uncertainty-threshold", type=float, default=0.62)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/preds_e2_ban.json"))
    args = parser.parse_args()

    records = load_manifest(manifest_path=args.manifest, ocr_cache_path=args.ocr_cache)
    split_records = [r for r in records if r["split"] == args.split]
    if args.max_samples:
        split_records = split_records[: args.max_samples]

    existing_by_sid: Dict[str, Dict[str, Any]] = {}
    if args.resume and args.output.exists():
        loaded = json.loads(args.output.read_text(encoding="utf-8"))
        for row in loaded:
            existing_by_sid[row["sample_id"]] = row
        print(f"[RESUME] Loaded {len(existing_by_sid)} completed predictions from {args.output}")

    plugin = CaptionPlugin(
        backend=args.backbone,
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        load_in_4bit=not args.no_4bit,
        grounding_mode=args.grounding_mode,
        decoding_preset=args.decoding_preset,
        uncertainty_threshold=args.uncertainty_threshold,
    )

    results: List[Dict[str, Any]] = []
    newly_done = 0
    total = len(split_records)

    for idx, rec in enumerate(split_records, start=1):
        sid = rec["sample_id"]
        if sid in existing_by_sid:
            results.append(existing_by_sid[sid])
            continue

        img_path = PROJECT_ROOT / rec["image_path"]
        img_bytes = img_path.read_bytes() if img_path.exists() else b""

        cap_out = plugin.predict_caption(
            image_bytes=img_bytes,
            mode=args.detail_mode,
            ocr_context=rec.get("ocr_text", ""),
            page_context=rec.get("page_text_in_image", ""),
            metadata={"title": rec.get("title") or rec.get("book", ""), "doc_type": rec.get("doc_type", "")},
        )
        rep = plugin.last_report

        row = {
            "sample_id": sid,
            "book": rec["book"],
            "doc_type": rec["doc_type"],
            "has_text": rec.get("has_text", False),
            "prediction": cap_out.caption,
            "confidence": cap_out.confidence,
            "is_uncertain": cap_out.is_uncertain,
            "latency_ms": cap_out.latency_ms,
            "factuality_flags": rep.flags if rep else [],
        }
        results.append(row)
        newly_done += 1

        if newly_done % args.checkpoint_every == 0 or idx == total:
            _save_json(args.output, results)
            print(
                f"[{idx}/{total}] saved -> {args.output} | last={sid} "
                f"conf={cap_out.confidence:.3f} unc={cap_out.is_uncertain} lat={cap_out.latency_ms:.1f}ms"
            )

    _save_json(args.output, results)
    print(f"Finished {len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
