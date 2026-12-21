"""Build stratified 60-sample Gold Test Subset (`data/gold_test_subset.jsonl`) for human review.

Track A (Đạt — modules/dat/build_gold_subset.py) deterministically selects 60 figures
from the frozen 236-sample Book-Level Test split (`data/manifest.jsonl`):
  - 30 Picture Book figures (`Hai Ba Trung`, always including anachronism-flagged items)
  - 30 SGK figures (`Lich Su va Dia Li 9`)
Within each book, balances OCR-bearing (`has_text=True`) and visual-only (`has_text=False`)
figures evenly across page positions, and assigns 15 samples each to Dat, Ban, Sang, Tai.

Output schema is 100% compatible with `modules/ban/evaluator.py`, which reads
`sample_id` and `caption_gold` (falling back to `caption_clean`). Initially
`caption_gold` equals `caption_clean` so reviewers only edit factual/OCR errors.

Also exports `reports/dat_gold_subset_review_guide.md` for fast ~15-minute team review.

Usage:
    python modules/dat/build_gold_subset.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_OUT_JSONL = PROJECT_ROOT / "data" / "gold_test_subset.jsonl"
DEFAULT_GUIDE_MD = PROJECT_ROOT / "reports" / "dat_gold_subset_review_guide.md"
REVIEWERS = ("Dat", "Ban", "Sang", "Tai")


def _evenly_spaced(items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    idx = np.linspace(0, len(items) - 1, k, dtype=int)
    # Guarantee uniqueness while keeping deterministic order
    seen: set = set()
    chosen: List[Dict[str, Any]] = []
    for i in idx:
        sid = items[int(i)]["sample_id"]
        if sid not in seen:
            seen.add(sid)
            chosen.append(items[int(i)])
    if len(chosen) < k:
        for it in items:
            if it["sample_id"] not in seen:
                seen.add(it["sample_id"])
                chosen.append(it)
            if len(chosen) == k:
                break
    return chosen


def select_book_stratified(records: List[Dict[str, Any]], target_n: int = 30) -> List[Dict[str, Any]]:
    """Select `target_n` items from one book: flagged first, then balanced has_text vs no-text."""
    flagged = [r for r in records if r.get("anachronism_flags")]
    selected_ids = {r["sample_id"] for r in flagged}
    selected: List[Dict[str, Any]] = list(flagged)

    remaining_pool = [r for r in records if r["sample_id"] not in selected_ids]
    with_ocr = [r for r in remaining_pool if r.get("has_text")]
    no_ocr = [r for r in remaining_pool if not r.get("has_text")]

    need = max(0, target_n - len(selected))
    want_ocr = min(len(with_ocr), need // 2 + (need % 2))
    want_no_ocr = min(len(no_ocr), need - want_ocr)
    # Top up if one bucket had fewer available items
    if want_ocr + want_no_ocr < need:
        extra = need - (want_ocr + want_no_ocr)
        if len(with_ocr) > want_ocr:
            add = min(len(with_ocr) - want_ocr, extra)
            want_ocr += add
            extra -= add
        if extra > 0 and len(no_ocr) > want_no_ocr:
            want_no_ocr += min(len(no_ocr) - want_no_ocr, extra)

    selected.extend(_evenly_spaced(with_ocr, want_ocr))
    selected.extend(_evenly_spaced(no_ocr, want_no_ocr))
    return selected[:target_n]


def build_gold_subset(
    manifest_path: Path = DEFAULT_MANIFEST,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    guide_md: Path = DEFAULT_GUIDE_MD,
    per_book: int = 30,
) -> List[Dict[str, Any]]:
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_records = [r for r in manifest if r.get("split") == "test"]

    pb_recs = [r for r in test_records if r.get("doc_type") == "Picture Book"]
    sgk_recs = [r for r in test_records if r.get("doc_type") == "SGK"]

    chosen_pb = select_book_stratified(pb_recs, target_n=per_book)
    chosen_sgk = select_book_stratified(sgk_recs, target_n=per_book)
    combined = chosen_pb + chosen_sgk

    # Order high-priority (anachronism-flagged) items first within round-robin assignment
    combined_sorted = sorted(
        combined,
        key=lambda r: (0 if r.get("anachronism_flags") else (1 if r.get("has_text") else 2), r["book"], r["sample_id"]),
    )

    gold_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(combined_sorted):
        reviewer = REVIEWERS[idx % len(REVIEWERS)]
        priority = "high" if (r.get("anachronism_flags") or r.get("has_text")) else "normal"
        gold_rows.append(
            {
                "sample_id": r["sample_id"],
                "book": r["book"],
                "doc_type": r["doc_type"],
                "image_path": r["image_path"],
                "has_text": bool(r.get("has_text")),
                "ocr_text": r.get("ocr_text", ""),
                "anachronism_flags": list(r.get("anachronism_flags") or []),
                "reviewer": reviewer,
                "review_status": "pending_human_review",
                "priority": priority,
                "review_notes": "",
                "caption_raw": r["caption_raw"],
                "caption_clean": r["caption_clean"],
                "caption_gold": r["caption_clean"],
            }
        )

    assert len(gold_rows) == per_book * 2, f"Expected {per_book * 2} gold rows, got {len(gold_rows)}"
    assert len({g["sample_id"] for g in gold_rows}) == len(gold_rows), "Duplicate sample_ids in gold subset!"
    test_id_set = {r["sample_id"] for r in test_records}
    assert all(g["sample_id"] in test_id_set for g in gold_rows), "Non-test sample leaked into gold subset!"

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in gold_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Export Vietnamese team review checklist
    by_reviewer: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in gold_rows:
        by_reviewer[row["reviewer"]].append(row)

    n_pb = sum(1 for g in gold_rows if g["doc_type"] == "Picture Book")
    n_sgk = sum(1 for g in gold_rows if g["doc_type"] == "SGK")
    n_ocr = sum(1 for g in gold_rows if g["has_text"])
    n_flag = sum(1 for g in gold_rows if g["anachronism_flags"])

    lines: List[str] = [
        "# Hướng Dẫn Hiệu Đính Tay `data/gold_test_subset.jsonl` (60 Mẫu Test Phân Tầng)",
        "",
        "> **Phân bổ:** **60 mẫu** rút từ tập `Test` (236 ảnh): **"
        f"{n_pb} Picture Book** (*Hai Bà Trưng*) + **{n_sgk} SGK** (*Lịch sử & Địa lí 9*), "
        f"trong đó có **{n_ocr} ảnh có chữ OCR** và **{n_flag} mẫu bị cờ cảnh báo ảo giác lịch sử**.",
        "> Mỗi thành viên phụ trách **15 mẫu (~15 phút)**. Chỉ cần sửa trực tiếp trường `caption_gold` "
        "nếu phát hiện sai lịch sử / sai tên riêng / sai số liệu OCR, sau đó đổi `review_status` thành `\"verified\"`.",
        "",
        "## Quy Trình Kiểm Tra Nhanh (3 Câu Hỏi)",
        "1. **Đúng chữ trên ảnh?** Đối chiếu cột `ocr_text` & mở file ảnh kiểm tra tên sách, nhân vật, năm, số liệu biểu đồ.",
        "2. **Có ảo giác lịch sử?** Xóa/sửa các câu bịa thời kỳ (VD: *kháng chiến chống Pháp* trên bìa *Hai Bà Trưng*, nhầm chữ Quốc ngữ thành chữ Hán).",
        "3. **Sạch định dạng nghe TTS?** Không để sót `**`, `#`, lời mở đầu AI, hoặc câu lặp vô tận.",
        "",
    ]

    for rev in REVIEWERS:
        items = by_reviewer[rev]
        lines += [
            f"## Thành viên: **{rev}** ({len(items)} mẫu)",
            "",
            "| # | Priority | Sample ID | Loại | Has OCR | Cờ / OCR trích yếu | Đường dẫn ảnh |",
            "| :---: | :---: | :--- | :---: | :---: | :--- | :--- |",
        ]
        for i, g in enumerate(items, start=1):
            ocr_short = g["ocr_text"].replace("\n", " ")[:60]
            if g["anachronism_flags"]:
                note = f"**FLAG:** `{', '.join(g['anachronism_flags'])}` · OCR: {ocr_short}"
            elif ocr_short:
                note = f"OCR: {ocr_short}"
            else:
                note = "*(chỉ hình ảnh)*"
            lines.append(
                f"| {i} | `{g['priority']}` | `{g['sample_id']}` | {g['doc_type']} | {'Yes' if g['has_text'] else 'No'} | {note} | `{g['image_path']}` |"
            )
        lines.append("")

    guide_md.parent.mkdir(parents=True, exist_ok=True)
    guide_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[OK] Gold test subset written : {out_jsonl} ({len(gold_rows)} samples: {n_pb} PB + {n_sgk} SGK, {n_ocr} OCR, {n_flag} flagged)")
    print(f"[OK] Review guide written     : {guide_md}")
    return gold_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 60-sample stratified data/gold_test_subset.jsonl.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--guide-md", type=Path, default=DEFAULT_GUIDE_MD)
    parser.add_argument("--per-book", type=int, default=30)
    args = parser.parse_args()
    build_gold_subset(
        manifest_path=args.manifest,
        out_jsonl=args.out_jsonl,
        guide_md=args.guide_md,
        per_book=args.per_book,
    )


if __name__ == "__main__":
    main()
