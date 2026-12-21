"""Build and freeze the shared Book-Level Split manifest (`data/manifest.jsonl`).

Track A (Đạt — modules/dat/build_manifest.py) scans all 14 books / 1,629 cropped figures
in `Dataset/`, joins Sang's `outputs/ocr_cache_all.json`, extracts image metadata via PIL,
runs data-quality & historical anachronism audits, and writes the frozen `data/manifest.jsonl`.

CRITICAL ALIGNMENT:
- Uses the exact deterministic Book-Level Split (`DEFAULT_BOOK_SPLIT`) and `sample_id`
  convention already locked in `modules/ban/data_utils.py` and `outputs/ocr_cache_all.json`:
    - Test  (236): Hai Ba Trung (96) + Lich Su va Dia Li 9 (140)
    - Val   (210): Ly Thuong Kiet (115) + Lich Su va Dia Li 7 (95)
    - Train (1,183): remaining 8 Picture Books + Lich Su va Dia Li 6 & 8
- Preserves exact deterministic traversal order (`sorted(book_dir)`, `sorted(jsonl)`,
  `figure_detail` order) and validates 1-to-1 `test` `sample_id` parity against
  `outputs/preds_e2_ban.json` (when present).

Usage:
    python modules/dat/build_manifest.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_OCR_CACHE = PROJECT_ROOT / "outputs" / "ocr_cache_all.json"
DEFAULT_OUTPUT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_BAN_E2_PREDS = PROJECT_ROOT / "outputs" / "preds_e2_ban.json"

# Deterministic stratified Book-Level Split (0 book leakage, aligned 100% with Track B)
DEFAULT_BOOK_SPLIT: Dict[str, str] = {
    "Hai Ba Trung": "test",
    "Lich Su va Dia Li 9": "test",
    "Ly Thuong Kiet": "val",
    "Lich Su va Dia Li 7": "val",
    "Co Lau Van Thang Vuong": "train",
    "Nhuy Kieu Tuong Quan Ba Trieu": "train",
    "Nuoc Dai Viet": "train",
    "Nuoc Van Xuan": "train",
    "Thang Long Buoi Dau": "train",
    "Vua Le Dai Hanh": "train",
    "Xay Dang Nha Ly": "train",
    "Y Lan Nguyen Phi": "train",
    "Lich Su va Dia Li 6": "train",
    "Lich Su va Dia Li 8": "train",
}

EXPECTED_SPLIT_COUNTS = {"train": 1183, "val": 210, "test": 236}
EXPECTED_TOTAL = 1629
EXPECTED_HAS_TEXT = 516

# Text cleaning & defect detection regexes (aligned with modules/ban/data_utils.py)
_AI_PREAMBLE_PATTERNS = [
    re.compile(r"^\s*(dưới đây là|đây là)\s+(bản\s+)?(mô tả|nội dung|thông tin)[^:\n]{0,80}:\s*", re.IGNORECASE),
    re.compile(r"^\s*(chắc chắn rồi|vâng|dạ|tất nhiên)[,!\.\s]+", re.IGNORECASE),
    re.compile(r"^\s*mô tả chi tiết\s*(hình ảnh|bức tranh)?\s*:\s*", re.IGNORECASE),
]
_MARKDOWN_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_MARKDOWN_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MARKDOWN_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_|`)")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Historical anachronism / script hallucination checks (aligned with factuality_filter.py)
_PRE_COLONIAL_BOOK_MARKERS = (
    "hai ba trung",
    "hai bà trưng",
    "ba trieu",
    "bà triệu",
    "van xuan",
    "vạn xuân",
    "co lau",
    "cờ lau",
    "le dai hanh",
    "lê đại hành",
    "nha ly",
    "nhà lý",
    "thang long",
    "thăng long",
    "dai viet",
    "đại việt",
    "y lan",
    "ỷ lan",
    "ly thuong kiet",
    "lý thường kiệt",
)

_MODERN_ANACHRONISM_PHRASES = (
    "kháng chiến chống pháp",
    "chống thực dân pháp",
    "kháng chiến chống mỹ",
    "chống đế quốc mỹ",
    "chiến tranh thế giới",
    "cách mạng tháng tám",
    "điện biên phủ",
    "đảng cộng sản",
)

_HAN_SCRIPT_HALLUCINATION_PHRASES = (
    "viết bằng chữ hán",
    "kiểu chữ hán nôm",
    "bằng chữ hán nôm",
    "chữ hán cổ",
)


def make_sample_id(book: str, image_path: str) -> str:
    """Standard sample_id matching Sang's ocr_cache_all.json & Bản's data_utils.py."""
    book_slug = "_".join(book.strip().split())
    stem = Path(image_path.replace("\\", "/")).stem
    return f"{book_slug}__{stem}"


def infer_doc_type(book: str) -> str:
    return "SGK" if "lich su va dia li" in book.lower() else "Picture Book"


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        .replace("đ", "d")
        .replace("Đ", "D")
    )


def compute_4gram_repetition(text: str) -> float:
    """Return fraction of repeated 4-grams in text (0.0 = unique, 1.0 = total loop)."""
    tokens = _WORD_RE.findall((text or "").lower())
    if len(tokens) < 8:
        return 0.0
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    unique = len(set(ngrams))
    return 1.0 - (unique / max(len(ngrams), 1))


def is_degenerate_caption(
    text: str,
    max_words: int = 850,
    max_rep_ratio: float = 0.42,
) -> Tuple[bool, str]:
    """Detect synthetic VLM degeneration (runaway length or endless repetition loop)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True, "empty_caption"
    words = cleaned.split()
    if len(words) > max_words:
        return True, f"excessive_length_{len(words)}w"
    rep = compute_4gram_repetition(cleaned)
    if rep > max_rep_ratio and len(words) >= 120:
        return True, f"high_4gram_repetition_{rep:.2f}"
    return False, ""


def truncate_degenerate_tail(text: str, max_sentences: int = 12, max_words: int = 420) -> str:
    """Rescue a degenerate caption by keeping non-repeating leading sentences."""
    raw = (text or "").strip()
    if not raw:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", raw)
    kept: List[str] = []
    seen_norm: set = set()
    word_total = 0
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        norm = " ".join(_WORD_RE.findall(s.lower()))
        if not norm or norm in seen_norm:
            continue
        s_words = s.split()
        if word_total + len(s_words) > max_words and kept:
            break
        seen_norm.add(norm)
        kept.append(s)
        word_total += len(s_words)
        if len(kept) >= max_sentences:
            break
    return " ".join(kept).strip()


def detect_markdown(text: str) -> bool:
    if not text:
        return False
    return bool(
        _MARKDOWN_HEADING_RE.search(text)
        or _MARKDOWN_BULLET_RE.search(text)
        or _MARKDOWN_BOLD_ITALIC_RE.search(text)
    )


def detect_ai_preamble(text: str) -> bool:
    if not text:
        return False
    s = unicodedata.normalize("NFC", text)
    return any(pat.search(s) for pat in _AI_PREAMBLE_PATTERNS)


def detect_historical_anachronisms(book: str, caption: str) -> List[str]:
    """Flag potential era anachronisms or script hallucinations in Vietnamese captions."""
    flags: List[str] = []
    if not caption:
        return flags
    book_norm = _strip_accents(book.lower())
    cap_nfc = unicodedata.normalize("NFC", caption.lower())

    is_pre_colonial = any(_strip_accents(m) in book_norm for m in _PRE_COLONIAL_BOOK_MARKERS)
    if is_pre_colonial:
        for phrase in _MODERN_ANACHRONISM_PHRASES:
            if phrase in cap_nfc:
                flags.append(f"modern_anachronism:{phrase}")
        for phrase in _HAN_SCRIPT_HALLUCINATION_PHRASES:
            if phrase in cap_nfc:
                flags.append(f"script_hallucination:{phrase}")
    return flags


def clean_caption_text(
    text: str,
    strip_markdown: bool = True,
    strip_preamble: bool = True,
    repair_degenerate: bool = True,
    max_words: int = 450,
) -> str:
    """Clean synthetic Vietnamese historical captions (NFC, no Markdown/preamble, repair loops)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")

    if strip_markdown:
        s = _MARKDOWN_HEADING_RE.sub("", s)
        s = _MARKDOWN_BULLET_RE.sub("", s)
        s = _MARKDOWN_BOLD_ITALIC_RE.sub("", s)

    if strip_preamble:
        for pat in _AI_PREAMBLE_PATTERNS:
            s = pat.sub("", s)

    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.split("\n")]
    s = "\n".join(ln for ln in lines if ln)
    s = _MULTI_NEWLINE_RE.sub("\n\n", s).strip()

    if repair_degenerate:
        degen, _ = is_degenerate_caption(s, max_words=max_words)
        if degen:
            s = truncate_degenerate_tail(s, max_words=max_words)

    return s


def load_ocr_cache(ocr_cache_path: Path = DEFAULT_OCR_CACHE) -> Dict[str, Dict[str, Any]]:
    if not ocr_cache_path.exists():
        return {}
    payload = json.loads(ocr_cache_path.read_text(encoding="utf-8"))
    if "by_sample_id" in payload and isinstance(payload["by_sample_id"], dict):
        return payload["by_sample_id"]
    return payload


def verify_no_book_leakage(records: Sequence[Dict[str, Any]]) -> Tuple[bool, Dict[str, List[str]]]:
    book_splits: Dict[str, set] = {}
    for r in records:
        book_splits.setdefault(r["book"], set()).add(r["split"])
    leaks = {b: sorted(sp) for b, sp in book_splits.items() if len(sp) > 1}
    return len(leaks) == 0, leaks


def build_manifest(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    output_path: Path = DEFAULT_OUTPUT_MANIFEST,
    ban_e2_preds_path: Optional[Path] = DEFAULT_BAN_E2_PREDS,
    book_split_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Scan Dataset/, audit quality, validate alignment, and freeze data/manifest.jsonl."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    split_map = book_split_map or DEFAULT_BOOK_SPLIT
    ocr_by_sid = load_ocr_cache(ocr_cache_path)

    records: List[Dict[str, Any]] = []
    seen_sids: set = set()
    missing_pngs: List[str] = []

    for book_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        book = book_dir.name
        if book not in split_map:
            raise ValueError(f"Book '{book}' is missing from DEFAULT_BOOK_SPLIT!")
        doc_type = infer_doc_type(book)
        split = split_map[book]

        crop_dirs = sorted(d for d in book_dir.iterdir() if d.is_dir())
        png_by_name = {
            png.name: png for cd in crop_dirs for png in sorted(cd.glob("*.png"))
        }

        for jf in sorted(book_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                rec_id = str(obj.get("id") or "")
                page_text = unicodedata.normalize("NFC", str(obj.get("text_in_image") or "")).strip()
                page_caption_short = str(obj.get("caption_short") or "").strip()
                meta = obj.get("metadata") or {}

                for fig in obj.get("figure_detail") or []:
                    raw_p = str(fig.get("path") or "").replace("\\", "/")
                    fname = Path(raw_p).name
                    png_path = png_by_name.get(fname)
                    if png_path is None:
                        missing_pngs.append(f"{book}/{raw_p}")
                        continue

                    rel_path = png_path.relative_to(PROJECT_ROOT).as_posix()
                    sid = make_sample_id(book, rel_path)
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)

                    with Image.open(png_path) as im:
                        width, height = im.size
                    file_size_bytes = png_path.stat().st_size

                    raw_caption = str(fig.get("caption") or "").strip()
                    degen_flag, degen_reason = is_degenerate_caption(raw_caption)
                    clean_cap = clean_caption_text(raw_caption)
                    rep_raw = round(compute_4gram_repetition(raw_caption), 4)
                    rep_clean = round(compute_4gram_repetition(clean_cap), 4)
                    has_md = detect_markdown(raw_caption)
                    has_preamble = detect_ai_preamble(raw_caption)
                    anachronisms = detect_historical_anachronisms(book, raw_caption)

                    ocr_entry = ocr_by_sid.get(sid, {})
                    ocr_text = str(ocr_entry.get("ocr_text") or "").strip()
                    ocr_conf = float(ocr_entry.get("confidence") or 0.0)
                    has_text = bool(ocr_entry.get("has_text", bool(ocr_text)))

                    records.append(
                        {
                            # Core fields aligned 1-to-1 with modules/ban/data_utils.py
                            "sample_id": sid,
                            "record_id": rec_id,
                            "book": book,
                            "doc_type": doc_type,
                            "collection": str(meta.get("Collection") or doc_type),
                            "title": str(meta.get("Title") or book),
                            "split": split,
                            "image_path": rel_path,
                            "caption_raw": raw_caption,
                            "caption_clean": clean_cap,
                            "raw_word_count": len(raw_caption.split()),
                            "clean_word_count": len(clean_cap.split()),
                            "is_degenerate": degen_flag,
                            "degenerate_reason": degen_reason,
                            "ocr_text": ocr_text,
                            "ocr_confidence": round(ocr_conf, 4),
                            "has_text": has_text,
                            "page_text_in_image": page_text,
                            "page_caption_short": page_caption_short,
                            # Track A quality audit metadata
                            "width": width,
                            "height": height,
                            "file_size_bytes": file_size_bytes,
                            "rep_4gram_raw": rep_raw,
                            "rep_4gram_clean": rep_clean,
                            "has_markdown": has_md,
                            "has_ai_preamble": has_preamble,
                            "anachronism_flags": anachronisms,
                        }
                    )

    # Strict validation checks before freezing manifest
    assert not missing_pngs, f"Missing PNG files referenced in JSONL: {missing_pngs[:5]}"
    assert len(records) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} records, got {len(records)}"
    assert len({r["sample_id"] for r in records}) == len(records), "Duplicate sample_ids found!"

    for r in records:
        full_path = PROJECT_ROOT / r["image_path"]
        assert full_path.exists(), f"Image path does not exist: {full_path}"

    leak_ok, leaks = verify_no_book_leakage(records)
    assert leak_ok, f"Book leakage detected across splits: {leaks}"

    split_counts = {sp: sum(1 for r in records if r["split"] == sp) for sp in ("train", "val", "test")}
    assert split_counts == EXPECTED_SPLIT_COUNTS, f"Expected {EXPECTED_SPLIT_COUNTS}, got {split_counts}"

    has_text_count = sum(1 for r in records if r["has_text"])
    assert has_text_count == EXPECTED_HAS_TEXT, f"Expected {EXPECTED_HAS_TEXT} OCR matches, got {has_text_count}"

    # Verify exact test sample_id sequence against Bản's committed E2 predictions
    test_sids = [r["sample_id"] for r in records if r["split"] == "test"]
    ban_match_status = "skipped (preds_e2_ban.json not found)"
    if ban_e2_preds_path is not None and ban_e2_preds_path.exists():
        e2_preds = json.loads(ban_e2_preds_path.read_text(encoding="utf-8"))
        e2_sids = [str(p["sample_id"]) for p in e2_preds]
        assert test_sids == e2_sids, (
            f"Test sample_id mismatch vs {ban_e2_preds_path.name}: "
            f"manifest={len(test_sids)}, e2={len(e2_sids)}, "
            f"same_set={set(test_sids) == set(e2_sids)}"
        )
        ban_match_status = f"EXACT ORDER & SET MATCH ({len(test_sids)}/{len(e2_sids)})"

    # Write frozen manifest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] Frozen manifest written: {output_path}")
    print(f"     Total records : {len(records)} (all image paths verified)")
    print(f"     Split counts  : {split_counts} (0 book leakage)")
    print(f"     OCR matches   : {has_text_count}/{len(records)} ({has_text_count/len(records)*100:.2f}%)")
    print(f"     Degenerate    : {sum(1 for r in records if r['is_degenerate'])}")
    print(f"     Markdown      : {sum(1 for r in records if r['has_markdown'])}")
    print(f"     AI Preamble   : {sum(1 for r in records if r['has_ai_preamble'])}")
    print(f"     Anachronisms  : {sum(1 for r in records if r['anachronism_flags'])}")
    print(f"     E2 Test parity: {ban_match_status}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & freeze shared data/manifest.jsonl (Track A — Đạt).")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--ban-e2-preds", type=Path, default=DEFAULT_BAN_E2_PREDS)
    args = parser.parse_args()

    build_manifest(
        dataset_dir=args.dataset_dir,
        ocr_cache_path=args.ocr_cache,
        output_path=args.output,
        ban_e2_preds_path=args.ban_e2_preds,
    )


if __name__ == "__main__":
    main()
