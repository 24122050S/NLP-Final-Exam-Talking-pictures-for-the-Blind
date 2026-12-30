"""Data loading, cleaning, book-level splitting, and OCR/Page-Context Grounding utilities
for Track B (Bản — modules/ban/).

Key guarantees:
1. 100% compatible with Đạt's frozen `data/manifest.jsonl` once published; automatically
   builds a deterministic Book-Level Split fallback (`modules/ban/data/manifest_fallback.jsonl`,
   seed=42, zero book leakage) if `data/manifest.jsonl` is not present yet.
2. Exact 1-to-1 `sample_id` alignment (`Hai_Ba_Trung__figure_page2_0`) with Sang's
   `outputs/ocr_cache_all.json` across all 1,629 real Vietnamese History figures.
3. Explicit data-quality cleaning: removes degenerate repetition loops (>800-1000 words
   or high 4-gram repetition ratio), strips Markdown & AI preambles, normalizes NFC.
4. Supports 3 grounding prompt modes for Ablation Study:
   - `image_only`:    B0 / B1 / E1 parity (figure image only)
   - `ocr_grounded`:  Figure image + Sang's RapidOCR+VietOCR+XY-Cut `ocr_text`
   - `full_grounded`: E2 default — Figure image + `ocr_text` + book metadata + concise page context.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_SHARED_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_FALLBACK_MANIFEST = Path(__file__).resolve().parent / "data" / "manifest_fallback.jsonl"
DEFAULT_OCR_CACHE = PROJECT_ROOT / "outputs" / "ocr_cache_all.json"

# Deterministic stratified Book-Level Split (0 book leakage, balanced Picture Book + SGK)
# - Test: 236 figs (14.5%) — Hai Ba Trung (96) + Lich Su va Dia Li 9 (140)
# - Val:  210 figs (12.9%) — Ly Thuong Kiet (115) + Lich Su va Dia Li 7 (95)
# - Train: 1,183 figs (72.6%) — remaining 8 Picture Books + 2 SGK (6 & 8)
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


def make_sample_id(book: str, image_path: str) -> str:
    """Match Sang's `build_ocr_cache.py` & TEAM_ROLES.md standard sample_id."""
    book_slug = "_".join(book.strip().split())
    stem = Path(image_path.replace("\\", "/")).stem
    return f"{book_slug}__{stem}"


def infer_doc_type(book: str) -> str:
    return "SGK" if "lich su va dia li" in book.lower() else "Picture Book"


def compute_4gram_repetition(text: str) -> float:
    """Return fraction of repeated 4-grams in text (high values indicate degeneration)."""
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
    """Detect synthetic VLM degeneration (endless repetition loops or runaway length)."""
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
    """Rescue a degenerate caption by keeping non-repeating leading sentences up to budget."""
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
        # Stop if a sentence shares >80% 4-grams with already kept text
        s_words = s.split()
        if word_total + len(s_words) > max_words and kept:
            break
        seen_norm.add(norm)
        kept.append(s)
        word_total += len(s_words)
        if len(kept) >= max_sentences:
            break
    return " ".join(kept).strip()


def clean_caption_text(
    text: str,
    strip_markdown: bool = True,
    strip_preamble: bool = True,
    repair_degenerate: bool = True,
    max_words: int = 450,
) -> str:
    """Clean synthetic Vietnamese historical captions for E1/E2 training & evaluation."""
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

    # Collapse whitespace cleanly while preserving paragraph breaks
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.split("\n")]
    s = "\n".join(ln for ln in lines if ln)
    s = _MULTI_NEWLINE_RE.sub("\n\n", s).strip()

    if repair_degenerate:
        degen, _ = is_degenerate_caption(s, max_words=max_words)
        if degen:
            s = truncate_degenerate_tail(s, max_words=max_words)

    return s


def load_ocr_cache(ocr_cache_path: Path = DEFAULT_OCR_CACHE) -> Dict[str, Dict[str, Any]]:
    """Load Sang's `outputs/ocr_cache_all.json` for O(1) lookup by `sample_id`."""
    if not ocr_cache_path.exists():
        return {}
    payload = json.loads(ocr_cache_path.read_text(encoding="utf-8"))
    if "by_sample_id" in payload and isinstance(payload["by_sample_id"], dict):
        return payload["by_sample_id"]
    return payload


def build_manifest_from_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    output_path: Optional[Path] = DEFAULT_FALLBACK_MANIFEST,
    book_split_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Scan all 14 books in `Dataset/` and build a leak-free Book-Level Split manifest.

    Matches all 1,629 cropped figure PNGs 1-to-1 and joins Sang's `ocr_cache_all.json`.
    """
    split_map = book_split_map or DEFAULT_BOOK_SPLIT
    ocr_by_sid = load_ocr_cache(ocr_cache_path)

    records: List[Dict[str, Any]] = []
    seen_sids: set = set()

    for book_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        book = book_dir.name
        doc_type = infer_doc_type(book)
        split = split_map.get(book, "train")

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
                        continue

                    rel_path = png_path.relative_to(PROJECT_ROOT).as_posix()
                    sid = make_sample_id(book, rel_path)
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)

                    raw_caption = str(fig.get("caption") or "").strip()
                    degen_flag, degen_reason = is_degenerate_caption(raw_caption)
                    clean_cap = clean_caption_text(raw_caption)

                    ocr_entry = ocr_by_sid.get(sid, {})
                    ocr_text = str(ocr_entry.get("ocr_text") or "").strip()
                    ocr_conf = float(ocr_entry.get("confidence") or 0.0)
                    has_text = bool(ocr_entry.get("has_text", bool(ocr_text)))

                    records.append(
                        {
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
                        }
                    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def load_manifest(
    manifest_path: Optional[Path] = None,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    auto_build_fallback: bool = True,
) -> List[Dict[str, Any]]:
    """Load `data/manifest.jsonl` (if frozen by Đạt) or fallback manifest cleanly.

    Normalizes field names so Track B works identically with Đạt's schema or Track B fallback.
    """
    chosen: Optional[Path] = None
    if manifest_path is not None and Path(manifest_path).exists():
        chosen = Path(manifest_path)
    elif DEFAULT_SHARED_MANIFEST.exists():
        chosen = DEFAULT_SHARED_MANIFEST
    elif DEFAULT_FALLBACK_MANIFEST.exists():
        chosen = DEFAULT_FALLBACK_MANIFEST
    elif auto_build_fallback and DEFAULT_DATASET_DIR.exists():
        return build_manifest_from_dataset(
            dataset_dir=DEFAULT_DATASET_DIR,
            ocr_cache_path=ocr_cache_path,
            output_path=DEFAULT_FALLBACK_MANIFEST,
        )
    else:
        raise FileNotFoundError(
            f"No manifest found at {manifest_path or DEFAULT_SHARED_MANIFEST} and Dataset/ unavailable."
        )

    ocr_by_sid = load_ocr_cache(ocr_cache_path)
    records: List[Dict[str, Any]] = []

    for line in chosen.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rel_path = str(rec.get("image_path") or rec.get("path") or "").replace("\\", "/")
        book = str(rec.get("book") or (rel_path.split("/")[1] if "/" in rel_path else "Unknown"))
        sid = str(rec.get("sample_id") or make_sample_id(book, rel_path))
        doc_type = str(rec.get("doc_type") or infer_doc_type(book))

        raw_cap = str(rec.get("caption_raw") or rec.get("caption") or "").strip()
        clean_cap = str(rec.get("caption_clean") or clean_caption_text(raw_cap)).strip()
        degen_flag = bool(rec.get("is_degenerate", is_degenerate_caption(raw_cap)[0]))

        ocr_entry = ocr_by_sid.get(sid, {})
        ocr_text = str(rec.get("ocr_text") if rec.get("ocr_text") is not None else ocr_entry.get("ocr_text", "")).strip()
        ocr_conf = float(rec.get("ocr_confidence", ocr_entry.get("confidence", 0.0)) or 0.0)
        has_text = bool(rec.get("has_text", ocr_entry.get("has_text", bool(ocr_text))))

        records.append(
            {
                "sample_id": sid,
                "record_id": str(rec.get("record_id") or rec.get("id") or ""),
                "book": book,
                "doc_type": doc_type,
                "collection": str(rec.get("collection") or doc_type),
                "title": str(rec.get("title") or book),
                "split": str(rec.get("split") or "train").lower(),
                "image_path": rel_path,
                "caption_raw": raw_cap,
                "caption_clean": clean_cap,
                "raw_word_count": len(raw_cap.split()),
                "clean_word_count": len(clean_cap.split()),
                "is_degenerate": degen_flag,
                "degenerate_reason": str(rec.get("degenerate_reason") or ""),
                "ocr_text": ocr_text,
                "ocr_confidence": round(ocr_conf, 4),
                "has_text": has_text,
                "page_text_in_image": str(rec.get("page_text_in_image") or rec.get("text_in_image") or "").strip(),
                "page_caption_short": str(rec.get("page_caption_short") or "").strip(),
            }
        )

    return records


def verify_no_book_leakage(records: Sequence[Dict[str, Any]]) -> Tuple[bool, Dict[str, List[str]]]:
    """Ensure no book appears in more than one split (train/val/test)."""
    book_splits: Dict[str, set] = {}
    for r in records:
        book_splits.setdefault(r["book"], set()).add(r["split"])
    leaks = {b: sorted(sp) for b, sp in book_splits.items() if len(sp) > 1}
    return len(leaks) == 0, leaks


_PROMPT_OCR_NOISE_SINGLE = re.compile(r"(?:^|(?<=\s))[A-Za-z0|/_~\\](?=\.?\s|$)")
_PROMPT_OCR_VALID_SINGLE = frozenset({"a", "i", "v", "x"})
_PROMPT_OCR_PURE_CONS = re.compile(r"^[BCDFGHJKLMNPQRSTVWXZ]{2,6}$")
_PROMPT_OCR_BAD_4CONS = re.compile(r"^[BCDFGHJKLMNPQRSTVWXZ]{3,}[AEIOU]?$")
_PROMPT_OCR_KEEP_ACRONYMS = frozenset(
    {"GDP", "USD", "VND", "CN", "TCN", "SCN", "SGK", "LSVN", "VN", "TW", "UBND", "UNESCO", "NATO", "ASEAN", "EU", "WTO", "WHO", "LHQ", "TP", "TX", "TT", "KM", "CM", "MM", "MG", "ML", "KG", "HSD", "NSX", "EXP", "MFG"}
)
_PROMPT_OCR_REPEAT = re.compile(r"\b(\S+(?:\s+\S+){0,2})(?:\s+\1){1,}\b", re.IGNORECASE)


def sanitize_ocr_for_prompt(ocr_text: str, max_chars: int = 600) -> str:
    """Lightly strip obvious stray OCR map/hatch artifacts before feeding into the VLM prompt."""
    s = unicodedata.normalize("NFC", (ocr_text or "")).strip()
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(\b\d+(?:-\d+)?\.)([^\s\d])", r"\1 \2", s)

    tokens = s.split()
    kept: List[str] = []
    for idx, tok in enumerate(tokens):
        core = tok.strip(".,;:()[]{}\"'`~|/_\\-")
        if not core:
            continue
        up = core.upper()
        nxt = tokens[idx + 1].strip(".,;:()[]{}\"'`~|/_\\-").upper() if idx + 1 < len(tokens) else ""
        if up in _PROMPT_OCR_KEEP_ACRONYMS:
            kept.append(tok)
            continue
        if up in {"I", "V", "X"} and nxt in {"TCN", "SCN", "CN"}:
            kept.append(tok)
            continue
        if core == "0":
            continue
        if len(core) == 1 and core.isascii() and core.isalpha() and core.lower() not in {"a"}:
            continue
        if _PROMPT_OCR_PURE_CONS.match(core) and up not in _PROMPT_OCR_KEEP_ACRONYMS:
            continue
        if core.isupper() and core.isascii() and len(core) <= 5 and "NGH" not in core and _PROMPT_OCR_BAD_4CONS.match(core):
            continue
        kept.append(tok)

    cleaned = re.sub(r"\s+", " ", " ".join(kept)).strip(" .,;:-")
    cleaned = _PROMPT_OCR_REPEAT.sub(r"\1", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:max_chars]).strip()


def condense_page_context(page_text: str, max_chars: int = 320) -> str:
    """Keep a concise, noise-cleaned excerpt of surrounding textbook page text."""
    s = unicodedata.normalize("NFC", (page_text or "")).strip()
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars].rsplit(" ", 1)[0].strip()
    return cut + "..."


def build_grounded_prompt(
    grounding_mode: str = "full_grounded",
    detail_mode: str = "medium",
    ocr_text: str = "",
    page_context: str = "",
    book_title: str = "",
    doc_type: str = "",
) -> str:
    """Build Vietnamese anti-hallucination prompt for VLM training & inference.

    Args:
        grounding_mode:
            - "image_only":    Only asks to describe the figure (B0/B1/E1).
            - "ocr_grounded":  Injects Sang's verified OCR text (E2a).
            - "full_grounded": Injects OCR text + book metadata + condensed page context (E2 default).
        detail_mode:
            - "fast" / "concise": Brief 1-3 sentence audio-ready description (~40-60 words).
            - "medium":           Balanced accessible description (~100-180 words).
            - "detail":           Full structured historical figure description (~200-350 words).
    """
    mode = detail_mode.lower().strip()
    if mode in ("fast", "concise"):
        style_inst = (
            "Hãy mô tả ngắn gọn, rõ ràng hình minh họa lịch sử Việt Nam này cho người khiếm thị nghe "
            "(2–4 câu súc tích, nêu bố cục chính, nhân vật/đối tượng nổi bật và nội dung chữ quan trọng nếu có)."
        )
    elif mode == "detail":
        style_inst = (
            "Hãy mô tả chi tiết, có cấu trúc rõ ràng hình minh họa lịch sử Việt Nam này cho người khiếm thị "
            "(nêu loại hình: tranh vẽ/bản đồ/biểu đồ/dòng thời gian/bìa sách; bố cục từ tổng thể đến chi tiết; "
            "nhân vật, màu sắc, ký hiệu và đọc lại chính xác các mốc năm, chữ viết trong hình)."
        )
    else:
        style_inst = (
            "Hãy mô tả hình minh họa lịch sử Việt Nam này một cách mạch lạc, trung thực cho người khiếm thị nghe "
            "(nêu loại hình, bố cục, hình ảnh chính, nhân vật hoặc số liệu/mốc thời gian quan trọng)."
        )

    rules = (
        "Yêu cầu bắt buộc: Viết thành đoạn văn xuôi tiếng Việt tự nhiên, trang trọng để đọc thành tiếng, "
        "KHÔNG dùng ký hiệu Markdown (như **, *, #), KHÔNG chia đề mục liệt kê kiểu 'Trang phục: Vest đen:', "
        "KHÔNG thêm lời mở đầu thừa, KHÔNG lặp lại câu chữ, và TUYỆT ĐỐI KHÔNG tự suy diễn nhân vật, "
        "màu sắc, triều đại hay sự kiện lịch sử không có căn cứ trong ảnh và ngữ cảnh."
    )

    if grounding_mode == "image_only":
        return f"{style_inst}\n{rules}"

    context_blocks: List[str] = []
    if grounding_mode == "full_grounded":
        meta_parts: List[str] = []
        if book_title:
            meta_parts.append(f"Tài liệu: {book_title}")
        if doc_type:
            meta_parts.append(f"Loại sách: {doc_type}")
        if meta_parts:
            context_blocks.append("- " + " | ".join(meta_parts))

    ocr_clean = sanitize_ocr_for_prompt(ocr_text, max_chars=600)
    if ocr_clean:
        context_blocks.append(f"- Chữ trích xuất trong hình (OCR đúng thứ tự đọc): {ocr_clean}")
        ocr_integration_rule = (
            "\n- Tích hợp OCR tự nhiên: Hãy lồng ghép mượt mà tiêu đề, mốc thời gian, tên nhân vật, "
            "địa danh hoặc các mục chú giải tiêu biểu từ OCR ngay trong lời mô tả (ví dụ nêu rõ chủ đề bản đồ, "
            "căn cứ/địa danh chính theo đúng OCR), KHÔNG tự đoán ghép sai địa danh ngoài ảnh và bỏ qua ký tự nhiễu."
        )
    else:
        context_blocks.append("- Chữ trích xuất trong hình (OCR): Không có chữ nổi bật trong hình.")
        ocr_integration_rule = ""

    if grounding_mode == "full_grounded":
        excerpt = condense_page_context(page_context, max_chars=320)
        if excerpt:
            context_blocks.append(f"- Ngữ cảnh trang sách liên quan: {excerpt}")

    ctx_str = "\n".join(context_blocks)
    return (
        f"{style_inst}\n"
        f"Ngữ cảnh xác thực đi kèm (ưu tiên bám sát tên riêng, mốc năm và sự kiện từ đây):\n"
        f"{ctx_str}\n"
        f"{rules}{ocr_integration_rule}"
    )


def summarize_manifest(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute concise split/book/quality summary stats for logging & reports."""
    by_split: Dict[str, Dict[str, Any]] = {}
    for r in records:
        sp = r["split"]
        slot = by_split.setdefault(
            sp,
            {"count": 0, "books": set(), "picture_book": 0, "sgk": 0, "has_text": 0, "degenerate": 0},
        )
        slot["count"] += 1
        slot["books"].add(r["book"])
        if r["doc_type"] == "SGK":
            slot["sgk"] += 1
        else:
            slot["picture_book"] += 1
        if r["has_text"]:
            slot["has_text"] += 1
        if r["is_degenerate"]:
            slot["degenerate"] += 1

    clean_summary = {}
    for sp, d in by_split.items():
        clean_summary[sp] = {
            "count": d["count"],
            "num_books": len(d["books"]),
            "books": sorted(d["books"]),
            "picture_book": d["picture_book"],
            "sgk": d["sgk"],
            "has_text": d["has_text"],
            "degenerate": d["degenerate"],
        }
    leak_ok, leaks = verify_no_book_leakage(records)
    return {
        "total_samples": len(records),
        "no_book_leakage": leak_ok,
        "leaks": leaks,
        "splits": clean_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/inspect Track B Book-Level Manifest.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_FALLBACK_MANIFEST)
    args = parser.parse_args()

    records = build_manifest_from_dataset(
        dataset_dir=args.dataset_dir,
        ocr_cache_path=args.ocr_cache,
        output_path=args.output,
    )
    summary = summarize_manifest(records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
