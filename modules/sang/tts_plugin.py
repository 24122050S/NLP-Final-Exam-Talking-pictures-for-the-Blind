"""Plugin 2 (Sang): Assistive Narration Formatter & Edge-TTS Engine.

Implements TEAM_ROLES.md contract:
    format_and_speak(
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput],
        lang: str,
        speech_rate: float,
    ) -> SpeechOutput

Features:
- Smart narration fusion: merges caption, OCR text, and spatial safety hints
  without redundant repetition.
- Uncertainty safety phrasing when caption_out.is_uncertain is True.
- Edge-TTS streaming directly in RAM (no temp files written to disk) -> MP3 base64.
- Safe async execution inside both standard Python scripts and active event loops
  (Google Colab / Jupyter / FastAPI).
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import concurrent.futures
import logging
import re
import time
import unicodedata
from typing import Any, Callable, Dict, Optional, Set, Tuple

from shared.interfaces import CaptionOutput, OCRSafetyOutput, SpeechOutput

logger = logging.getLogger(__name__)

DEFAULT_VOICES = {
    "vi": "vi-VN-HoaiMyNeural",
    "vi_male": "vi-VN-NamMinhNeural",
    "en": "en-US-JennyNeural",
    "en_male": "en-US-GuyNeural",
}

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")
_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)
_EN_MARKER_WORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "on", "in", "at", "of",
        "with", "from", "near", "next", "holding", "sitting", "standing",
        "table", "bottle", "hand", "person", "man", "woman", "white", "black",
        "front", "there", "this", "that", "box", "cup", "phone", "car", "street",
    }
)
_TRANSLATION_CACHE: "OrderedDict[str, str]" = OrderedDict()
_TRANSLATION_CACHE_MAX = 256


def looks_like_english(text: str) -> bool:
    """Heuristically detect English captions so we never mis-translate Vietnamese text."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _VI_DIACRITIC_RE.search(cleaned):
        return False
    words = [w.lower() for w in _PUNCT_RE.sub(" ", cleaned).split() if w]
    if len(words) < 2:
        return False
    en_hits = sum(1 for w in words if w in _EN_MARKER_WORDS)
    return en_hits >= 2 or (len(words) >= 3 and en_hits / float(len(words)) >= 0.25)


_OFFLINE_MT_SINGLETON: Any = None
_OFFLINE_MT_FAILED: bool = False


class OfflineEnViTranslator:
    """Offline neural EN->VI translator backed by Helsinki-NLP/opus-mt-en-vi (~290MB)."""

    def __init__(
        self,
        model_name: str = "Helsinki-NLP/opus-mt-en-vi",
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        if device == "auto":
            try:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        else:
            self.device = device
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        if self.device == "cuda":
            self._model = self._model.to("cuda")
        self._model.eval()

    def translate(self, text: str) -> str:
        self._load()
        import torch

        src = _ensure_period(text)
        inputs = self._tokenizer(src, return_tensors="pt", truncation=True, max_length=128)
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=96,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.25,
                early_stopping=True,
            )
        decoded = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Strip subtitle music-note artifacts occasionally emitted by OpenSubtitles-trained MarianMT
        decoded = re.sub(r"[♪♫]+", " ", decoded)
        return _MULTI_SPACE_RE.sub(" ", decoded).strip()


def _translate_offline_mt(text: str) -> Optional[str]:
    global _OFFLINE_MT_SINGLETON, _OFFLINE_MT_FAILED
    if _OFFLINE_MT_FAILED:
        return None
    try:
        if _OFFLINE_MT_SINGLETON is None:
            _OFFLINE_MT_SINGLETON = OfflineEnViTranslator()
        translated = _OFFLINE_MT_SINGLETON.translate(text)
        return translated if translated else None
    except Exception as exc:
        logger.warning("Offline opus-mt-en-vi translator unavailable: %s", exc)
        _OFFLINE_MT_FAILED = True
        return None


def _translate_online_fallback(text: str) -> Optional[str]:
    """Try MyMemoryTranslator first (less rate-limited on Colab), then GoogleTranslator."""
    try:
        from deep_translator import MyMemoryTranslator

        res = MyMemoryTranslator(source="en-US", target="vi-VN").translate(text)
        if res and res.strip() and "MYMEMORY WARNING" not in res.upper():
            return res.strip()
    except Exception as exc:
        logger.debug("MyMemoryTranslator failed: %s", exc)

    try:
        from deep_translator import GoogleTranslator

        res = GoogleTranslator(source="en", target="vi").translate(text)
        if res and res.strip():
            return res.strip()
    except Exception as exc:
        logger.debug("GoogleTranslator failed: %s", exc)
    return None


def translate_en_to_vi(text: str, mode: str = "auto") -> str:
    """Multi-tier EN->VI translator with LRU cache (offline opus-mt-en-vi + online fallback)."""
    cleaned = _MULTI_SPACE_RE.sub(" ", (text or "")).strip()
    if not cleaned:
        return ""
    if cleaned in _TRANSLATION_CACHE:
        _TRANSLATION_CACHE.move_to_end(cleaned)
        return _TRANSLATION_CACHE[cleaned]

    translated: Optional[str] = None
    m = mode.lower().strip()
    if m == "offline":
        translated = _translate_offline_mt(cleaned)
    elif m == "online":
        translated = _translate_online_fallback(cleaned)
    else:
        # "auto": reuse loaded offline model first (fast & zero rate-limit);
        # otherwise try online (0 VRAM), and automatically fall back to offline neural MT.
        if _OFFLINE_MT_SINGLETON is not None and not _OFFLINE_MT_FAILED:
            translated = _translate_offline_mt(cleaned)
        if not translated:
            translated = _translate_online_fallback(cleaned)
        if not translated:
            translated = _translate_offline_mt(cleaned)

    if translated:
        result = _MULTI_SPACE_RE.sub(" ", translated).strip()
        _TRANSLATION_CACHE[cleaned] = result
        if len(_TRANSLATION_CACHE) > _TRANSLATION_CACHE_MAX:
            _TRANSLATION_CACHE.popitem(last=False)
        return result

    logger.warning("All EN->VI translation backends unavailable; keeping original text.")
    return cleaned


_MD_PREAMBLE_RE = re.compile(
    r"^\s*(?:(?:dưới\s+)?đây là\s+)?(?:bản\s+)?mô tả(?:\s+chi tiết)?(?:\s+về)?(?:\s+hình ảnh|\s+bức tranh|\s+trang tài liệu)?\s*[:：-]\s*",
    re.IGNORECASE,
)
_MD_MID_PREAMBLE_RE = re.compile(
    r"(?:^|(?<=[\.\!\?\n]))\s*(?:dưới\s+đây\s+là|sau\s+đây\s+là)\s+[^:\n]{3,90}[:：]\s*",
    re.IGNORECASE,
)
_MD_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(?:\d+[\.\)]\s*)?"
    r"(?:mô tả\s+tổng\s+quan|tổng\s+quan|bối\s+cảnh[^:\n]{0,70}|đối\s+tượng\s+chính|chi\s+tiết[^:\n]{0,40}|kết\s+luận|tóm\s+tắt)"
    r"\s*[:：]?\s*(?:\*\*|__)?\s*$",
    re.IGNORECASE,
)
_MD_INLINE_LABEL_RE = re.compile(
    r"(?:\*\*|__)\s*(?:\d+[\.\)]\s*)?"
    r"(?:mô tả\s+tổng\s+quan|tổng\s+quan|đối\s+tượng\s+chính|bối\s+cảnh)\s*[:：]\s*(?:\*\*|__)",
    re.IGNORECASE,
)
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[\.\)])\s+")
_ROMAN_CONTEXT_RE = re.compile(
    r"\b(thế\s+k[ỉỷ]|tk\.?|chương|phần|tập|giai\s+đoạn|thời\s+k[ìỳ]|k[ìỳ]|đợt)\s+"
    r"([IVX]{1,6})(?:\s*[-–—]\s*([IVX]{1,6}))?\b",
    re.IGNORECASE,
)
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
_DETAIL_MODE_BUDGETS: Dict[str, Tuple[int, int]] = {
    "concise": (22, 38),
    "fast": (22, 38),       # ROADMAP.md FastAPI alias (mode=fast)
    "ocr": (35, 90),        # ROADMAP.md FastAPI alias (mode=ocr — generous OCR reading budget)
    "medium": (65, 90),
    "history_short": (65, 90),
    "detailed": (180, 220),
    "detail": (180, 220),   # ROADMAP.md FastAPI alias (mode=detail)
    "book": (180, 220),
}


def _roman_to_int(roman: str) -> Optional[int]:
    s = (roman or "").upper().strip()
    if not s or any(ch not in _ROMAN_VALUES for ch in s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 39 else None


def clean_markdown_for_speech(text: str) -> str:
    """Strip LLM preambles, Markdown headings/bullets/bold markers for clean Vietnamese TTS."""
    if not text:
        return ""
    raw = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    raw = _MD_PREAMBLE_RE.sub("", raw)
    raw = _MD_MID_PREAMBLE_RE.sub(" ", raw)
    raw = _MD_INLINE_LABEL_RE.sub("", raw)

    cleaned_lines = []
    for line in raw.split("\n"):
        s = line.strip()
        if not s:
            continue
        if _MD_SECTION_HEADING_RE.match(s):
            continue
        # Remove leading markdown heading hashes & bullet prefixes
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = _MD_BULLET_RE.sub("", s)
        # Remove bold/italic/code markdown wrappers
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"__(.+?)__", r"\1", s)
        s = re.sub(r"(?<!\w)\*([^*\n]+?)\*(?!\w)", r"\1", s)
        s = s.replace("`", "").replace("**", "").strip()
        if not s:
            continue
        if s[-1] not in ".!?:;":
            s = f"{s}."
        cleaned_lines.append(s)

    joined = " ".join(cleaned_lines)
    # Clean stray repeated punctuation like ":." or ".."
    joined = re.sub(r"([:;])\.", r"\1", joined)
    joined = re.sub(r"\.{2,}", ".", joined)
    return _MULTI_SPACE_RE.sub(" ", joined).strip()


def _truncate_words(text: str, max_words: int, prefer_sentence_boundary: bool = True) -> str:
    """Trim text cleanly at a sentence boundary (when possible) or word boundary within max_words."""
    cleaned = _MULTI_SPACE_RE.sub(" ", (text or "")).strip()
    if max_words <= 0 or not cleaned:
        return cleaned
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned

    if prefer_sentence_boundary:
        min_keep = max(8, int(max_words * 0.55))
        for idx in range(max_words - 1, min_keep - 1, -1):
            if words[idx].endswith((".", "!", "?")):
                return " ".join(words[: idx + 1]).strip()

    return " ".join(words[:max_words]).rstrip(",;:")


def _normalize_tokens(text: str) -> Set[str]:
    """Normalize text into lowercase accent-folded word tokens for overlap checks."""
    if not text:
        return set()
    decomposed = unicodedata.normalize("NFD", text.lower())
    no_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    no_punct = _PUNCT_RE.sub(" ", no_accents)
    return {tok for tok in no_punct.split() if len(tok) > 1}


def _overlap_ratio(candidate: str, reference: str) -> float:
    """Return fraction of candidate tokens already covered by reference."""
    cand_tokens = _normalize_tokens(candidate)
    if not cand_tokens:
        return 1.0
    ref_tokens = _normalize_tokens(reference)
    if not ref_tokens:
        return 0.0
    return len(cand_tokens & ref_tokens) / float(len(cand_tokens))


def _ensure_period(text: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?":
        return f"{cleaned}."
    return cleaned


_OCR_KNOWN_ACRONYMS = frozenset(
    {
        "gdp", "usd", "vnd", "cn", "tcn", "scn", "sgk", "lsvn", "vn", "tw",
        "ubnd", "unesco", "nato", "asean", "eu", "wto", "who", "lhq", "lx",
        "tp", "tx", "tt", "km", "cm", "mm", "mg", "ml", "kg", "kcal",
        "hsd", "nsx", "exp", "mfg", "usb", "led", "tv", "ai", "vlm", "ocr",
    }
)
_OCR_VALID_SINGLE_TOKENS = frozenset({"ở", "à", "ô", "ý", "y", "a", "i", "v", "x"})
_OCR_ROMAN_TOKENS = frozenset({"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"})
_OCR_HAS_VOWEL_RE = re.compile(
    r"[aeiouyăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)
_OCR_PURE_CONSONANT_NOISE_RE = re.compile(r"^[BCDFGHJKLMNPQRSTVWXZ]{2,6}$")
_OCR_BAD_4_CONSONANT_RE = re.compile(r"^[BCDFGHJKLMNPQRSTVWXZ]{3,}[AEIOU]?$")
_OCR_STRAY_SINGLE_RE = re.compile(r"^[A-Za-z0|/_~\\\-]$")
_OCR_LEGEND_NUM_RE = re.compile(r"^\d+(?:\s*[-–—]\s*\d+)?[\.\)]\s*")
_OCR_CONSEC_REPEAT_RE = re.compile(r"\b(\S+(?:\s+\S+){0,2})(?:\s+\1){1,}\b", re.IGNORECASE)
_DETAIL_MODE_OCR_CHARS: Dict[str, int] = {
    "concise": 95,
    "fast": 95,
    "ocr": 260,
    "medium": 150,
    "history_short": 150,
    "detailed": 220,
    "detail": 220,
    "book": 220,
}


def _soften_vi_allcaps(token: str) -> str:
    """Convert ALL-CAPS Vietnamese words (with diacritics) to Title Case so Edge-TTS reads naturally."""
    if len(token) >= 2 and token.isupper() and _VI_DIACRITIC_RE.search(token):
        return token[0] + token[1:].lower()
    return token


def _is_low_signal_ocr(text: str) -> bool:
    """Reject tiny non-Vietnamese hatch-line false positives like 'SIS' or 'CONNI' without digits/acronyms."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if _VI_DIACRITIC_RE.search(cleaned) or any(ch.isdigit() for ch in cleaned):
        return False
    words = [w.strip(".,;:()[]{}\"'") for w in cleaned.split() if w.strip(".,;:()[]{}\"'")]
    if not words:
        return True
    if any(w.lower() in _OCR_KNOWN_ACRONYMS for w in words):
        return False
    # Single short ASCII all-caps token (<= 6 chars) with no digits/diacritics is almost always drawing noise
    if len(words) == 1 and len(words[0]) <= 6 and words[0].isupper():
        return True
    return False


def _clean_ocr_segment(seg: str, strip_legend_num: bool = True) -> str:
    """Clean isolated OCR noise tokens while preserving Vietnamese, English, Roman numerals, and acronyms."""
    s = _MULTI_SPACE_RE.sub(" ", (seg or "")).strip(" .,;:-–—|/_~")
    if not s:
        return ""
    if strip_legend_num:
        s = _OCR_LEGEND_NUM_RE.sub("", s).strip()
    if not s:
        return ""

    raw_tokens = s.split()
    kept = []
    for idx, raw_tok in enumerate(raw_tokens):
        core = raw_tok.strip(".,;:()[]{}\"'`~|/_\\-")
        if not core:
            continue
        low = core.lower()
        next_core = (
            raw_tokens[idx + 1].strip(".,;:()[]{}\"'`~|/_\\-").upper()
            if idx + 1 < len(raw_tokens)
            else ""
        )
        prev_core = (
            raw_tokens[idx - 1].strip(".,;:()[]{}\"'`~|/_\\-").lower()
            if idx > 0
            else ""
        )

        # Keep known acronyms verbatim (GDP, USD, TCN, SCN, CN, SGK, HSD...)
        if low in _OCR_KNOWN_ACRONYMS:
            kept.append(raw_tok.strip("|/_~"))
            continue

        # Keep Roman numerals when used with historical eras/chapters (e.g. X TCN, thế kỉ IX)
        if core.upper() in _OCR_ROMAN_TOKENS and (
            next_core in {"TCN", "SCN", "CN"}
            or prev_core in {"kỉ", "kỷ", "tk", "chương", "phần", "tập", "đợt", "kì", "kỳ"}
        ):
            kept.append(raw_tok.strip("|/_~"))
            continue

        # Keep numbers/years/units/dates except stray standalone '0'
        if core == "0":
            continue
        if any(ch.isdigit() for ch in core):
            kept.append(raw_tok.strip(".,;:|/_~"))
            continue

        # Drop isolated single ASCII noise letters ('F', 'R', 'O', 'D', 'K', 'T') unless valid Vietnamese/English word
        if _OCR_STRAY_SINGLE_RE.match(core):
            if low in {"ở", "à", "ô", "ý", "y"}:
                kept.append(raw_tok.strip("|/_~"))
            elif low == "a" and idx + 1 < len(raw_tokens) and not _VI_DIACRITIC_RE.search(s):
                kept.append(raw_tok.strip("|/_~"))
            continue

        # Drop pure consonant-only uppercase OCR artifacts ('TH', 'SP', 'BSM')
        if _OCR_PURE_CONSONANT_NOISE_RE.match(core):
            continue
        # Drop 4-char uppercase garble ending in 1 vowel like 'RSMA' (never affects real English words like SUPPLIED)
        if core.isupper() and core.isascii() and len(core) <= 5 and "NGH" not in core and _OCR_BAD_4_CONSONANT_RE.match(core):
            continue
        # Drop 2+ char pure ASCII gibberish with zero vowels
        if len(core) >= 2 and core.isalpha() and not _OCR_HAS_VOWEL_RE.search(core):
            continue

        kept.append(_soften_vi_allcaps(raw_tok.strip("|/_~")))

    # Soften ALL-CAPS Vietnamese multi-word phrases while preserving known acronyms (USD, GDP, TCN, SCN, CN...)
    if len(kept) >= 2 and _VI_DIACRITIC_RE.search(" ".join(kept)):
        softened = []
        for w in kept:
            w_core = w.strip(".,;:()[]{}\"'")
            if (
                len(w_core) >= 2
                and w_core.isupper()
                and w_core.lower() not in _OCR_KNOWN_ACRONYMS
                and w_core not in _OCR_ROMAN_TOKENS
            ):
                softened.append(w.replace(w_core, w_core[0] + w_core[1:].lower(), 1))
            else:
                softened.append(w)
        kept = softened

    cleaned = _MULTI_SPACE_RE.sub(" ", " ".join(kept)).strip(" .,;:-–—")
    # Collapse consecutive repeated labels from multi-column timelines (e.g. 'Khởi nghĩa Khởi nghĩa' -> 'Khởi nghĩa')
    cleaned = _OCR_CONSEC_REPEAT_RE.sub(r"\1", cleaned)
    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if len(alpha_chars) < 2:
        return ""
    return cleaned


def clean_ocr_for_speech(
    raw_ocr: str,
    max_chars: int = 120,
    max_words: int = 0,
    reference_caption: str = "",
    overlap_threshold: float = 0.75,
    is_vi: bool = True,
) -> str:
    """General-purpose OCR cleaner for speech: handles prose vs map/chart labels, strips noise, never cuts mid-clause."""
    text = _MULTI_SPACE_RE.sub(" ", (raw_ocr or "").replace("\r", "\n").replace("\n", ". ")).strip()
    if not text:
        return ""

    # Insert missing spaces after numbered legend markers like '1.Kiều' or '5-6.Đỗ'
    text = re.sub(r"(\b\d+(?:-\d+)?\.)([^\s\d])", r"\1 \2", text)
    raw_segments = re.split(r"(?:\s*[.;]\s+|\s+(?=\d+(?:-\d+)?\.\s+))", text)

    # Single clean short label (e.g. 'PARACETAMOL 500mg' or book title)
    if len(raw_segments) == 1:
        cleaned_single = _clean_ocr_segment(raw_segments[0])
        if not cleaned_single or _is_low_signal_ocr(cleaned_single):
            return ""
        if reference_caption and _overlap_ratio(cleaned_single, reference_caption) >= overlap_threshold:
            return ""
        if max_words > 0 and len(cleaned_single.split()) > max_words:
            return _truncate_words(cleaned_single, max_words, prefer_sentence_boundary=True)
        return _truncate_cleanly(cleaned_single, max_chars)

    # Multi-segment OCR: filter noise, deduplicate, and classify prose vs label/map list
    seen_norm: Set[str] = set()
    clean_segments = []
    for raw_seg in raw_segments:
        seg = _clean_ocr_segment(raw_seg)
        if not seg or _is_low_signal_ocr(seg):
            continue
        # Drop dangling truncated 1-2 word standalone era markers like bare 'TCN' / 'CN'
        if seg.upper() in {"TCN", "SCN", "CN"}:
            continue
        norm_key = " ".join(sorted(_normalize_tokens(seg)))
        if not norm_key or norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        if reference_caption and _overlap_ratio(seg, reference_caption) >= 0.85:
            continue
        clean_segments.append(seg)

    if not clean_segments:
        return ""

    # Detect prose/dialogue (longer complete sentences, avg >= 7 words) vs map/chart/timeline labels
    avg_seg_words = sum(len(s.split()) for s in clean_segments) / float(len(clean_segments))
    is_prose = avg_seg_words >= 7.0

    sep = ". " if is_prose else ", "
    suffix_more = "và một số chú thích khác" if is_vi else "and other labels"
    suffix_words = 0 if is_prose else len(suffix_more.split())
    suffix_chars = 0 if is_prose else (len(suffix_more) + 2)

    chosen = []
    cur_chars = 0
    cur_words = 0
    omitted = 0

    for idx, seg in enumerate(clean_segments):
        seg_words = len(seg.split())
        sep_chars = len(sep) if chosen else 0
        has_more_after = idx < len(clean_segments) - 1
        reserve_words = suffix_words if (has_more_after and max_words > 0) else 0
        reserve_chars = suffix_chars if (has_more_after and max_chars > 0) else 0

        fits_chars = max_chars <= 0 or (cur_chars + sep_chars + len(seg) + reserve_chars <= max_chars)
        fits_words = max_words <= 0 or (cur_words + seg_words + reserve_words <= max_words)

        if fits_chars and fits_words:
            chosen.append(seg)
            cur_chars += sep_chars + len(seg)
            cur_words += seg_words
        else:
            if not chosen:
                trimmed = seg
                if max_words > 0:
                    trimmed = _truncate_words(trimmed, max_words, prefer_sentence_boundary=True)
                if max_chars > 0:
                    trimmed = _truncate_cleanly(trimmed, max_chars)
                if trimmed:
                    chosen.append(trimmed)
                omitted = len(clean_segments) - 1
            else:
                omitted = len(clean_segments) - idx
            break

    if not chosen:
        return ""

    joined = sep.join(chosen)
    if not is_prose and omitted >= 2:
        last_seg = chosen[-1].lower()
        effective_suffix = (
            ("cùng một số chú thích khác" if " và " in last_seg else suffix_more)
            if is_vi
            else suffix_more
        )
        cand = f"{joined} {effective_suffix}"
        cand_ok_words = max_words <= 0 or len(cand.split()) <= max_words
        if cand_ok_words:
            joined = cand
    return joined


def _truncate_cleanly(text: str, max_chars: int) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", text).strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return cut if cut else cleaned[:max_chars].strip()


def _lowercase_leading_char(text: str) -> str:
    if not text:
        return ""
    # Preserve acronyms like "LED", "USB", "Paracetamol" (only lowercase first char if second is lowercase)
    if len(text) >= 2 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def format_rate_string(speech_rate: float) -> str:
    """Convert float multiplier (0.8..1.5) to Edge-TTS rate string ('-20%'..'+50%')."""
    clamped = max(0.5, min(2.0, float(speech_rate)))
    delta_pct = int(round((clamped - 1.0) * 100))
    return f"{delta_pct:+d}%"


_VI_UNIT_PATTERNS = (
    # Dates & expiry labels first so slashes are spoken naturally
    (re.compile(r"\bHSD\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"hạn sử dụng ngày \1 tháng \2 năm \3"),
    (re.compile(r"\bHSD\s*:?\s*(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"hạn sử dụng tháng \1 năm \2"),
    (re.compile(r"\bNSX\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"ngày sản xuất ngày \1 tháng \2 năm \3"),
    (re.compile(r"\bNSX\s*:?\s*(\d{1,2})/(\d{2,4})\b", re.IGNORECASE), r"ngày sản xuất tháng \1 năm \2"),
    (re.compile(r"\bHSD\b", re.IGNORECASE), "hạn sử dụng"),
    (re.compile(r"\bNSX\b", re.IGNORECASE), "ngày sản xuất"),
    (re.compile(r"\bEXP\b", re.IGNORECASE), "hạn sử dụng"),
    (re.compile(r"\bMFG\b", re.IGNORECASE), "ngày sản xuất"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), r"ngày \1 tháng \2 năm \3"),
    (re.compile(r"\b(\d{1,2})/(\d{4})\b"), r"tháng \1 năm \2"),
    # Vietnamese History & Geography textbook abbreviations & units
    (re.compile(r"\b(\d+)\s*TCN\b", re.IGNORECASE), r"\1 trước Công nguyên"),
    (re.compile(r"\bTCN\b"), "trước Công nguyên"),
    (re.compile(r"\b(\d+)\s*SCN\b", re.IGNORECASE), r"\1 sau Công nguyên"),
    (re.compile(r"\bSCN\b"), "sau Công nguyên"),
    (re.compile(r"\bSGK\b"), "sách giáo khoa"),
    (re.compile(r"\bLSVN\b"), "Lịch sử Việt Nam"),
    (re.compile(r"\b(\d{3,4})\s*[-–—]\s*(\d{3,4})\b"), r"\1 đến \2"),
    (re.compile(r"\b(1[0-2]|0?[1-9])\s*[–—-]\s*(1\d{3}|20\d{2})\b"), r"tháng \1 năm \2"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:km²|km2)\b", re.IGNORECASE), r"\1 ki-lô-mét vuông"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:m²|m2)\b", re.IGNORECASE), r"\1 mét vuông"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*km\b", re.IGNORECASE), r"\1 ki-lô-mét"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*cm\b", re.IGNORECASE), r"\1 xen-ti-mét"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mm\b", re.IGNORECASE), r"\1 mi-li-mét"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*°\s*C\b", re.IGNORECASE), r"\1 độ xê"),
    # Dosage & packaging units
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mcg\b", re.IGNORECASE), r"\1 mi-crô-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mg\b", re.IGNORECASE), r"\1 mi-li-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*ml\b", re.IGNORECASE), r"\1 mi-li-lít"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE), r"\1 ki-lô-gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*g\b", re.IGNORECASE), r"\1 gam"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*kcal\b", re.IGNORECASE), r"\1 ki-lô-ca-lo"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*%"), r"\1 phần trăm"),
    (re.compile(r"\b(\d+)\s*v/(lần|ngày)\b", re.IGNORECASE), r"\1 viên một \2"),
    (re.compile(r"/(lần|ngày|hộp|vỉ|gói)\b", re.IGNORECASE), r" một \1"),
)

_EN_UNIT_PATTERNS = (
    (re.compile(r"\bEXP\s*:?\s*", re.IGNORECASE), "expiration date "),
    (re.compile(r"\bMFG\s*:?\s*", re.IGNORECASE), "manufactured date "),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mcg\b", re.IGNORECASE), r"\1 micrograms"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*mg\b", re.IGNORECASE), r"\1 milligrams"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*ml\b", re.IGNORECASE), r"\1 milliliters"),
)


def _replace_vi_roman_numerals(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        raw_prefix = match.group(1)
        prefix = "thế kỉ" if raw_prefix.lower().rstrip(".") == "tk" else raw_prefix
        first = _roman_to_int(match.group(2))
        second_raw = match.group(3)
        if first is None:
            return match.group(0)
        if second_raw:
            second = _roman_to_int(second_raw)
            if second is not None:
                return f"{prefix} {first} đến {second}"
        return f"{prefix} {first}"

    return _ROMAN_CONTEXT_RE.sub(_sub, text)


def normalize_text_for_speech(text: str, lang: str = "vi") -> str:
    """Expand medicine labels, Vietnamese historical/geographical terms, Roman numerals, and dates."""
    normalized = clean_markdown_for_speech(text) if ("**" in (text or "") or "\n" in (text or "")) else _MULTI_SPACE_RE.sub(" ", (text or "")).strip()
    if not normalized:
        return ""
    is_vi = lang.lower().startswith("vi")
    if is_vi:
        normalized = _replace_vi_roman_numerals(normalized)
    patterns = _VI_UNIT_PATTERNS if is_vi else _EN_UNIT_PATTERNS
    for regex, replacement in patterns:
        normalized = regex.sub(replacement, normalized)
    return _MULTI_SPACE_RE.sub(" ", normalized).strip()


def format_narration(
    caption_out: Optional[CaptionOutput],
    ocr_out: Optional[OCRSafetyOutput] = None,
    lang: str = "vi",
    max_ocr_chars: int = 120,
    max_caption_words: int = 22,
    max_total_words: int = 38,
    overlap_threshold: float = 0.75,
    auto_translate_en_to_vi: bool = False,
    translator_fn: Optional[Callable[[str], str]] = None,
    detail_mode: Optional[str] = None,
) -> str:
    """Merge caption, OCR text, and spatial safety hint into a concise spoken prompt."""
    is_vi = lang.lower().startswith("vi")
    parts = []

    if detail_mode:
        mode_key = detail_mode.lower().strip()
        if mode_key in _DETAIL_MODE_BUDGETS:
            max_caption_words, max_total_words = _DETAIL_MODE_BUDGETS[mode_key]
        if mode_key in _DETAIL_MODE_OCR_CHARS and max_ocr_chars == 120:
            max_ocr_chars = _DETAIL_MODE_OCR_CHARS[mode_key]

    raw_caption = (caption_out.caption or "").strip() if caption_out else ""
    is_uncertain = bool(caption_out.is_uncertain) if caption_out else False

    if raw_caption:
        raw_caption = clean_markdown_for_speech(raw_caption)

    if raw_caption and is_vi and auto_translate_en_to_vi and looks_like_english(raw_caption):
        tx = translator_fn or translate_en_to_vi
        raw_caption = (tx(raw_caption) or raw_caption).strip()

    if raw_caption:
        raw_caption = _truncate_words(raw_caption, max_caption_words, prefer_sentence_boundary=True)

    raw_ocr = (ocr_out.ocr_text or "").strip() if ocr_out else ""
    raw_spatial = (ocr_out.spatial_hint or "").strip() if ocr_out else ""

    # 1. Urgent safety warnings go first so blind users react immediately
    is_urgent_hazard = raw_spatial.lower().startswith(("chú ý", "caution"))
    if raw_spatial and is_urgent_hazard:
        parts.append(_ensure_period(raw_spatial))

    # 2. Main visual caption (with uncertainty hedge when confidence is low)
    if raw_caption:
        if is_uncertain:
            prefix = (
                "Ảnh chưa đủ rõ để chắc chắn, có thể là "
                if is_vi
                else "The image is not clear enough to be sure, it might be "
            )
            parts.append(_ensure_period(prefix + _lowercase_leading_char(raw_caption)))
        else:
            parts.append(_ensure_period(raw_caption))

    # 3. OCR text (skip if VLM already wove OCR naturally into the caption; otherwise add clean natural bridge)
    if raw_ocr:
        raw_seg_count = len(re.split(r"(?:\s*[.;]\s+|\s+(?=\d+(?:-\d+)?\.\s+))", raw_ocr))
        is_dense_ocr = raw_seg_count >= 3 and len(raw_ocr.split()) >= 12
        caption_word_count = len(raw_caption.split()) if raw_caption else 0

        if raw_caption:
            if is_dense_ocr:
                ocr_prefix = (
                    "Một số chữ và chú thích chính trên hình gồm: "
                    if is_vi
                    else "Key text and labels on the image include: "
                )
            else:
                ocr_prefix = "Trên đó có chữ: " if is_vi else "It says: "
        else:
            ocr_prefix = "Nội dung chữ đọc được: " if is_vi else "Detected text: "

        prefix_words = len(ocr_prefix.split())
        used_words = len(" ".join(parts).split()) if parts else 0
        rem_words = (max_total_words - used_words - prefix_words) if max_total_words > 0 else 0

        # If a detailed VLM narration already integrated a substantial share of a dense map/chart OCR,
        # avoid mechanically bolting an OCR list onto the end (full OCR remains in the OCR card).
        effective_overlap_limit = (
            min(overlap_threshold, 0.45)
            if (is_dense_ocr and caption_word_count >= 55)
            else overlap_threshold
        )

        if max_total_words <= 0 or rem_words >= 3:
            concise_ocr = clean_ocr_for_speech(
                raw_ocr=raw_ocr,
                max_chars=max_ocr_chars,
                max_words=rem_words if max_total_words > 0 else 0,
                reference_caption=raw_caption,
                overlap_threshold=overlap_threshold,
                is_vi=is_vi,
            )
            if concise_ocr:
                overall_clean_ocr = clean_ocr_for_speech(
                    raw_ocr=raw_ocr,
                    max_chars=max_ocr_chars,
                    max_words=0,
                    reference_caption="",
                    overlap_threshold=1.0,
                    is_vi=is_vi,
                )
                covered_ratio = _overlap_ratio(overall_clean_ocr or concise_ocr, raw_caption) if raw_caption else 0.0
                if not raw_caption or covered_ratio < effective_overlap_limit:
                    parts.append(_ensure_period(ocr_prefix + concise_ocr))

    # 4. Non-urgent spatial hint (skip if already mentioned or if narration is already long)
    if raw_spatial and not is_urgent_hazard:
        combined_so_far = " ".join(parts)
        current_words = len(combined_so_far.split())
        if (
            not combined_so_far
            or (
                _overlap_ratio(raw_spatial, combined_so_far) < overlap_threshold
                and (max_total_words <= 0 or current_words + len(raw_spatial.split()) <= max_total_words)
            )
        ):
            parts.append(_ensure_period(raw_spatial))

    # 5. Safe fallback if everything is empty
    if not parts:
        return (
            "Không nhận diện được nội dung rõ ràng trong ảnh, vui lòng thử chụp lại."
            if is_vi
            else "Could not clearly recognize the image content, please try taking the photo again."
        )

    merged = _MULTI_SPACE_RE.sub(" ", " ".join(parts)).strip()
    if max_total_words > 0 and len(merged.split()) > max_total_words:
        merged = _ensure_period(_truncate_words(merged, max_total_words))
    return merged


async def _synthesize_edge_tts_bytes(
    text: str,
    voice: str,
    rate_str: str,
) -> bytes:
    """Stream MP3 audio bytes from Microsoft Edge-TTS directly into RAM."""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            buffer.extend(chunk["data"])
    return bytes(buffer)


def _synthesize_gtts_fallback_bytes(text: str, lang: str = "vi") -> bytes:
    """Optional in-memory MP3 fallback via gTTS if Edge-TTS websocket is temporarily unavailable."""
    import io
    from gtts import gTTS  # type: ignore

    lang_code = "vi" if lang.lower().startswith("vi") else "en"
    buf = io.BytesIO()
    gTTS(text=text, lang=lang_code).write_to_fp(buf)
    return buf.getvalue()


def _run_coro_safely(coro: Any) -> Any:
    """Run an async coroutine safely from both sync scripts and running event loops."""
    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if not loop_running:
        return asyncio.run(coro)

    # Active loop detected (e.g. Google Colab / Jupyter / FastAPI sync worker)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


class TTSPlugin:
    """Assistive Narration Formatter + Edge-TTS speech synthesizer with LRU audio cache."""

    def __init__(
        self,
        vi_voice: str = DEFAULT_VOICES["vi"],
        en_voice: str = DEFAULT_VOICES["en"],
        max_ocr_chars: int = 120,
        max_caption_words: int = 22,
        max_total_words: int = 38,
        synthesize_audio: bool = True,
        cache_size: int = 128,
        auto_translate_en_to_vi: bool = True,
        translation_mode: str = "auto",
        translator_fn: Optional[Callable[[str], str]] = None,
        detail_mode: Optional[str] = None,
    ) -> None:
        self.vi_voice = vi_voice
        self.en_voice = en_voice
        self.max_ocr_chars = int(max_ocr_chars)
        self.max_caption_words = int(max_caption_words)
        self.max_total_words = int(max_total_words)
        self.detail_mode = detail_mode
        self.synthesize_audio = bool(synthesize_audio)
        self.cache_size = max(0, int(cache_size))
        self.auto_translate_en_to_vi = bool(auto_translate_en_to_vi)
        self.translation_mode = translation_mode
        self.translator_fn = translator_fn or (
            lambda s: translate_en_to_vi(s, mode=self.translation_mode)
        )

        self._audio_cache: "OrderedDict[Tuple[str, str, str], str]" = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._edge_retries = 0
        self._fallback_hits = 0
        self.max_retries = 2

    def _select_voice(self, lang: str) -> str:
        return self.vi_voice if lang.lower().startswith("vi") else self.en_voice

    def get_cache_stats(self) -> Dict[str, int]:
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "size": len(self._audio_cache),
            "max_size": self.cache_size,
            "edge_retries": self._edge_retries,
            "fallback_hits": self._fallback_hits,
        }

    def clear_cache(self) -> None:
        self._audio_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        self._edge_retries = 0
        self._fallback_hits = 0

    async def _synthesize_with_cache(
        self,
        spoken_text: str,
        lang: str,
        speech_rate: float,
    ) -> Optional[str]:
        if not self.synthesize_audio or not spoken_text:
            return None

        voice = self._select_voice(lang)
        rate_str = format_rate_string(speech_rate)
        tts_text = normalize_text_for_speech(spoken_text, lang=lang)
        cache_key = (voice, rate_str, tts_text)

        if self.cache_size > 0 and cache_key in self._audio_cache:
            self._audio_cache.move_to_end(cache_key)
            self._cache_hits += 1
            return self._audio_cache[cache_key]

        self._cache_misses += 1
        audio_bytes = b""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                audio_bytes = await _synthesize_edge_tts_bytes(
                    text=tts_text,
                    voice=voice,
                    rate_str=rate_str,
                )
                if audio_bytes:
                    break
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._edge_retries += 1
                    await asyncio.sleep(0.25 * (2**attempt))

        if not audio_bytes:
            if last_exc is not None:
                logger.warning("Edge-TTS failed after %d retries (%s); trying fallback.", self.max_retries, last_exc)
            try:
                audio_bytes = await asyncio.to_thread(_synthesize_gtts_fallback_bytes, tts_text, lang)
                if audio_bytes:
                    self._fallback_hits += 1
            except Exception as fb_exc:
                logger.warning("Fallback TTS unavailable (returning text-only): %s", fb_exc)

        if audio_bytes:
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            if self.cache_size > 0:
                self._audio_cache[cache_key] = audio_b64
                if len(self._audio_cache) > self.cache_size:
                    self._audio_cache.popitem(last=False)
            return audio_b64
        return None

    async def speak_guidance_async(
        self,
        guidance_text: str,
        lang: str = "vi",
        speech_rate: float = 1.0,
    ) -> SpeechOutput:
        """Fast cached TTS helper for repeated QualityGate warnings (blurry/dark/occluded)."""
        start = time.perf_counter()
        spoken_text = _ensure_period(guidance_text)
        audio_b64 = await self._synthesize_with_cache(spoken_text, lang=lang, speech_rate=speech_rate)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SpeechOutput(
            spoken_text=spoken_text,
            audio_base64=audio_b64,
            latency_ms=round(elapsed_ms, 2),
        )

    def speak_guidance(
        self,
        guidance_text: str,
        lang: str = "vi",
        speech_rate: float = 1.0,
    ) -> SpeechOutput:
        """Sync helper for QualityGate warnings with <5ms LRU cache hit latency."""
        return _run_coro_safely(
            self.speak_guidance_async(guidance_text=guidance_text, lang=lang, speech_rate=speech_rate)
        )

    async def format_and_speak_async(
        self,
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput] = None,
        lang: str = "vi",
        speech_rate: float = 1.0,
        detail_mode: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> SpeechOutput:
        """Async version ideal for FastAPI endpoints (supports mode='fast'|'ocr'|'detail')."""
        start = time.perf_counter()
        resolved_mode = detail_mode if detail_mode is not None else (mode if mode is not None else self.detail_mode)
        spoken_text = format_narration(
            caption_out=caption_out,
            ocr_out=ocr_out,
            lang=lang,
            max_ocr_chars=self.max_ocr_chars,
            max_caption_words=self.max_caption_words,
            max_total_words=self.max_total_words,
            auto_translate_en_to_vi=self.auto_translate_en_to_vi,
            translator_fn=self.translator_fn,
            detail_mode=resolved_mode,
        )
        audio_b64 = await self._synthesize_with_cache(spoken_text, lang=lang, speech_rate=speech_rate)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return SpeechOutput(
            spoken_text=spoken_text,
            audio_base64=audio_b64,
            latency_ms=round(elapsed_ms, 2),
        )

    def format_and_speak(
        self,
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput] = None,
        lang: str = "vi",
        speech_rate: float = 1.0,
        detail_mode: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> SpeechOutput:
        """Sync entry point matching TEAM_ROLES.md plugin signature (also accepts mode='fast'|'ocr'|'detail')."""
        return _run_coro_safely(
            self.format_and_speak_async(
                caption_out=caption_out,
                ocr_out=ocr_out,
                lang=lang,
                speech_rate=speech_rate,
                detail_mode=detail_mode,
                mode=mode,
            )
        )


_DEFAULT_TTS_PLUGIN: Optional[TTSPlugin] = None


def format_and_speak(
    caption_out: CaptionOutput,
    ocr_out: Optional[OCRSafetyOutput] = None,
    lang: str = "vi",
    speech_rate: float = 1.0,
    mode: Optional[str] = None,
) -> SpeechOutput:
    """Module-level entry point matching TEAM_ROLES.md plugin signature."""
    global _DEFAULT_TTS_PLUGIN
    if _DEFAULT_TTS_PLUGIN is None:
        _DEFAULT_TTS_PLUGIN = TTSPlugin()
    return _DEFAULT_TTS_PLUGIN.format_and_speak(
        caption_out=caption_out,
        ocr_out=ocr_out,
        lang=lang,
        speech_rate=speech_rate,
        mode=mode,
    )
