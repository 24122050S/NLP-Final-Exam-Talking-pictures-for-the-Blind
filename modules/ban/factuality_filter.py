"""Hallucination-Aware Confidence & Historical Consistency Verifier (Bản — Track B, Exp E3).

Combines two orthogonal reliability signals to calibrate `confidence` and `is_uncertain`
in `shared.interfaces.CaptionOutput`:
1. Model Generation Confidence (`token_confidence`):
   - Derived from mean generated token log-probability `exp(avg_logprob)` when available,
     penalized by 4-gram repetition degeneration and abnormal length collapse/runaway.
2. OCR & Vietnamese Historical Consistency (`grounding_score`):
   - Extracts historical years (e.g. `40`, `938`, `1876`, `1914`, `TCN`) and salient
     Vietnamese tokens from Sang's `ocr_text` and verifies coverage/consistency.
   - Detects severe historical anachronisms (e.g., citing "kháng chiến chống Pháp" or
     "chống Mỹ" on ancient/feudal Vietnamese history books like *Hai Bà Trưng*, or
     misidentifying Vietnamese Quốc ngữ book covers as "chữ Hán").

Triggers `is_uncertain=True` cleanly so Sang's `TTSPlugin` automatically inserts the
blind-safe uncertainty hedge ("Ảnh chưa đủ rõ để chắc chắn...") instead of speaking
hallucinated historical facts as truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9]|[1-9][0-9]{2}|[1-9][0-9])\s*(?:tcn|scn)?\b", re.IGNORECASE)
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")

# Common Vietnamese stopwords ignored when measuring OCR token grounding coverage
_VI_STOPWORDS = {
    "và", "của", "các", "những", "trong", "trên", "dưới", "với", "cho", "từ", "đến",
    "là", "một", "hai", "ba", "này", "đó", "được", "có", "không", "tại", "về", "theo",
    "như", "sau", "trước", "giữa", "bên", "cùng", "hoặc", "hay", "nhưng", "vì", "nên",
    "để", "khi", "đã", "đang", "sẽ", "làm", "ra", "vào", "lên", "xuống", "hình", "ảnh",
    "trang", "tập", "số", "năm", "tháng", "ngày", "nước", "người", "sự", "việc",
}

# Early/feudal Vietnamese history book titles (pre-1858, long before French/US wars)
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
)


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def compute_ngram_repetition_ratio(text: str, n: int = 4) -> float:
    """Compute fraction of repeated n-grams in text (0.0 = no repetition, 1.0 = total loop)."""
    tokens = _WORD_RE.findall((text or "").lower())
    if len(tokens) < n * 2:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return round(1.0 - (len(set(ngrams)) / max(len(ngrams), 1)), 4)


def extract_years(text: str) -> List[str]:
    """Extract 4-digit historical years (1000-2029) and TCN years from Vietnamese text."""
    found = set(_FOUR_DIGIT_YEAR_RE.findall(text or ""))
    for m in re.finditer(r"\b([1-9][0-9]{0,3})\s*tcn\b", text or "", re.IGNORECASE):
        found.add(f"{m.group(1)} TCN")
    return sorted(found)


def extract_salient_ocr_tokens(ocr_text: str) -> List[str]:
    """Extract content-bearing Vietnamese/numeric tokens from OCR text."""
    tokens = _WORD_RE.findall(unicodedata.normalize("NFC", (ocr_text or "").lower()))
    salient = [t for t in tokens if (len(t) >= 3 or t.isdigit()) and t not in _VI_STOPWORDS]
    # Preserve unique order
    seen: set = set()
    out: List[str] = []
    for t in salient:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


@dataclass
class FactualityReport:
    confidence: float
    is_uncertain: bool
    token_confidence: float
    ocr_coverage: float
    year_consistency: float
    repetition_ratio: float
    flags: List[str] = field(default_factory=list)


class HistoricalFactualityVerifier:
    """Combines model token confidence with OCR & Vietnamese historical consistency checks."""

    def __init__(
        self,
        uncertainty_threshold: float = 0.62,
        max_repetition_ratio: float = 0.30,
        min_ocr_coverage: float = 0.25,
    ) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.max_repetition_ratio = max_repetition_ratio
        self.min_ocr_coverage = min_ocr_coverage

    @staticmethod
    def logprob_to_confidence(avg_logprob: Optional[float]) -> float:
        """Map mean token log-probability (<= 0) smoothly to [0.0, 1.0]."""
        if avg_logprob is None or math.isnan(avg_logprob):
            return 0.80  # neutral prior when backend doesn't return token scores
        # Typical fluent VLM avg_logprob lies in [-1.2, -0.05]
        val = math.exp(max(min(float(avg_logprob), 0.0), -10.0))
        return max(0.0, min(1.0, val))

    def verify(
        self,
        caption: str,
        avg_logprob: Optional[float] = None,
        ocr_text: str = "",
        book_title: str = "",
        page_context: str = "",
    ) -> FactualityReport:
        cap_nfc = unicodedata.normalize("NFC", (caption or "").strip())
        cap_lower = cap_nfc.lower()
        flags: List[str] = []

        # 1. Empty / collapse check
        words = cap_nfc.split()
        if len(words) < 6:
            flags.append("too_short_or_empty")
            return FactualityReport(
                confidence=0.15,
                is_uncertain=True,
                token_confidence=self.logprob_to_confidence(avg_logprob),
                ocr_coverage=0.0,
                year_consistency=0.0,
                repetition_ratio=0.0,
                flags=flags,
            )

        # 2. Token log-probability confidence + repetition guard
        tok_conf = self.logprob_to_confidence(avg_logprob)
        rep_ratio = compute_ngram_repetition_ratio(cap_nfc, n=4)
        rep_penalty = 0.0
        if rep_ratio > self.max_repetition_ratio:
            flags.append(f"high_repetition:{rep_ratio:.2f}")
            rep_penalty = min(0.45, (rep_ratio - self.max_repetition_ratio) * 1.5)

        if len(words) > 600:
            flags.append(f"runaway_length:{len(words)}w")
            rep_penalty = max(rep_penalty, 0.25)

        # 3. OCR token coverage (only when OCR contains meaningful text)
        salient_ocr = extract_salient_ocr_tokens(ocr_text)
        cap_tokens = set(_WORD_RE.findall(cap_lower))
        cap_tokens_noacc = {_strip_accents(t) for t in cap_tokens}

        if len(salient_ocr) >= 3:
            matched = sum(
                1 for t in salient_ocr if (t in cap_tokens or _strip_accents(t) in cap_tokens_noacc)
            )
            ocr_cov = matched / len(salient_ocr)
            if ocr_cov < self.min_ocr_coverage:
                flags.append(f"low_ocr_coverage:{ocr_cov:.2f}")
        else:
            ocr_cov = 1.0  # no OCR text to violate

        # 4. Year consistency check (detect invented 4-digit years not supported by OCR or page context)
        cap_years = set(extract_years(cap_nfc))
        ref_years = set(extract_years(f"{ocr_text} {page_context}"))
        year_cons = 1.0
        if cap_years and ref_years:
            unsupported = cap_years - ref_years
            if unsupported:
                year_cons = max(0.0, 1.0 - (len(unsupported) / max(len(cap_years), 1)))
                flags.append(f"unsupported_years:{','.join(sorted(unsupported))}")

        # 5. Severe Vietnamese historical anachronism & script hallucination checks
        anachronism_penalty = 0.0
        book_ascii = _strip_accents(f"{book_title} {ocr_text}").lower()
        is_pre_colonial = any(m in book_ascii for m in _PRE_COLONIAL_BOOK_MARKERS)
        if is_pre_colonial:
            for phrase in _MODERN_ANACHRONISM_PHRASES:
                if phrase in cap_lower:
                    flags.append(f"historical_anachronism:{phrase}")
                    anachronism_penalty = max(anachronism_penalty, 0.45)

        # Catch misidentifying Latin/Quốc ngữ OCR cover text as Hán/Hán Nôm script
        has_quoc_ngu_ocr = bool(re.search(r"[a-zA-ZÀ-ỹ]{4,}", ocr_text or ""))
        if has_quoc_ngu_ocr:
            for phrase in _HAN_SCRIPT_HALLUCINATION_PHRASES:
                if phrase in cap_lower:
                    flags.append(f"script_hallucination:{phrase}")
                    anachronism_penalty = max(anachronism_penalty, 0.30)

        # Combine signals conservatively
        if len(salient_ocr) >= 3:
            combined = 0.55 * tok_conf + 0.30 * ocr_cov + 0.15 * year_cons
        else:
            combined = 0.80 * tok_conf + 0.20 * year_cons

        final_conf = max(0.0, min(1.0, combined - rep_penalty - anachronism_penalty))
        is_uncertain = (
            final_conf < self.uncertainty_threshold
            or anachronism_penalty >= 0.30
            or rep_ratio > self.max_repetition_ratio
        )

        return FactualityReport(
            confidence=round(final_conf, 4),
            is_uncertain=is_uncertain,
            token_confidence=round(tok_conf, 4),
            ocr_coverage=round(ocr_cov, 4),
            year_consistency=round(year_cons, 4),
            repetition_ratio=rep_ratio,
            flags=flags,
        )


def calibrate_threshold_on_val(
    confidences: Sequence[float],
    quality_scores: Sequence[float],
    low_quality_cutoff: float = 0.30,
) -> Dict[str, float]:
    """Select an uncertainty threshold on Validation that maximizes F1 for catching low-quality captions.

    Args:
        confidences: Model/verifier confidence scores in [0, 1].
        quality_scores: Reference quality metric (e.g., ROUGE-L or BERTScore F1) per Val sample.
        low_quality_cutoff: Samples below this score are treated as "bad / should flag uncertain".
    """
    if not confidences or len(confidences) != len(quality_scores):
        return {"best_threshold": 0.62, "f1": 0.0, "precision": 0.0, "recall": 0.0}

    best = {"best_threshold": 0.62, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for step in range(30, 91, 2):
        thr = step / 100.0
        tp = fp = fn = 0
        for c, q in zip(confidences, quality_scores):
            pred_bad = c < thr
            true_bad = q < low_quality_cutoff
            if pred_bad and true_bad:
                tp += 1
            elif pred_bad and not true_bad:
                fp += 1
            elif (not pred_bad) and true_bad:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best["f1"]:
            best = {
                "best_threshold": round(thr, 2),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
            }
    return best
