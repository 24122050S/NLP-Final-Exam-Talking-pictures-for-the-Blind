"""LLM-as-a-Judge & Vietnamese Historical Entity F1 Evaluator for Track D (Tài).

Addresses LM-code_requirements.pdf Sections I.4 & III.2.5 and TEAM_ROLES.md Track D:
1. Historical Entity F1 & Hallucination Rate:
   Extracts Vietnamese historical entities (years/TCN/centuries, historical figures,
   dynasties, events, and geographic places) from predictions vs. reference captions
   (+ optional page context / OCR text) to quantify historical faithfulness.
2. LLM-as-a-Judge (1-5 rubric):
   Evaluates a fixed stratified subset of Test samples (default 60, seed=42, balanced
   Picture Book vs. SGK) across 3 blind-accessibility & historical criteria:
     - Visual Faithfulness (1-5)
     - Historical Factuality (1-5)
     - Blind Listening Clarity (1-5)
   Supports `gemini` (GEMINI_API_KEY), `openai` (OPENAI_API_KEY), and `heuristic`
   (deterministic offline judge for CI / local `self_test.py`).
3. Exports:
   - `reports/tai_judge_eval.json`
   - `reports/tai_judge_eval.md`
   - `reports/tai_judge_eval.tex`
   - `reports/tai_judge_rubric_appendix.md`
   - `reports/charts/tai_judge_entity_comparison.png`

Usage:
    python -m modules.tai.judge_eval \
        --manifest data/manifest.jsonl \
        --all-preds outputs/preds_*.json \
        --backend heuristic \
        --judge-samples 60 \
        --output-dir reports
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import os
from pathlib import Path
import random
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# 1. Vietnamese Historical Entity Extraction
# ---------------------------------------------------------------------------

_ROMAN_MAP: Dict[str, int] = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
    "XVI": 16,
    "XVII": 17,
    "XVIII": 18,
    "XIX": 19,
    "XX": 20,
    "XXI": 21,
}

# Curated domain lexicon covering Vietnamese History Picture Books & SGK 6-9
_CURATED_HISTORICAL_ENTITIES: Tuple[str, ...] = (
    # Figures & Dynasties
    "hai bà trưng",
    "trưng trắc",
    "trưng nhị",
    "bà triệu",
    "triệu thị trinh",
    "ngô quyền",
    "đinh bộ lĩnh",
    "đinh tiên hoàng",
    "lê hoàn",
    "lê đại hành",
    "lý công uẩn",
    "lý thái tổ",
    "lý thường kiệt",
    "ỷ lan",
    "nguyên phi ỷ lan",
    "trần hưng đạo",
    "trần quốc tuấn",
    "lê lợi",
    "nguyễn trãi",
    "quang trung",
    "nguyễn huệ",
    "hồ chí minh",
    "nguyễn ái quốc",
    "võ nguyên giáp",
    "khúc thừa dụ",
    "khúc hạo",
    "dương đình nghệ",
    "mai thúc loan",
    "phùng hưng",
    "lý bí",
    "lý nam đế",
    "triệu quang phục",
    "tô định",
    "mã viện",
    "nhà lý",
    "nhà trần",
    "nhà hồ",
    "nhà hậu lê",
    "nhà lê sơ",
    "nhà tiền lê",
    "nhà đinh",
    "nhà ngô",
    "nhà nguyễn",
    "nhà tây sơn",
    "nhà hán",
    "nhà đường",
    "nhà tống",
    "nhà nguyên",
    "nhà minh",
    "nhà thanh",
    # Places & Polities
    "văn lang",
    "âu lạc",
    "vạn xuân",
    "đại cồ việt",
    "đại việt",
    "giao chỉ",
    "cửu chân",
    "nhật nam",
    "mê linh",
    "long biên",
    "cổ loa",
    "hoa lư",
    "thăng long",
    "đông kinh",
    "hà nội",
    "điện biên phủ",
    "bạch đằng",
    "sông bạch đằng",
    "sông hồng",
    "sông như nguyệt",
    "chi lăng",
    "tốt động",
    "chúc động",
    "lam sơn",
    "biển đông",
    "việt nam",
    "trung quốc",
    "pháp",
    "mỹ",
    "hoa kỳ",
    "nhật bản",
    "ấn độ",
    "ai cập",
    "lưỡng hà",
    "hy lạp",
    "la mã",
    "đông nam á",
    "asean",
    "liên xô",
    # Major Historical Events / Concepts
    "bắc thuộc",
    "khởi nghĩa hai bà trưng",
    "khởi nghĩa lam sơn",
    "phong trào tây sơn",
    "cách mạng tháng tám",
    "kháng chiến chống pháp",
    "kháng chiến chống mỹ",
    "công cuộc đổi mới",
    "đổi mới",
    "chiến tranh thế giới thứ nhất",
    "chiến tranh thế giới thứ hai",
    "cách mạng tư sản pháp",
    "quốc tử giám",
)

# Non-entity sentence-initial phrases to ignore in proper-noun extraction
_NON_ENTITY_PHRASES: Set[str] = {
    "hình ảnh",
    "bức tranh",
    "bức hình",
    "đây là",
    "dưới đây",
    "trong hình",
    "trong bức",
    "phía trên",
    "phía dưới",
    "bên trái",
    "bên phải",
    "ở giữa",
    "trung tâm",
    "màu sắc",
    "bố cục",
    "tổng thể",
    "tổng quan",
    "chi tiết",
    "nhân vật",
    "cảnh vật",
    "tiêu đề",
    "chú thích",
    "kết luận",
    "tuy nhiên",
    "ngoài ra",
    "bên cạnh",
    "trên cùng",
    "dưới cùng",
    "hình minh",
    "sơ đồ",
    "biểu đồ",
    "bản đồ",
    "dòng thời",
    "mốc thời",
    "lịch sử",
    "tập",
    "hình",
    "trang",
    "phần",
    "mục",
    "chương",
    "bài",
}

_YEAR_TCN_RE = re.compile(
    r"\b(\d{1,4})\s*(?:trước\s+công\s+nguyên|tcn)\b", re.IGNORECASE | re.UNICODE
)
_YEAR_RANGE_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\s*[-–—]\s*(1[0-9]{3}|20[0-2][0-9])\b")
_YEAR_4DIGIT_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_YEAR_PREFIX_RE = re.compile(r"\bnăm\s+(\d{1,4})\b", re.IGNORECASE | re.UNICODE)
_CENTURY_RE = re.compile(
    r"\b(?:thế\s*k[ỉỷ]|tk)\s*(?:thứ\s+)?(XXI|XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I|\d{1,2})\b",
    re.IGNORECASE | re.UNICODE,
)

# Multi-word Vietnamese capitalized proper noun phrases (2-4 tokens)
_VI_UPPER = r"[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸ]"
_VI_LOWER = r"[a-zàáâãèéêìíòóôõùúăđĩũơưạảấầẨẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứỪửữựỳỵỷỹ]"
_PROPER_PHRASE_RE = re.compile(
    rf"\b({_VI_UPPER}{_VI_LOWER}+(?:\s+{_VI_UPPER}{_VI_LOWER}+){{1,3}})\b",
    re.UNICODE,
)


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def extract_historical_entities(text: str) -> Dict[str, Set[str]]:
    """Extract canonicalized historical entities into `years`, `named`, and `all` sets."""
    norm = _norm_text(text)
    lower = norm.lower()

    years: Set[str] = set()
    for m in _YEAR_TCN_RE.finditer(norm):
        years.add(f"year:-{int(m.group(1))}")
    for m in _YEAR_RANGE_RE.finditer(norm):
        years.add(f"year:{int(m.group(1))}")
        years.add(f"year:{int(m.group(2))}")
    for m in _YEAR_4DIGIT_RE.finditer(norm):
        val = int(m.group(1))
        if f"year:-{val}" not in years:
            years.add(f"year:{val}")
    for m in _YEAR_PREFIX_RE.finditer(norm):
        val = int(m.group(1))
        if 1 <= val <= 2030 and f"year:-{val}" not in years:
            years.add(f"year:{val}")
    for m in _CENTURY_RE.finditer(norm):
        raw_c = m.group(1).upper()
        c_num = _ROMAN_MAP.get(raw_c)
        if c_num is None and raw_c.isdigit():
            c_num = int(raw_c)
        if c_num is not None and 1 <= c_num <= 21:
            years.add(f"century:{c_num}")

    named: Set[str] = set()
    for ent in _CURATED_HISTORICAL_ENTITIES:
        if re.search(rf"(?<!\w){re.escape(ent)}(?!\w)", lower, flags=re.UNICODE):
            named.add(ent)

    for m in _PROPER_PHRASE_RE.finditer(norm):
        phrase = m.group(1).strip().lower()
        if phrase in _NON_ENTITY_PHRASES:
            continue
        if any(phrase.startswith(p + " ") for p in ("hình ", "bức ", "tập ", "bài ", "chương ")):
            continue
        if len(phrase) >= 4:
            named.add(phrase)

    return {
        "years": years,
        "named": named,
        "all": years | named,
    }


def _prf1(pred_set: Set[str], ref_set: Set[str]) -> Tuple[float, float, float]:
    if not pred_set and not ref_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not ref_set:
        return 0.0, 0.0, 0.0
    inter = len(pred_set & ref_set)
    prec = inter / len(pred_set)
    rec = inter / len(ref_set)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_entity_metrics(
    prediction: str,
    reference: str,
    context_text: str = "",
) -> Dict[str, Any]:
    """Compute Historical Entity Precision/Recall/F1 and Hallucinated Entity Rate."""
    pred_e = extract_historical_entities(prediction)
    ref_e = extract_historical_entities(reference)
    ctx_e = extract_historical_entities(context_text) if context_text else {"all": set()}

    prec, rec, f1 = _prf1(pred_e["all"], ref_e["all"])
    _, _, year_f1 = _prf1(pred_e["years"], ref_e["years"])
    _, _, named_f1 = _prf1(pred_e["named"], ref_e["named"])

    supported = ref_e["all"] | ctx_e["all"]
    if pred_e["all"]:
        hallucinated = {
            e
            for e in pred_e["all"]
            if e not in supported
            and not (
                not e.startswith(("year:", "century:"))
                and any(
                    not s.startswith(("year:", "century:"))
                    and len(s) >= 5
                    and (s in e or e in s)
                    for s in supported
                )
            )
        }
        halluc_rate = len(hallucinated) / len(pred_e["all"])
    else:
        hallucinated = set()
        halluc_rate = 0.0

    return {
        "entity_precision": round(prec * 100.0, 2),
        "entity_recall": round(rec * 100.0, 2),
        "entity_f1": round(f1 * 100.0, 2),
        "year_f1": round(year_f1 * 100.0, 2),
        "named_f1": round(named_f1 * 100.0, 2),
        "hallucinated_entity_rate": round(halluc_rate * 100.0, 2),
        "pred_entities": sorted(pred_e["all"]),
        "ref_entities": sorted(ref_e["all"]),
        "hallucinated_entities": sorted(hallucinated),
    }


# ---------------------------------------------------------------------------
# 2. LLM-as-a-Judge Rubric (1-5) & Backends (Gemini / OpenAI / Heuristic)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for Vietnamese Historical Image Captioning designed for blind and visually impaired students.
Score the candidate Vietnamese description against the reference description and available page/OCR context on a strict integer scale from 1 (very poor) to 5 (excellent) across THREE criteria:

1. visual_faithfulness (1-5):
   - 5: Accurately captures main visual layout, figures/objects/maps/charts without visual hallucinations.
   - 3: Captures general scene/type but misses key visual details or adds minor unsupported details.
   - 1: Largely wrong, generic boilerplate, or hallucinates unseen visual elements.

2. historical_factuality (1-5):
   - 5: All historical names, dynasties, dates, places, and events match the reference/context with zero historical fabrication.
   - 3: Mostly accurate or stays generic without major historical errors, though omits key historical facts.
   - 1: Contains severe historical hallucinations (wrong era, wrong war/dynasty, fabricated dates or misidentified figures).

3. blind_listening_clarity (1-5):
   - 5: Natural spoken Vietnamese, clear overview-to-detail structure, zero Markdown symbols (**/#/*), zero AI preambles, zero repetition loops.
   - 3: Understandable when read aloud by TTS, but has minor formatting noise, awkward phrasing, or slight redundancy.
   - 1: Unsuitable for blind listeners (heavy Markdown/bullets, broken Vietnamese/foreign script mixing, or degenerate repetition).

Return ONLY a valid JSON object with keys:
{
  "visual_faithfulness": <int 1-5>,
  "historical_factuality": <int 1-5>,
  "blind_listening_clarity": <int 1-5>,
  "rationale": "<concise 1-2 sentence explanation in English or Vietnamese>"
}"""


def build_judge_user_prompt(
    sample_id: str,
    book: str,
    doc_type: str,
    reference: str,
    prediction: str,
    page_context: str = "",
) -> str:
    ctx_block = page_context.strip()[:600] if page_context else "(None provided)"
    return (
        f"Sample ID: {sample_id}\n"
        f"Book: {book} ({doc_type})\n\n"
        f"[Reference Description]\n{reference.strip()[:1600]}\n\n"
        f"[Page / OCR Context]\n{ctx_block}\n\n"
        f"[Candidate Prediction to Evaluate]\n{prediction.strip()[:1600]}\n\n"
        "Evaluate the Candidate Prediction and return JSON only."
    )


def _compute_4gram_rep(text: str) -> float:
    tokens = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    if len(tokens) < 4:
        return 0.0
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(len(ngrams), 1)


def _heuristic_judge(
    prediction: str,
    reference: str,
    entity_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic offline rubric scorer (1-5) for local verification / CI without API keys."""
    pred = _norm_text(prediction)
    ref = _norm_text(reference)

    pred_tokens = set(re.findall(r"[^\W_]{2,}", pred.lower(), flags=re.UNICODE))
    ref_tokens = set(re.findall(r"[^\W_]{2,}", ref.lower(), flags=re.UNICODE))
    token_overlap = len(pred_tokens & ref_tokens) / max(len(ref_tokens), 1)

    # 1. Visual Faithfulness (1-5)
    vf = 1.6 + 4.8 * min(token_overlap, 0.7)
    if len(pred.split()) < 15:
        vf -= 1.0
    vf_score = max(1, min(5, round(vf)))

    # 2. Historical Factuality (1-5)
    ef1 = entity_stats["entity_f1"] / 100.0
    halluc = entity_stats["hallucinated_entity_rate"] / 100.0
    hf = 2.2 + 2.8 * ef1 - 1.8 * halluc
    hf_score = max(1, min(5, round(hf)))

    # 3. Blind Listening Clarity (1-5)
    clarity = 4.6
    if re.search(r"(\*\*|##|^\s*[-*•]\s+|\n\d+\.\s+)", pred, flags=re.MULTILINE):
        clarity -= 1.1
    if re.search(r"^(dưới đây là|xin lỗi|chắc chắn rồi)", pred.lower()):
        clarity -= 0.8
    # Penalize CJK / foreign script leakage (observed in zero-shot Qwen outputs)
    if re.search(r"[\u4e00-\u9fff]", pred):
        clarity -= 1.2
    rep4 = _compute_4gram_rep(pred)
    if rep4 > 0.08:
        clarity -= 1.5
    elif rep4 > 0.03:
        clarity -= 0.5
    word_count = len(pred.split())
    if word_count < 20 or word_count > 650:
        clarity -= 0.6
    cl_score = max(1, min(5, round(clarity)))

    notes: List[str] = []
    if ef1 >= 0.5:
        notes.append(f"strong historical entity alignment (F1={entity_stats['entity_f1']:.1f}%)")
    else:
        notes.append(f"limited historical entity overlap (F1={entity_stats['entity_f1']:.1f}%)")
    if halluc > 0.25:
        notes.append(f"elevated unsupported entities ({entity_stats['hallucinated_entity_rate']:.1f}%)")
    if rep4 > 0.08:
        notes.append(f"repetition detected (rep4={rep4*100:.1f}%)")
    if cl_score >= 4:
        notes.append("clean TTS-ready Vietnamese phrasing")
    else:
        notes.append("formatting or phrasing noise affects blind listening")

    return {
        "visual_faithfulness": int(vf_score),
        "historical_factuality": int(hf_score),
        "blind_listening_clarity": int(cl_score),
        "rationale": "; ".join(notes).capitalize() + ".",
    }


def _extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    return {
        "visual_faithfulness": max(1, min(5, int(round(float(data["visual_faithfulness"]))))),
        "historical_factuality": max(1, min(5, int(round(float(data["historical_factuality"]))))),
        "blind_listening_clarity": max(1, min(5, int(round(float(data["blind_listening_clarity"]))))),
        "rationale": str(data.get("rationale", "")).strip(),
    }


_GEMINI_RR_IDX = 0


def _read_gemini_keys() -> List[str]:
    """Read all GEMINI_API_KEY* / GEMINI_API_KEYS from process env or project-root `.env`."""
    raw_pairs: List[Tuple[str, str]] = []
    for k, v in sorted(os.environ.items()):
        if k == "GEMINI_API_KEYS" or k == "GEMINI_API_KEY" or k.startswith("GEMINI_API_KEY_"):
            raw_pairs.append((k, v))
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k == "GEMINI_API_KEYS" or k == "GEMINI_API_KEY" or k.startswith("GEMINI_API_KEY_"):
                raw_pairs.append((k, v))
    keys: List[str] = []
    seen: Set[str] = set()
    for k, v in raw_pairs:
        for item in (v.split(",") if k == "GEMINI_API_KEYS" else [v]):
            cleaned = item.strip().strip('"').strip("'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def _read_env_var(name: str) -> str:
    """Read an env var from process environment or project-root `.env` file."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    return ""


def call_llm_judge(
    backend: str,
    model: str,
    user_prompt: str,
    prediction: str,
    reference: str,
    entity_stats: Dict[str, Any],
    timeout_s: int = 45,
) -> Dict[str, Any]:
    """Dispatch single-sample judgment to Gemini, OpenAI, or deterministic heuristic."""
    if backend == "heuristic":
        return _heuristic_judge(prediction, reference, entity_stats)

    if backend == "gemini":
        global _GEMINI_RR_IDX
        keys = _read_gemini_keys()
        if not keys:
            raise EnvironmentError("GEMINI_API_KEY is not set in env or .env. Set it or use `--backend heuristic`.")
        start = _GEMINI_RR_IDX % len(keys)
        _GEMINI_RR_IDX = (start + 1) % len(keys)
        ordered = keys[start:] + keys[:start]

        payload = {
            "system_instruction": {"parts": [{"text": JUDGE_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "visual_faithfulness": {"type": "INTEGER"},
                        "historical_factuality": {"type": "INTEGER"},
                        "blind_listening_clarity": {"type": "INTEGER"},
                        "rationale": {"type": "STRING"},
                    },
                    "required": [
                        "visual_faithfulness",
                        "historical_factuality",
                        "blind_listening_clarity",
                        "rationale",
                    ],
                },
            },
        }
        resp = None
        last_parse_err: Optional[Exception] = None
        for round_idx in range(7):
            for cur_key in ordered:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent"
                )
                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": cur_key},
                    json=payload,
                    timeout=timeout_s,
                )
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                        return _extract_json_block(raw_text)
                    except (KeyError, IndexError, ValueError, TypeError, json.JSONDecodeError) as exc:
                        last_parse_err = exc
                        continue
                if resp.status_code in {429, 403, 500, 502, 503, 504}:
                    continue
                resp.raise_for_status()
            if round_idx < 6:
                wait_s = min(30.0, 10.0 * (round_idx + 1))
                print(f"[judge_eval] All {len(ordered)} key(s) rate-limited/5xx/parse-retry, sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
        if last_parse_err is not None:
            raise last_parse_err
        assert resp is not None
        resp.raise_for_status()
        body = resp.json()
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_block(raw_text)

    if backend == "openai":
        api_key = _read_env_var("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set in env or .env. Set it or use `--backend heuristic`.")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(
            f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout_s
        )
        resp.raise_for_status()
        raw_text = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_block(raw_text)

    raise ValueError(f"Unknown judge backend: {backend}")


# ---------------------------------------------------------------------------
# 3. Unified Multi-Experiment Evaluation & Reporting
# ---------------------------------------------------------------------------


def _load_references(manifest_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    refs: Dict[str, Dict[str, Any]] = {}
    if manifest_path and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = row.get("sample_id")
                if sid:
                    if str(row.get("doc_type")).lower() == "sgk":
                        row["doc_type"] = "SGK"
                    refs[sid] = row
    return refs


def _select_stratified_ids(
    common_ids: Sequence[str],
    refs: Dict[str, Dict[str, Any]],
    k: int,
    seed: int = 42,
) -> List[str]:
    if len(common_ids) <= k:
        return list(common_ids)
    rng = random.Random(seed)
    pb_ids = [sid for sid in common_ids if refs.get(sid, {}).get("doc_type") != "SGK"]
    sgk_ids = [sid for sid in common_ids if refs.get(sid, {}).get("doc_type") == "SGK"]
    rng.shuffle(pb_ids)
    rng.shuffle(sgk_ids)

    half = k // 2
    chosen = pb_ids[:half] + sgk_ids[: k - half]
    if len(chosen) < k:
        rem = [sid for sid in common_ids if sid not in set(chosen)]
        rng.shuffle(rem)
        chosen.extend(rem[: k - len(chosen)])
    return sorted(chosen)


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def evaluate_predictions(
    pred_files: Sequence[Path],
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
    backend: str = "heuristic",
    model: Optional[str] = None,
    judge_samples: int = 60,
    seed: int = 42,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    rate_limit_s: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate one or more `outputs/preds_*.json` files on Entity F1 + LLM-as-a-Judge."""
    if not pred_files:
        raise ValueError("No prediction files provided to judge_eval.py.")

    default_model = "gemini-3.5-flash-lite" if backend == "gemini" else (
        "gpt-4o-mini" if backend == "openai" else "heuristic-v1"
    )
    judge_model = model or default_model
    refs = _load_references(manifest_path)

    loaded_exps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for pf in pred_files:
        exp_name = pf.stem.replace("preds_", "")
        rows = json.loads(pf.read_text(encoding="utf-8-sig"))
        loaded_exps[exp_name] = {r["sample_id"]: r for r in rows if "sample_id" in r}

    # Build aligned ID pool across all experiments
    id_sets = [set(d.keys()) for d in loaded_exps.values()]
    common_ids = sorted(set.intersection(*id_sets)) if id_sets else []
    if not common_ids:
        common_ids = sorted(set.union(*id_sets))

    judge_ids = set(_select_stratified_ids(common_ids, refs, k=judge_samples, seed=seed))

    cache_path = output_dir / ".judge_cache.json"
    judge_cache: Dict[str, Dict[str, Any]] = {}
    if backend != "heuristic" and cache_path.exists():
        try:
            judge_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            judge_cache = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    slice_rows: List[Dict[str, Any]] = []
    detailed_samples: Dict[str, List[Dict[str, Any]]] = {}

    for exp_name, preds_by_id in loaded_exps.items():
        ent_f1s: List[float] = []
        ent_precs: List[float] = []
        ent_recs: List[float] = []
        year_f1s: List[float] = []
        hallucs: List[float] = []
        vf_scores: List[float] = []
        hf_scores: List[float] = []
        cl_scores: List[float] = []
        ov_scores: List[float] = []

        by_doc: Dict[str, List[Dict[str, float]]] = {"Picture Book": [], "SGK": []}
        exp_details: List[Dict[str, Any]] = []

        for sid, row in preds_by_id.items():
            ref_row = refs.get(sid, {})
            ref_text = (
                ref_row.get("caption_clean")
                or ref_row.get("caption")
                or ref_row.get("reference")
                or row.get("reference")
                or ""
            )
            page_ctx = ref_row.get("text_in_image") or ref_row.get("page_text_in_image") or ref_row.get("ocr_text", "")
            doc_type = row.get("doc_type") or ref_row.get("doc_type") or "Picture Book"
            pred_text = row.get("prediction", "")

            if not ref_text.strip():
                raise ValueError(f"Missing reference for {sid}. Supply --manifest with matching captions.")
            ent = compute_entity_metrics(pred_text, ref_text, context_text=page_ctx)

            ent_precs.append(ent["entity_precision"])
            ent_recs.append(ent["entity_recall"])
            ent_f1s.append(ent["entity_f1"])
            year_f1s.append(ent["year_f1"])
            hallucs.append(ent["hallucinated_entity_rate"])

            judge_res: Optional[Dict[str, Any]] = None
            if sid in judge_ids:
                cache_key = f"{backend}:{judge_model}:{exp_name}:{sid}"
                if backend != "heuristic" and cache_key in judge_cache:
                    judge_res = dict(judge_cache[cache_key])
                else:
                    prompt = build_judge_user_prompt(
                        sample_id=sid,
                        book=row.get("book", ref_row.get("book", "Unknown")),
                        doc_type=doc_type,
                        reference=ref_text,
                        prediction=pred_text,
                        page_context=page_ctx,
                    )
                    judge_res = call_llm_judge(
                        backend=backend,
                        model=judge_model,
                        user_prompt=prompt,
                        prediction=pred_text,
                        reference=ref_text,
                        entity_stats=ent,
                    )
                    if backend != "heuristic":
                        judge_cache[cache_key] = dict(judge_res)
                        cache_path.write_text(
                            json.dumps(judge_cache, ensure_ascii=False), encoding="utf-8"
                        )
                        if rate_limit_s > 0:
                            time.sleep(rate_limit_s)
                overall = round(
                    (
                        judge_res["visual_faithfulness"]
                        + judge_res["historical_factuality"]
                        + judge_res["blind_listening_clarity"]
                    )
                    / 3.0,
                    2,
                )
                judge_res["overall"] = overall
                vf_scores.append(judge_res["visual_faithfulness"])
                hf_scores.append(judge_res["historical_factuality"])
                cl_scores.append(judge_res["blind_listening_clarity"])
                ov_scores.append(overall)
                if len(ov_scores) % 10 == 0 or len(ov_scores) == len(judge_ids):
                    print(f"[judge_eval] {exp_name}: judged {len(ov_scores)}/{len(judge_ids)}", flush=True)

            bucket = "SGK" if doc_type.lower() == "sgk" else "Picture Book"
            by_doc[bucket].append(
                {
                    "entity_f1": ent["entity_f1"],
                    "halluc": ent["hallucinated_entity_rate"],
                    "overall": judge_res["overall"] if judge_res else -1.0,
                }
            )

            if judge_res is not None:
                exp_details.append(
                    {
                        "sample_id": sid,
                        "book": row.get("book", ref_row.get("book", "Unknown")),
                        "doc_type": bucket,
                        "entity_f1": ent["entity_f1"],
                        "hallucinated_entity_rate": ent["hallucinated_entity_rate"],
                        "judge": judge_res,
                    }
                )

        summary_rows.append(
            {
                "experiment": exp_name,
                "n_total": len(preds_by_id),
                "n_judged": len(ov_scores),
                "entity_precision": _mean(ent_precs),
                "entity_recall": _mean(ent_recs),
                "entity_f1": _mean(ent_f1s),
                "year_f1": _mean(year_f1s),
                "halluc_rate": _mean(hallucs),
                "visual_faithfulness": _mean(vf_scores),
                "historical_factuality": _mean(hf_scores),
                "blind_clarity": _mean(cl_scores),
                "judge_overall": _mean(ov_scores),
            }
        )

        for bucket, items in by_doc.items():
            if not items:
                continue
            judged_ov = [x["overall"] for x in items if x["overall"] >= 0]
            slice_rows.append(
                {
                    "experiment": exp_name,
                    "doc_type": bucket,
                    "n": len(items),
                    "entity_f1": _mean([x["entity_f1"] for x in items]),
                    "halluc_rate": _mean([x["halluc"] for x in items]),
                    "judge_overall": _mean(judged_ov),
                }
            )

        detailed_samples[exp_name] = exp_details

    report = {
        "backend": backend,
        "judge_model": judge_model,
        "judge_subset_size": len(judge_ids),
        "seed": seed,
        "summary": summary_rows,
        "by_doc_type": slice_rows,
        "samples": detailed_samples,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_reports(report, output_dir)
    return report


def _write_reports(report: Dict[str, Any], output_dir: Path) -> None:
    (output_dir / "tai_judge_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Markdown report
    lines = [
        "# Track D (Tài) — Historical Entity F1 & LLM-as-a-Judge Evaluation Report",
        "",
        f"- **Judge Backend:** `{report['backend']}` (`{report['judge_model']}`)",
        f"- **Stratified Judge Subset:** `N = {report['judge_subset_size']}` (`seed={report['seed']}`)",
        "",
        "## 1. Overall Results Across Experiments",
        "",
        "| Experiment | N | Entity P ↑ | Entity R ↑ | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) ↑ | Factuality (1–5) ↑ | Clarity (1–5) ↑ | Judge Avg ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["summary"]:
        lines.append(
            f"| `{r['experiment']}` | {r['n_total']} | {r['entity_precision']:.2f} | "
            f"{r['entity_recall']:.2f} | **{r['entity_f1']:.2f}** | {r['year_f1']:.2f} | "
            f"{r['halluc_rate']:.2f}% | {r['visual_faithfulness']:.2f} | "
            f"{r['historical_factuality']:.2f} | {r['blind_clarity']:.2f} | **{r['judge_overall']:.2f}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Breakdown by Document Type (`Picture Book` vs. `SGK`)",
            "",
            "| Experiment | Doc Type | N | Entity F1 ↑ | Halluc Rate ↓ | Judge Avg (1–5) ↑ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in report["by_doc_type"]:
        lines.append(
            f"| `{s['experiment']}` | `{s['doc_type']}` | {s['n']} | "
            f"{s['entity_f1']:.2f} | {s['halluc_rate']:.2f}% | {s['judge_overall']:.2f} |"
        )

    lines.extend(["", "## 3. Sample Qualitative Judge Rationales", ""])
    for exp_name, items in report["samples"].items():
        lines.append(f"### `{exp_name}`")
        for item in items[:3]:
            j = item["judge"]
            lines.append(
                f"- **{item['sample_id']}** ({item['doc_type']}): "
                f"Visual={j['visual_faithfulness']}/5, Factuality={j['historical_factuality']}/5, "
                f"Clarity={j['blind_listening_clarity']}/5 — *{j['rationale']}*"
            )
        lines.append("")

    (output_dir / "tai_judge_eval.md").write_text("\n".join(lines), encoding="utf-8")

    # LaTeX booktabs table for ACL Short Paper
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Exp.} & \textbf{Ent. F1} $\uparrow$ & \textbf{Halluc.} $\downarrow$ & \textbf{Vis.} $\uparrow$ & \textbf{Fact.} $\uparrow$ & \textbf{Clar.} $\uparrow$ \\",
        r"\midrule",
    ]
    for r in report["summary"]:
        name_tex = r["experiment"].replace("_", r"\_")
        tex_lines.append(
            f"{name_tex} & {r['entity_f1']:.1f} & {r['halluc_rate']:.1f}\\% & "
            f"{r['visual_faithfulness']:.2f} & {r['historical_factuality']:.2f} & {r['blind_clarity']:.2f} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Historical Entity F1, Hallucinated Entity Rate, and LLM-as-a-Judge scores (1--5) on the Vietnamese History test set.}",
            r"\label{tab:tai_judge_eval}",
            r"\end{table}",
        ]
    )
    (output_dir / "tai_judge_eval.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # Appendix Rubric Document
    appendix_md = (
        "# Appendix: LLM-as-a-Judge Evaluation Protocol & Rubric\n\n"
        "To complement n-gram (`ROUGE-L`, `BLEU-4`, `CIDEr`) and embedding (`BERTScore`) metrics, "
        "we evaluate historical factuality and blind-listening quality using an LLM-as-a-Judge protocol "
        "over a stratified test subset (`seed=42`, balanced between *Picture Books* and *SGK* textbooks).\n\n"
        "## System Prompt & 1–5 Scoring Rubric\n\n"
        "```text\n"
        f"{JUDGE_SYSTEM_PROMPT}\n"
        "```\n"
    )
    (output_dir / "tai_judge_rubric_appendix.md").write_text(appendix_md, encoding="utf-8")

    # Publication-ready Matplotlib chart
    _try_plot_judge_chart(report, output_dir / "charts" / "tai_judge_entity_comparison.png")


def _try_plot_judge_chart(report: Dict[str, Any], chart_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return

    rows = report.get("summary", [])
    if not rows:
        return

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["experiment"] for r in rows]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)

    # Panel A: Entity F1 & Hallucination Rate
    w = 0.35
    ef1 = [r["entity_f1"] for r in rows]
    hal = [r["halluc_rate"] for r in rows]
    ax1.bar(x - w / 2, ef1, width=w, label="Entity F1 (%) ↑", color="#2563eb")
    ax1.bar(x + w / 2, hal, width=w, label="Hallucination Rate (%) ↓", color="#ef4444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Historical Entity Alignment vs. Hallucination")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: LLM-as-a-Judge 3 Criteria (1-5)
    w2 = 0.25
    vf = [r["visual_faithfulness"] for r in rows]
    hf = [r["historical_factuality"] for r in rows]
    cl = [r["blind_clarity"] for r in rows]
    ax2.bar(x - w2, vf, width=w2, label="Visual Faithfulness", color="#0ea5e9")
    ax2.bar(x, hf, width=w2, label="Historical Factuality", color="#10b981")
    ax2.bar(x + w2, cl, width=w2, label="Blind Listening Clarity", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax2.set_ylim(0, 5.5)
    ax2.set_ylabel("Score (1–5)")
    ax2.set_title(f"LLM-as-a-Judge ({report['backend']})")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)


def _expand_pred_paths(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(Path(m) for m in matched)
        else:
            p = Path(pat)
            if p.exists():
                paths.append(p)
    # Deduplicate preserving order
    seen: Set[Path] = set()
    uniq: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Historical Entity F1 & LLM-as-a-Judge Evaluator (Track D — Tài)"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--all-preds",
        nargs="+",
        required=True,
        help="Prediction JSON paths or globs (e.g. outputs/preds_*.json)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="heuristic",
        choices=["heuristic", "gemini", "openai"],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--judge-samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rate-limit-s", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_files = _expand_pred_paths(args.all_preds)
    if not pred_files:
        raise SystemExit(f"No matching prediction files for: {args.all_preds}")
    report = evaluate_predictions(
        pred_files=pred_files,
        manifest_path=args.manifest,
        backend=args.backend,
        model=args.model,
        judge_samples=args.judge_samples,
        seed=args.seed,
        output_dir=args.output_dir,
        rate_limit_s=args.rate_limit_s,
    )
    print(f"[judge_eval] Evaluated {len(pred_files)} experiment(s) -> {args.output_dir}")
    for r in report["summary"]:
        print(
            f"  - {r['experiment']}: EntityF1={r['entity_f1']:.2f}%, "
            f"Halluc={r['halluc_rate']:.2f}%, JudgeAvg={r['judge_overall']:.2f}/5"
        )


if __name__ == "__main__":
    main()
