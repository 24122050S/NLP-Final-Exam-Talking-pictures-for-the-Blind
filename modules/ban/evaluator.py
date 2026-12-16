"""Master Automatic Evaluation & Error Analysis Suite (Bản — Track B, modules/ban/evaluator.py).

Evaluates ANY number of prediction files (`outputs/preds_*.json` from B0 Tài, B1/E1 Đạt,
E2/E3 Bản) simultaneously on the exact same frozen Test split (plus optional Gold Test Subset)
and produces publication-ready ACL Short Paper artifacts:

Metrics computed (pure Python / PyTorch, zero Java/pycocoevalcap headaches):
1. ROUGE-L (F1, Vietnamese word-tokenized LCS)
2. BLEU-1, BLEU-2, BLEU-4 (smoothed corpus BLEU with brevity penalty)
3. METEOR (unigram F_mean with chunk fragmentation penalty, Vietnamese-native)
4. CIDEr-D (Vedantam et al. 2015 TF-IDF n-gram 1..4 cosine similarity + Gaussian length penalty)
5. BERTScore F1 (multilingual `xlm-roberta-base`, optional via `--with-bertscore` on GPU)
6. Historical Entity F1 & OCR Token Recall (measuring historical factuality & grounding)
7. 4-gram Repetition Rate, Average Word Count, Uncertainty Trigger Rate, Latency Mean/p50 (ms)

Breakdowns exported:
- Overall Test | Picture Book | SGK | Has-OCR-Text | Optional Gold Test Subset

Outputs:
- `reports/ban_ablation_results.json`
- `reports/ban_ablation_table.md`
- `reports/ban_ablation_table.tex`  (ACL Short Paper LaTeX table)
- `reports/ban_error_analysis.md`   (Automatic Before vs After qualitative Error Analysis)

Usage:
    python modules/ban/evaluator.py --all-preds outputs/preds_*.json
    python modules/ban/evaluator.py --all-preds outputs/preds_b0_tai.json outputs/preds_e2_ban.json --with-bertscore
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import json
import math
from pathlib import Path
import re
import statistics
import sys
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ban.data_utils import DEFAULT_OCR_CACHE, load_manifest
from modules.ban.factuality_filter import (
    compute_ngram_repetition_ratio,
    extract_salient_ocr_tokens,
    extract_years,
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_PROPER_PHRASE_RE = re.compile(
    r"\b(?:[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+(?:\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+){1,4})\b"
)


def tokenize_vi(text: str) -> List[str]:
    """Normalize NFC and tokenize Vietnamese text into lowercase words/numbers."""
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    return _TOKEN_RE.findall(nfc)


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Space-optimized LCS length (O(min(len(a), len(b))) memory)."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-L F1 score on Vietnamese word tokens."""
    ref_toks = tokenize_vi(reference)
    hyp_toks = tokenize_vi(hypothesis)
    if not ref_toks or not hyp_toks:
        return 0.0
    lcs = _lcs_length(ref_toks, hyp_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(hyp_toks)
    rec = lcs / len(ref_toks)
    return (2.0 * prec * rec) / (prec + rec)


def _count_ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(
    references: Sequence[str],
    hypotheses: Sequence[str],
    max_n: int = 4,
) -> Dict[str, float]:
    """Compute corpus-level BLEU-1..4 with Chen & Cherry smoothing (+1 for higher n-grams)."""
    clipped = [0] * max_n
    totals = [0] * max_n
    ref_len_total = 0
    hyp_len_total = 0

    for ref, hyp in zip(references, hypotheses):
        r_toks = tokenize_vi(ref)
        h_toks = tokenize_vi(hyp)
        ref_len_total += len(r_toks)
        hyp_len_total += len(h_toks)
        for n in range(1, max_n + 1):
            r_cnt = _count_ngrams(r_toks, n)
            h_cnt = _count_ngrams(h_toks, n)
            totals[n - 1] += sum(h_cnt.values())
            clipped[n - 1] += sum(min(c, r_cnt[ng]) for ng, c in h_cnt.items())

    if hyp_len_total == 0:
        return {f"bleu_{n}": 0.0 for n in range(1, max_n + 1)}

    bp = 1.0 if hyp_len_total > ref_len_total else math.exp(1.0 - (ref_len_total / max(hyp_len_total, 1)))
    precisions: List[float] = []
    for n in range(max_n):
        if clipped[n] == 0:
            p = (clipped[n] + 1.0) / (totals[n] + 1.0)
        else:
            p = clipped[n] / max(totals[n], 1)
        precisions.append(max(p, 1e-12))

    out: Dict[str, float] = {}
    for k in range(1, max_n + 1):
        geo_mean = math.exp(sum(math.log(precisions[i]) for i in range(k)) / k)
        out[f"bleu_{k}"] = bp * geo_mean
    return out


def compute_meteor_sentence(reference: str, hypothesis: str, alpha: float = 0.9) -> float:
    """Vietnamese-native METEOR (unigram weighted F_mean with fragmentation penalty)."""
    r_toks = tokenize_vi(reference)
    h_toks = tokenize_vi(hypothesis)
    if not r_toks or not h_toks:
        return 0.0

    # Greedy 1-to-1 alignment preserving earliest reference indices
    ref_positions: Dict[str, List[int]] = defaultdict(list)
    for idx, tok in enumerate(r_toks):
        ref_positions[tok].append(idx)

    matched_pairs: List[Tuple[int, int]] = []
    used_ref: set = set()
    for h_idx, tok in enumerate(h_toks):
        for r_idx in ref_positions.get(tok, []):
            if r_idx not in used_ref:
                used_ref.add(r_idx)
                matched_pairs.append((h_idx, r_idx))
                break

    m = len(matched_pairs)
    if m == 0:
        return 0.0

    prec = m / len(h_toks)
    rec = m / len(r_toks)
    denom = alpha * prec + (1.0 - alpha) * rec
    f_mean = (prec * rec) / denom if denom > 0 else 0.0

    # Count contiguous chunks
    chunks = 1
    for i in range(1, m):
        if not (
            matched_pairs[i][0] == matched_pairs[i - 1][0] + 1
            and matched_pairs[i][1] == matched_pairs[i - 1][1] + 1
        ):
            chunks += 1
    frag = chunks / m
    penalty = 0.5 * (frag ** 3)
    return f_mean * (1.0 - penalty)


def compute_cider_d(
    references: Sequence[str],
    hypotheses: Sequence[str],
    n_max: int = 4,
    sigma: float = 6.0,
    adaptive_sigma: bool = True,
) -> Tuple[float, List[float]]:
    """Compute corpus & per-sample CIDEr-D (Vedantam et al., 2015) scaled in [0, 10].

    When `adaptive_sigma=True`, scales Gaussian length penalty `sigma_eff = max(sigma, 0.25 * len(ref))`
    so dense long-form Vietnamese descriptions (~340 words) are penalized proportionally rather
    than collapsing to 0.0 on normal ±30-word variance.
    """
    num_docs = len(references)
    if num_docs == 0:
        return 0.0, []

    ref_tok_list = [tokenize_vi(r) for r in references]
    hyp_tok_list = [tokenize_vi(h) for h in hypotheses]

    # Document frequency across all reference captions
    doc_freq: Counter = Counter()
    ref_ngram_counts: List[List[Counter]] = []
    for r_toks in ref_tok_list:
        per_n: List[Counter] = []
        seen_in_doc: set = set()
        for n in range(1, n_max + 1):
            cnt = _count_ngrams(r_toks, n)
            per_n.append(cnt)
            seen_in_doc.update(cnt.keys())
        for ng in seen_in_doc:
            doc_freq[ng] += 1
        ref_ngram_counts.append(per_n)

    log_n_docs = math.log(max(float(num_docs), 1.0))

    def build_tfidf(cnt: Counter) -> Tuple[Dict[Tuple[str, ...], float], float]:
        vec: Dict[Tuple[str, ...], float] = {}
        norm_sq = 0.0
        for ng, tf in cnt.items():
            df = doc_freq.get(ng, 0)
            idf = max(0.0, log_n_docs - math.log(max(df, 1))) if num_docs > 1 else 1.0
            w = float(tf) * idf
            vec[ng] = w
            norm_sq += w * w
        return vec, math.sqrt(norm_sq)

    per_sample_scores: List[float] = []
    for idx in range(num_docs):
        r_toks = ref_tok_list[idx]
        h_toks = hyp_tok_list[idx]
        delta_len = len(h_toks) - len(r_toks)
        sigma_eff = max(sigma, 0.25 * len(r_toks)) if adaptive_sigma else sigma
        len_penalty = math.exp(-(delta_len * delta_len) / (2.0 * sigma_eff * sigma_eff)) if sigma_eff > 0 else 1.0

        n_scores: List[float] = []
        for n in range(1, n_max + 1):
            r_cnt = ref_ngram_counts[idx][n - 1]
            h_cnt = _count_ngrams(h_toks, n)
            r_vec, r_norm = build_tfidf(r_cnt)
            h_vec, h_norm = build_tfidf(h_cnt)
            if r_norm == 0.0 or h_norm == 0.0:
                n_scores.append(0.0)
                continue
            dot = 0.0
            for ng, h_w in h_vec.items():
                if ng in r_vec:
                    dot += min(h_w, r_vec[ng]) * r_vec[ng]
            n_scores.append((dot / (r_norm * h_norm)) * len_penalty)

        # Standard CIDEr scale multiplies average cosine similarity by 10.0
        per_sample_scores.append(10.0 * (sum(n_scores) / n_max))

    mean_score = sum(per_sample_scores) / num_docs
    return mean_score, per_sample_scores


def extract_historical_entities(text: str) -> set:
    """Extract Vietnamese historical entities (4-digit/TCN years + multi-word proper names)."""
    nfc = unicodedata.normalize("NFC", text or "")
    entities: set = set()
    for yr in extract_years(nfc):
        entities.add(yr.lower())
    for m in _PROPER_PHRASE_RE.findall(nfc):
        norm = _strip_accents(m).lower().strip()
        if len(norm) >= 5 and norm not in ("hinh anh", "trang tai lieu", "bo cuc", "tong the", "phan tren"):
            entities.add(norm)
    return entities


def compute_entity_f1(reference: str, hypothesis: str) -> float:
    """Compute F1 overlap on extracted historical years & Vietnamese proper names."""
    ref_e = extract_historical_entities(reference)
    hyp_e = extract_historical_entities(hypothesis)
    if not ref_e and not hyp_e:
        return 1.0
    if not ref_e or not hyp_e:
        return 0.0
    inter = len(ref_e & hyp_e)
    if inter == 0:
        return 0.0
    prec = inter / len(hyp_e)
    rec = inter / len(ref_e)
    return (2.0 * prec * rec) / (prec + rec)


def compute_ocr_recall(ocr_text: str, hypothesis: str) -> Optional[float]:
    """Measure fraction of salient OCR tokens reflected in the generated caption."""
    salient = extract_salient_ocr_tokens(ocr_text)
    if len(salient) < 2:
        return None
    hyp_toks = set(tokenize_vi(hypothesis))
    hyp_noacc = {_strip_accents(t) for t in hyp_toks}
    hits = sum(1 for t in salient if (t in hyp_toks or _strip_accents(t) in hyp_noacc))
    return hits / len(salient)


def compute_bertscore_batch(
    references: Sequence[str],
    hypotheses: Sequence[str],
    model_type: str = "xlm-roberta-base",
) -> Optional[Tuple[float, List[float]]]:
    """Compute multilingual BERTScore F1 (requires `bert-score` package; best run on GPU)."""
    try:
        from bert_score import score as bert_score_fn
        import torch
    except ImportError:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, f1 = bert_score_fn(
        list(hypotheses),
        list(references),
        model_type=model_type,
        lang="vi",
        device=device,
        verbose=False,
        batch_size=16 if device == "cuda" else 4,
    )
    vals = [float(x) for x in f1.tolist()]
    return sum(vals) / max(len(vals), 1), vals


def evaluate_prediction_subset(
    rows: Sequence[Dict[str, Any]],
    with_bertscore: bool = False,
    bertscore_model: str = "xlm-roberta-base",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a list of aligned (reference, prediction, metadata) records."""
    if not rows:
        return {"count": 0}, []

    refs = [r["reference"] for r in rows]
    hyps = [r["prediction"] for r in rows]

    bleu = compute_corpus_bleu(refs, hyps, max_n=4)
    cider_mean, cider_per = compute_cider_d(refs, hyps)

    rouge_l_list: List[float] = []
    meteor_list: List[float] = []
    entity_f1_list: List[float] = []
    ocr_rec_list: List[float] = []
    rep_list: List[float] = []
    word_lens: List[int] = []
    latencies: List[float] = []
    uncertain_count = 0

    bert_mean: Optional[float] = None
    bert_per: Optional[List[float]] = None
    if with_bertscore:
        bs_res = compute_bertscore_batch(refs, hyps, model_type=bertscore_model)
        if bs_res is not None:
            bert_mean, bert_per = bs_res

    per_sample: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        rl = compute_rouge_l(r["reference"], r["prediction"])
        mt = compute_meteor_sentence(r["reference"], r["prediction"])
        ef1 = compute_entity_f1(r["reference"], r["prediction"])
        orec = compute_ocr_recall(r.get("ocr_text", ""), r["prediction"])
        rep = compute_ngram_repetition_ratio(r["prediction"], n=4)
        wlen = len((r["prediction"] or "").split())
        lat = float(r.get("latency_ms") or 0.0)
        unc = bool(r.get("is_uncertain", False))

        rouge_l_list.append(rl)
        meteor_list.append(mt)
        entity_f1_list.append(ef1)
        if orec is not None:
            ocr_rec_list.append(orec)
        rep_list.append(rep)
        word_lens.append(wlen)
        if lat > 0:
            latencies.append(lat)
        if unc:
            uncertain_count += 1

        per_sample.append(
            {
                "sample_id": r["sample_id"],
                "book": r["book"],
                "doc_type": r["doc_type"],
                "has_text": r.get("has_text", False),
                "rouge_l": round(rl, 4),
                "meteor": round(mt, 4),
                "cider": round(cider_per[idx], 4),
                "bertscore_f1": round(bert_per[idx], 4) if bert_per else None,
                "entity_f1": round(ef1, 4),
                "ocr_recall": round(orec, 4) if orec is not None else None,
                "repetition_4g": rep,
                "word_count": wlen,
                "confidence": r.get("confidence"),
                "is_uncertain": unc,
                "latency_ms": round(lat, 2),
                "reference": r["reference"],
                "prediction": r["prediction"],
                "ocr_text": r.get("ocr_text", ""),
            }
        )

    n = len(rows)
    metrics: Dict[str, Any] = {
        "count": n,
        "rouge_l": round(100.0 * sum(rouge_l_list) / n, 2),
        "bleu_1": round(100.0 * bleu["bleu_1"], 2),
        "bleu_2": round(100.0 * bleu["bleu_2"], 2),
        "bleu_4": round(100.0 * bleu["bleu_4"], 2),
        "meteor": round(100.0 * sum(meteor_list) / n, 2),
        "cider": round(cider_mean, 4),
        "bertscore_f1": round(100.0 * bert_mean, 2) if bert_mean is not None else None,
        "entity_f1": round(100.0 * sum(entity_f1_list) / n, 2),
        "ocr_recall": round(100.0 * sum(ocr_rec_list) / len(ocr_rec_list), 2) if ocr_rec_list else None,
        "rep_4g_pct": round(100.0 * sum(rep_list) / n, 2),
        "avg_words": round(sum(word_lens) / n, 1),
        "uncertain_pct": round(100.0 * uncertain_count / n, 2),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
    }
    return metrics, per_sample


def infer_experiment_label(path: Path) -> str:
    stem = path.stem.lower()
    mapping = {
        "preds_b0_tai": "B0: Zero-Shot Pretrained VLM",
        "preds_b0_qwen25vl_zeroshot": "B0: Zero-Shot Qwen2.5-VL-3B",
        "preds_b1_dat": "B1: Standard QLoRA (Raw)",
        "preds_e1_dat": "E1: + Data Cleaning & Norm",
        "preds_e2_greedy_ablation": "E2-Greedy: Decoding Ablation",
        "preds_e2_ban": "E2: Qwen2.5-VL-3B Grounded",
        "preds_e3_ban": "E3: Qwen2-VL-2B Grounded",
    }
    for key, label in mapping.items():
        if key in stem:
            return label
    return path.stem


def format_markdown_report(all_results: Dict[str, Any]) -> str:
    """Render clean GitHub-flavored Markdown tables for overall & subset breakdowns."""
    lines: List[str] = [
        "# Track B (Bản) — Unified Ablation Evaluation Report",
        "",
        "## 1. Overall Test Split Results",
        "",
        "| Experiment | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | p50 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for exp_name, payload in all_results["experiments"].items():
        m = payload["overall"]
        bs = f"{m['bertscore_f1']:.2f}" if m.get("bertscore_f1") is not None else "—"
        orec = f"{m['ocr_recall']:.2f}" if m.get("ocr_recall") is not None else "—"
        lines.append(
            f"| {exp_name} | {m['count']} | {m['rouge_l']:.2f} | {m['bleu_4']:.2f} | "
            f"{m['meteor']:.2f} | {m['cider']:.3f} | {bs} | {m['entity_f1']:.2f} | "
            f"{orec} | {m['rep_4g_pct']:.2f}% | {m['latency_p50_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Breakdown by Document Type (`Picture Book` vs `SGK`) & `Has-OCR-Text`",
            "",
            "| Experiment | Slice | N | ROUGE-L ↑ | BLEU-4 ↑ | CIDEr-D ↑ | Entity F1 ↑ | OCR Rec ↑ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for exp_name, payload in all_results["experiments"].items():
        for sl_name in ("picture_book", "sgk", "has_text", "gold_test"):
            m = payload.get("slices", {}).get(sl_name)
            if not m or m.get("count", 0) == 0:
                continue
            orec = f"{m['ocr_recall']:.2f}" if m.get("ocr_recall") is not None else "—"
            lines.append(
                f"| {exp_name} | `{sl_name}` | {m['count']} | {m['rouge_l']:.2f} | "
                f"{m['bleu_4']:.2f} | {m['cider']:.3f} | {m['entity_f1']:.2f} | {orec} |"
            )

    return "\n".join(lines) + "\n"


def format_latex_table(all_results: Dict[str, Any]) -> str:
    """Export camera-ready ACL Short Paper LaTeX table (`\\resizebox{\\columnwidth}{!}`)."""
    rows_tex: List[str] = []
    for exp_name, payload in all_results["experiments"].items():
        m = payload["overall"]
        bs = f"{m['bertscore_f1']:.2f}" if m.get("bertscore_f1") is not None else "--"
        safe_name = exp_name.replace("&", r"\&").replace("_", r"\_")
        rows_tex.append(
            f"{safe_name} & {m['rouge_l']:.2f} & {m['bleu_4']:.2f} & {m['meteor']:.2f} & "
            f"{m['cider']:.3f} & {bs} & {m['entity_f1']:.2f} & {m['rep_4g_pct']:.1f}\\% \\\\"
        )

    body = "\n".join(rows_tex)
    return (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        "\\textbf{Experiment} & \\textbf{ROUGE-L} $\\uparrow$ & \\textbf{BLEU-4} $\\uparrow$ & "
        "\\textbf{METEOR} $\\uparrow$ & \\textbf{CIDEr-D} $\\uparrow$ & \\textbf{BERTScore} $\\uparrow$ & "
        "\\textbf{Entity F1} $\\uparrow$ & \\textbf{Rep-4g} $\\downarrow$ \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\caption{Unified ablation results on the book-level held-out Test split of Vietnamese historical figures.}\n"
        "\\label{tab:main-ablation}\n"
        "\\end{table*}\n"
    )


def format_error_analysis_markdown(
    per_exp_samples: Dict[str, List[Dict[str, Any]]],
    top_k: int = 5,
) -> str:
    """Automatically generate Before vs After qualitative Error Analysis report."""
    exp_names = list(per_exp_samples.keys())
    lines: List[str] = [
        "# Track B (Bản) — Qualitative Error Analysis (Before vs After)",
        "",
    ]
    if not exp_names:
        return "\n".join(lines)

    base_name = exp_names[0]
    best_name = exp_names[-1]
    base_map = {r["sample_id"]: r for r in per_exp_samples[base_name]}
    best_map = {r["sample_id"]: r for r in per_exp_samples[best_name]}
    common_ids = [sid for sid in best_map if sid in base_map]

    # 1. Biggest improvements (best vs base)
    if len(exp_names) >= 2 and common_ids:
        diffs = []
        for sid in common_ids:
            delta_rl = best_map[sid]["rouge_l"] - base_map[sid]["rouge_l"]
            delta_ent = best_map[sid]["entity_f1"] - base_map[sid]["entity_f1"]
            diffs.append((delta_rl + 0.5 * delta_ent, sid))
        diffs.sort(reverse=True)

        lines.append(f"## 1. Top {min(top_k, len(diffs))} Most Improved Figures (`{base_name}` → `{best_name}`)")
        lines.append("")
        for rank, (_, sid) in enumerate(diffs[:top_k], start=1):
            b, g = base_map[sid], best_map[sid]
            lines.extend(
                [
                    f"### #{rank}. `{sid}` (`{g['book']}` — `{g['doc_type']}`)",
                    f"- **ROUGE-L:** `{b['rouge_l']:.3f}` → **`{g['rouge_l']:.3f}`** | **Entity F1:** `{b['entity_f1']:.3f}` → **`{g['entity_f1']:.3f}`**",
                    f"- **OCR Context (Sang):** `{(g['ocr_text'] or 'None')[:220]}`",
                    f"- **Reference (excerpt):** {g['reference'][:260]}...",
                    f"- **Before (`{base_name}`):** {b['prediction'][:260]}...",
                    f"- **After (`{best_name}`):** {g['prediction'][:260]}...",
                    "",
                ]
            )

    # 2. Hardest remaining failure cases on best model
    worst = sorted(per_exp_samples[best_name], key=lambda r: (r["rouge_l"] + 0.5 * r["entity_f1"]))[:top_k]
    lines.append(f"## 2. Top {len(worst)} Hardest Failure Cases (`{best_name}`)")
    lines.append("")
    for rank, g in enumerate(worst, start=1):
        lines.extend(
            [
                f"### #{rank}. `{g['sample_id']}` (`{g['book']}` — `{g['doc_type']}`)",
                f"- **ROUGE-L:** `{g['rouge_l']:.3f}` | **Entity F1:** `{g['entity_f1']:.3f}` | **Rep-4g:** `{g['repetition_4g']:.3f}` | **Uncertain:** `{g['is_uncertain']}`",
                f"- **OCR Context:** `{(g['ocr_text'] or 'None')[:220]}`",
                f"- **Reference (excerpt):** {g['reference'][:260]}...",
                f"- **Prediction:** {g['prediction'][:260]}...",
                "",
            ]
        )

    return "\n".join(lines)


def run_evaluation(
    pred_paths: Sequence[Path],
    manifest_path: Optional[Path] = None,
    gold_manifest_path: Optional[Path] = None,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    use_clean_reference: bool = True,
    with_bertscore: bool = False,
    out_dir: Path = PROJECT_ROOT / "reports",
) -> Dict[str, Any]:
    """Run full multi-experiment evaluation and export JSON/MD/LaTeX/Error-Analysis reports."""
    manifest = load_manifest(manifest_path=manifest_path, ocr_cache_path=ocr_cache_path)
    ref_by_sid = {r["sample_id"]: r for r in manifest}

    gold_sids: set = set()
    gold_ref_override: Dict[str, str] = {}
    if gold_manifest_path and gold_manifest_path.exists():
        for line in gold_manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            sid = g.get("sample_id")
            if sid:
                gold_sids.add(sid)
                cap = g.get("caption_gold") or g.get("caption_clean") or g.get("caption")
                if cap:
                    gold_ref_override[sid] = str(cap).strip()

    all_results: Dict[str, Any] = {
        "reference_type": "caption_clean" if use_clean_reference else "caption_raw",
        "with_bertscore": with_bertscore,
        "experiments": {},
    }
    per_exp_samples: Dict[str, List[Dict[str, Any]]] = {}

    for p in pred_paths:
        exp_label = infer_experiment_label(p)
        preds = json.loads(p.read_text(encoding="utf-8"))

        aligned: List[Dict[str, Any]] = []
        for row in preds:
            sid = row.get("sample_id") or row.get("image_id")
            if sid not in ref_by_sid:
                continue
            mrec = ref_by_sid[sid]
            ref_text = mrec["caption_clean"] if use_clean_reference else mrec["caption_raw"]
            aligned.append(
                {
                    "sample_id": sid,
                    "book": mrec["book"],
                    "doc_type": mrec["doc_type"],
                    "has_text": mrec.get("has_text", False),
                    "ocr_text": mrec.get("ocr_text", ""),
                    "reference": ref_text,
                    "prediction": str(row.get("prediction") or "").strip(),
                    "confidence": row.get("confidence"),
                    "is_uncertain": row.get("is_uncertain", False),
                    "latency_ms": row.get("latency_ms", 0.0),
                }
            )

        overall_metrics, per_sample = evaluate_prediction_subset(
            aligned, with_bertscore=with_bertscore
        )
        per_exp_samples[exp_label] = per_sample

        # Slice breakdowns
        slices: Dict[str, Any] = {}
        pb_rows = [r for r in aligned if r["doc_type"] != "SGK"]
        sgk_rows = [r for r in aligned if r["doc_type"] == "SGK"]
        ht_rows = [r for r in aligned if r["has_text"]]

        if pb_rows:
            slices["picture_book"], _ = evaluate_prediction_subset(pb_rows, with_bertscore=False)
        if sgk_rows:
            slices["sgk"], _ = evaluate_prediction_subset(sgk_rows, with_bertscore=False)
        if ht_rows:
            slices["has_text"], _ = evaluate_prediction_subset(ht_rows, with_bertscore=False)
        if gold_sids:
            gold_rows = []
            for r in aligned:
                if r["sample_id"] in gold_sids:
                    gr = dict(r)
                    if r["sample_id"] in gold_ref_override:
                        gr["reference"] = gold_ref_override[r["sample_id"]]
                    gold_rows.append(gr)
            if gold_rows:
                slices["gold_test"], _ = evaluate_prediction_subset(gold_rows, with_bertscore=with_bertscore)

        all_results["experiments"][exp_label] = {
            "source_file": str(p),
            "overall": overall_metrics,
            "slices": slices,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ban_ablation_results.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "ban_ablation_table.md").write_text(
        format_markdown_report(all_results), encoding="utf-8"
    )
    (out_dir / "ban_ablation_table.tex").write_text(
        format_latex_table(all_results), encoding="utf-8"
    )
    (out_dir / "ban_error_analysis.md").write_text(
        format_error_analysis_markdown(per_exp_samples), encoding="utf-8"
    )
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Evaluation Suite for Track B & Full Team Ablation.")
    parser.add_argument(
        "--all-preds",
        nargs="+",
        required=True,
        help="Prediction JSON files or globs (e.g., outputs/preds_*.json).",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--gold-manifest", type=Path, default=PROJECT_ROOT / "data" / "gold_test_subset.jsonl")
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--raw-reference", action="store_true")
    parser.add_argument("--with-bertscore", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    resolved_paths: List[Path] = []
    for pattern in args.all_preds:
        matches = sorted(glob.glob(pattern))
        if matches:
            resolved_paths.extend(Path(m) for m in matches)
        else:
            p = Path(pattern)
            if p.exists():
                resolved_paths.append(p)

    if not resolved_paths:
        raise FileNotFoundError(f"No prediction JSON files matched: {args.all_preds}")

    res = run_evaluation(
        pred_paths=resolved_paths,
        manifest_path=args.manifest,
        gold_manifest_path=args.gold_manifest,
        ocr_cache_path=args.ocr_cache,
        use_clean_reference=not args.raw_reference,
        with_bertscore=args.with_bertscore,
        out_dir=args.out_dir,
    )
    print(format_markdown_report(res))


if __name__ == "__main__":
    main()
