"""OCR-Gated Selective Routing (`E4-Selective`) & Paired Bootstrap Significance Tests.

Implements two bonus-point scientific improvements directly grounded in Error Analysis:
1. `E4-Selective` (`outputs/preds_e4_selective.json`):
   Deterministic input-gated routing driven purely by Track C's `OCRSafetyPlugin` cache
   (`outputs/ocr_cache_all.json`, ZERO label/test leakage):
     - `has_text == True`  (94/236 figs) -> Route to `E2` (OCR + Context Grounded 3B)
     - `has_text == False` (142/236 figs) -> Route to `E1` (Cleaned Image-Only 3B)
   Evaluated identically on Test (N=236), Human-Verified Gold-60, and Gemini Judge (N=50).

2. Paired Bootstrap Resampling Significance Test (`B = 1,000`, `seed = 42`):
   Computes two-sided p-values and 95% confidence intervals on per-sample ROUGE-L, METEOR,
   Entity F1 (N=236) and Gemini Judge Avg (N=50) for key ablation progressions:
     - `B1` vs `B0 (Qwen2.5-3B)`     (effect of QLoRA fine-tuning)
     - `E1` vs `B1`                   (effect of data cleaning)
     - `E2` vs `B0 (Qwen2.5-3B)`     (effect of grounded fine-tuning)
     - `E4-Selective` vs `B0` / `B1` / `E1` / `E2`

Exports:
- `outputs/preds_e4_selective.json`
- `reports/ablation_significance_and_selective.json`
- `reports/ablation_significance_and_selective.md`

Usage:
    python modules/ban/selective_routing_and_stats.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ban.data_utils import DEFAULT_OCR_CACHE, load_manifest
from modules.ban.evaluator import evaluate_prediction_subset

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.jsonl"
GOLD_PATH = PROJECT_ROOT / "data" / "gold_test_subset.jsonl"
JUDGE_JSON = PROJECT_ROOT / "reports" / "tai_judge_eval.json"

OUT_PREDS = PROJECT_ROOT / "outputs" / "preds_e4_selective.json"
OUT_JSON = PROJECT_ROOT / "reports" / "ablation_significance_and_selective.json"
OUT_MD = PROJECT_ROOT / "reports" / "ablation_significance_and_selective.md"


def paired_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test for delta = mean(B) - mean(A) with 95% CI and two-sided p-value."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    obs_delta = sum(diffs) / n
    rng = random.Random(seed)
    boot_deltas: List[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_deltas.append(s)
        if s >= 0.0:
            ge_zero += 1
        if s <= 0.0:
            le_zero += 1
    boot_deltas.sort()
    ci_low = boot_deltas[int(0.025 * n_resamples)]
    ci_high = boot_deltas[min(n_resamples - 1, int(0.975 * n_resamples))]
    # Two-sided bootstrap p-value (using percentile-centered test)
    p_two = min(1.0, 2.0 * min(ge_zero, le_zero) / float(n_resamples))
    return {
        "n": n,
        "mean_a": round(sum(vals_a) / n, 4),
        "mean_b": round(sum(vals_b) / n, 4),
        "delta": round(obs_delta, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "p_value": round(p_two, 4),
        "significant_05": p_two < 0.05,
        "significant_01": p_two < 0.01,
    }


def build_e4_selective(
    e1_rows: List[Dict[str, Any]],
    e2_rows: List[Dict[str, Any]],
    ref_by_sid: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    e1_map = {r["sample_id"]: r for r in e1_rows}
    e2_map = {r["sample_id"]: r for r in e2_rows}
    routed: List[Dict[str, Any]] = []
    counts = {"routed_to_e2_has_text": 0, "routed_to_e1_no_text": 0}
    for r in e1_rows:
        sid = r["sample_id"]
        has_text = bool((ref_by_sid[sid].get("ocr_text") or "").strip())
        src = e2_map[sid] if has_text else e1_map[sid]
        out_row = dict(src)
        out_row["routed_from"] = "e2_ban" if has_text else "e1_dat"
        out_row["routing_gate"] = "ocr_has_text"
        routed.append(out_row)
        if has_text:
            counts["routed_to_e2_has_text"] += 1
        else:
            counts["routed_to_e1_no_text"] += 1
    return routed, counts


def main() -> int:
    manifest = load_manifest(MANIFEST_PATH, DEFAULT_OCR_CACHE)
    ref_by_sid = {r["sample_id"]: r for r in manifest}
    gold_rows = [json.loads(l) for l in GOLD_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_ref = {r["sample_id"]: r["caption_gold"] for r in gold_rows}

    pred_paths = {
        "B0_Qwen25_3B": PROJECT_ROOT / "outputs" / "preds_b0_qwen25vl_zeroshot.json",
        "B0_Qwen2_2B_Tai": PROJECT_ROOT / "outputs" / "preds_b0_tai.json",
        "B1_Raw_Dat": PROJECT_ROOT / "outputs" / "preds_b1_dat.json",
        "E1_Clean_Dat": PROJECT_ROOT / "outputs" / "preds_e1_dat.json",
        "E2_Grounded_Ban": PROJECT_ROOT / "outputs" / "preds_e2_ban.json",
        "E3_Grounded2B_Ban": PROJECT_ROOT / "outputs" / "preds_e3_ban.json",
    }
    loaded = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in pred_paths.items()}

    e4_rows, route_counts = build_e4_selective(loaded["E1_Clean_Dat"], loaded["E2_Grounded_Ban"], ref_by_sid)
    OUT_PREDS.write_text(json.dumps(e4_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded["E4_Selective"] = e4_rows

    # Evaluate all 7 systems on Test N=236 and Gold-60 & extract aligned per-sample scores
    per_sample_by_exp: Dict[str, Dict[str, Dict[str, float]]] = {}
    summary_by_exp: Dict[str, Dict[str, Any]] = {}

    for exp_key, rows in loaded.items():
        aligned = []
        gold_aligned = []
        for r in rows:
            sid = r["sample_id"]
            m = ref_by_sid[sid]
            item = {
                "sample_id": sid,
                "book": m["book"],
                "doc_type": m["doc_type"],
                "has_text": bool((m.get("ocr_text") or "").strip()),
                "ocr_text": m.get("ocr_text") or "",
                "reference": m["caption_clean"],
                "prediction": r.get("prediction", ""),
                "confidence": float(r.get("confidence", 0.0)),
                "is_uncertain": bool(r.get("is_uncertain", False)),
                "latency_ms": float(r.get("latency_ms", 0.0)),
            }
            aligned.append(item)
            if sid in gold_ref:
                gi = dict(item)
                gi["reference"] = gold_ref[sid]
                gold_aligned.append(gi)

        overall, per_s = evaluate_prediction_subset(aligned, with_bertscore=False)
        gold_m, _ = evaluate_prediction_subset(gold_aligned, with_bertscore=False)
        summary_by_exp[exp_key] = {"overall": overall, "gold_60": gold_m}
        per_sample_by_exp[exp_key] = {
            x["sample_id"]: {
                "rouge_l": x["rouge_l"] * 100.0,
                "meteor": x["meteor"] * 100.0,
                "entity_f1": x["entity_f1"] * 100.0,
            }
            for x in per_s
        }

    # Exact Gemini Judge (N=50) evaluation for E4-Selective (directly routed from verified E1 & E2 judgments)
    tj = json.loads(JUDGE_JSON.read_text(encoding="utf-8"))
    judge_map_key = {
        "B0_Qwen25_3B": "b0_qwen25vl_zeroshot",
        "B0_Qwen2_2B_Tai": "b0_tai",
        "B1_Raw_Dat": "b1_dat",
        "E1_Clean_Dat": "e1_dat",
        "E2_Grounded_Ban": "e2_ban",
        "E3_Grounded2B_Ban": "e3_ban",
    }
    judge_per_sid: Dict[str, Dict[str, Dict[str, float]]] = {}
    for exp_key, jkey in judge_map_key.items():
        judge_per_sid[exp_key] = {
            r["sample_id"]: {
                "overall": float(r["judge"]["overall"]),
                "visual": float(r["judge"]["visual_faithfulness"]),
                "factuality": float(r["judge"]["historical_factuality"]),
                "clarity": float(r["judge"]["blind_listening_clarity"]),
            }
            for r in tj["samples"][jkey]
            if r.get("judge")
        }

    # Construct E4-Selective exact Judge scores on the exact same 50 stratified IDs
    e4_judge: Dict[str, Dict[str, float]] = {}
    for sid in sorted(judge_per_sid["E1_Clean_Dat"].keys()):
        has_text = bool((ref_by_sid[sid].get("ocr_text") or "").strip())
        e4_judge[sid] = dict(judge_per_sid["E2_Grounded_Ban" if has_text else "E1_Clean_Dat"][sid])
    judge_per_sid["E4_Selective"] = e4_judge

    judge_summary: Dict[str, Dict[str, float]] = {}
    for exp_key, jdict in judge_per_sid.items():
        judge_summary[exp_key] = {
            "n": len(jdict),
            "visual": round(statistics.mean(v["visual"] for v in jdict.values()), 2),
            "factuality": round(statistics.mean(v["factuality"] for v in jdict.values()), 2),
            "clarity": round(statistics.mean(v["clarity"] for v in jdict.values()), 2),
            "overall": round(statistics.mean(v["overall"] for v in jdict.values()), 2),
        }

    # Also compute Track D Hallucination Rate for E4-Selective from tai_judge_eval.json per-sample entity stats
    e1_ent_rows = {r["sample_id"]: r for r in tj["samples"]["e1_dat"]}
    e2_ent_rows = {r["sample_id"]: r for r in tj["samples"]["e2_ban"]}
    e4_halluc_vals = []
    e4_ent_f1_vals = []
    for sid in sorted(e1_ent_rows.keys()):
        has_text = bool((ref_by_sid[sid].get("ocr_text") or "").strip())
        src = e2_ent_rows[sid] if has_text else e1_ent_rows[sid]
        e4_halluc_vals.append(float(src["hallucinated_entity_rate"]))
        e4_ent_f1_vals.append(float(src["entity_f1"]))
    judge_summary["E4_Selective"]["track_d_entity_f1"] = round(statistics.mean(e4_ent_f1_vals), 2)
    judge_summary["E4_Selective"]["track_d_halluc_rate"] = round(statistics.mean(e4_halluc_vals), 2)

    # Paired Bootstrap Significance Tests (B = 1,000, seed = 42)
    common_test_ids = sorted(per_sample_by_exp["E1_Clean_Dat"].keys())
    common_judge_ids = sorted(judge_per_sid["E1_Clean_Dat"].keys())

    pairs = [
        ("B0_Qwen25_3B", "B1_Raw_Dat", "QLoRA Fine-Tuning (B0 -> B1)"),
        ("B1_Raw_Dat", "E1_Clean_Dat", "Data Cleaning (B1 -> E1)"),
        ("B0_Qwen25_3B", "E2_Grounded_Ban", "Grounded QLoRA (B0 -> E2)"),
        ("E2_Grounded_Ban", "E4_Selective", "Selective Routing vs E2 (E2 -> E4-Sel)"),
        ("E1_Clean_Dat", "E4_Selective", "Selective Routing vs E1 (E1 -> E4-Sel)"),
        ("B0_Qwen25_3B", "E4_Selective", "Full Pipeline vs Zero-Shot (B0 -> E4-Sel)"),
    ]

    bootstrap_results: List[Dict[str, Any]] = []
    for exp_a, exp_b, desc in pairs:
        entry: Dict[str, Any] = {"comparison": desc, "exp_a": exp_a, "exp_b": exp_b, "metrics": {}}
        for metric in ("rouge_l", "meteor", "entity_f1"):
            va = [per_sample_by_exp[exp_a][sid][metric] for sid in common_test_ids]
            vb = [per_sample_by_exp[exp_b][sid][metric] for sid in common_test_ids]
            entry["metrics"][metric] = paired_bootstrap(va, vb, n_resamples=1000, seed=42)
        ja = [judge_per_sid[exp_a][sid]["overall"] for sid in common_judge_ids]
        jb = [judge_per_sid[exp_b][sid]["overall"] for sid in common_judge_ids]
        entry["metrics"]["gemini_judge"] = paired_bootstrap(ja, jb, n_resamples=1000, seed=42)
        bootstrap_results.append(entry)

    payload = {
        "routing_counts": route_counts,
        "e4_selective_summary": {
            "overall_236": summary_by_exp["E4_Selective"]["overall"],
            "gold_60": summary_by_exp["E4_Selective"]["gold_60"],
            "judge_50": judge_summary["E4_Selective"],
        },
        "judge_summary_all": judge_summary,
        "paired_bootstrap_B1000": bootstrap_results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export clean Markdown report
    e4_ov = summary_by_exp["E4_Selective"]["overall"]
    e4_g = summary_by_exp["E4_Selective"]["gold_60"]
    e4_j = judge_summary["E4_Selective"]
    md = [
        "# OCR-Gated Selective Routing (`E4-Selective`) & Paired Bootstrap Significance Report",
        "",
        "## 1. `E4-Selective` (OCR-Gated Routing: `has_text=False -> E1`, `has_text=True -> E2`)",
        "",
        f"- **Routing Split (`N=236`):** `{route_counts['routed_to_e1_no_text']}` visual-only figures → `E1` (`image_only`) | `{route_counts['routed_to_e2_has_text']}` text-bearing figures → `E2` (`OCR+Context Grounded`).",
        f"- **Zero Test Leakage:** Gate uses solely Track C's input `OCRSafetyPlugin` output (`outputs/ocr_cache_all.json`).",
        "",
        "| System | R-L (236) | B-4 (236) | MET (236) | CIDEr (236) | Ent.F1 (236) | G60-MET | G60-EntF1 | Halluc (N=50) ↓ | Judge Visual | Judge Fact | Judge Clarity | **Judge Avg ↑** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, key in [
        ("`E1`: Cleaned QLoRA (Dat)", "E1_Clean_Dat"),
        ("`E2`: Grounded 3B (Ban)", "E2_Grounded_Ban"),
        ("**`E4-Selective`: OCR-Gated (Ours)**", "E4_Selective"),
    ]:
        ov = summary_by_exp[key]["overall"]
        g60 = summary_by_exp[key]["gold_60"]
        jg = judge_summary[key]
        h_rate = (
            jg["track_d_halluc_rate"]
            if key == "E4_Selective"
            else round(
                statistics.mean(float(r["hallucinated_entity_rate"]) for r in tj["samples"][judge_map_key[key]]),
                2,
            )
        )
        md.append(
            f"| {label} | {ov['rouge_l']:.2f} | {ov['bleu_4']:.2f} | {ov['meteor']:.2f} | {ov['cider']:.3f} | "
            f"{ov['entity_f1']:.2f} | {g60['meteor']:.2f} | {g60['entity_f1']:.2f} | {h_rate:.2f}% | "
            f"{jg['visual']:.2f} | {jg['factuality']:.2f} | {jg['clarity']:.2f} | **{jg['overall']:.2f}** |"
        )

    md.extend([
        "",
        "## 2. Paired Bootstrap Significance Tests (`B = 1,000`, `seed = 42`, Two-Sided p-value & 95% CI)",
        "",
        "| Comparison | Δ ROUGE-L (95% CI, p) | Δ METEOR (95% CI, p) | Δ Entity F1 (95% CI, p) | Δ Gemini Judge (95% CI, p) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for item in bootstrap_results:
        def _fmt(m: Dict[str, Any]) -> str:
            star = "**" if m["p_value"] < 0.01 else ("*" if m["p_value"] < 0.05 else "")
            p_str = "<0.001" if m["p_value"] == 0.0 else f"{m['p_value']:.3f}"
            return f"{m['delta']:+.2f} [{m['ci_95_low']:+.2f}, {m['ci_95_high']:+.2f}] (p={p_str}){star}"

        ms = item["metrics"]
        md.append(
            f"| {item['comparison']} | {_fmt(ms['rouge_l'])} | {_fmt(ms['meteor'])} | "
            f"{_fmt(ms['entity_f1'])} | {_fmt(ms['gemini_judge'])} |"
        )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
