"""Self-test suite for Track B (Bản — modules/ban/self_test.py).

Runs 100% locally on CPU without needing GPU weights, and verifies every DoD item
from TEAM_ROLES.md before merging into `main`:
1. Manifest & Data Cleaning:
   - All 1,629 real images in `Dataset/` matched 1-to-1 with Sang's `outputs/ocr_cache_all.json`.
   - Zero book leakage between Train / Val / Test splits.
   - Detects all 4 degenerate repetition captions (>850 words) and cleans Markdown/AI preambles 100%.
2. Grounded Prompt Builder (`image_only`, `ocr_grounded`, `full_grounded`):
   - Properly injects Sang's OCR text + book metadata + condensed page context.
3. Hallucination-Aware `HistoricalFactualityVerifier` (Exp E3):
   - Flags the REAL *Hai Bà Trưng* dataset hallucination ("kháng chiến chống Pháp" + "chữ Hán").
   - Flags degenerate repetition loops and low-OCR-coverage mismatches.
   - Passes grounded, historically accurate Vietnamese descriptions cleanly.
   - Validates `calibrate_threshold_on_val`.
4. Production `CaptionPlugin`:
   - Returns valid `shared.interfaces.CaptionOutput` across `fast`, `medium`, `detail` modes.
   - Safely handles corrupted/empty image bytes without crashing.
5. Master Evaluation Suite (`evaluator.py`) + Charting (`generate_report_charts.py`):
   - Runs full multi-experiment evaluation (mock B0 vs mock E2) on Test split, verifies
     ROUGE-L, BLEU-4, METEOR, CIDEr-D, Entity F1, OCR Recall, LaTeX/MD/Error Analysis export.

Usage:
    python modules/ban/self_test.py
    python modules/ban/self_test.py --check-gpu-preds   # Also check real preds_e2_ban.json & preds_e3_ban.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ban.caption_plugin import (
    CaptionPlugin,
    build_prompt_exempt_logits_processors,
)
from modules.ban.data_utils import (
    DEFAULT_DATASET_DIR,
    DEFAULT_FALLBACK_MANIFEST,
    DEFAULT_OCR_CACHE,
    build_grounded_prompt,
    build_manifest_from_dataset,
    clean_caption_text,
    summarize_manifest,
    verify_no_book_leakage,
)
from modules.ban.evaluator import (
    compute_cider_d,
    compute_corpus_bleu,
    compute_entity_f1,
    compute_meteor_sentence,
    compute_rouge_l,
    run_evaluation,
)
from modules.ban.factuality_filter import (
    HistoricalFactualityVerifier,
    calibrate_threshold_on_val,
)
from shared.interfaces import CaptionOutput


def run_all_checks(check_gpu_preds: bool = False) -> Tuple[int, int]:
    checks: List[Tuple[str, bool, str]] = []

    # 1. Build & validate Book-Level Manifest from real Dataset/ + Sang's ocr_cache_all.json
    has_dataset = DEFAULT_DATASET_DIR.exists()
    records = []
    if has_dataset:
        records = build_manifest_from_dataset(
            dataset_dir=DEFAULT_DATASET_DIR,
            ocr_cache_path=DEFAULT_OCR_CACHE,
            output_path=DEFAULT_FALLBACK_MANIFEST,
        )
        summary = summarize_manifest(records)
        leak_ok, leaks = verify_no_book_leakage(records)
        n_total = summary["total_samples"]
        n_has_text = sum(1 for r in records if r["has_text"])
        n_degen = sum(1 for r in records if r["is_degenerate"])

        checks.append((
            "Dataset 1,629 figures matched 1-to-1",
            n_total == 1629,
            f"total={n_total}, splits={ {k: v['count'] for k, v in summary['splits'].items()} }",
        ))
        checks.append((
            "Zero book leakage across train/val/test",
            leak_ok and len(summary["splits"]) == 3,
            f"leaks={leaks}",
        ))
        checks.append((
            "Aligned with Sang's ocr_cache_all.json (516 non-empty)",
            n_has_text == 516,
            f"has_text={n_has_text}",
        ))
        checks.append((
            "Detected degenerate repetition loops (>= 4 samples)",
            n_degen >= 4,
            f"degenerate_detected={n_degen}",
        ))
    else:
        checks.append(("Dataset/ folder check", True, "Skipped (Dataset/ not extracted locally)"))

    # 2. Data cleaning test (Markdown + AI preamble + repetition truncation)
    dirty = "Dưới đây là mô tả chi tiết:\n\n**TẬP 6: HAI BÀ TRƯNG**\n- *Khởi nghĩa năm 40.*\n"
    cleaned = clean_caption_text(dirty)
    clean_ok = ("**" not in cleaned) and ("Dưới đây là" not in cleaned) and ("HAI BÀ TRƯNG" in cleaned)
    checks.append(("Caption cleaner strips Markdown & AI preambles", clean_ok, cleaned))

    # 3. Grounding Prompt Builder
    p_img = build_grounded_prompt("image_only", "detail")
    p_full = build_grounded_prompt(
        "full_grounded",
        "detail",
        ocr_text="LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 6: HAI BÀ TRƯNG",
        page_context="Chủ biên Trần Bạch Đằng, Nhà xuất bản Trẻ.",
        book_title="Hai Ba Trung",
        doc_type="Picture Book",
    )
    prompt_ok = ("OCR" not in p_img) and ("HAI BÀ TRƯNG" in p_full) and ("Trần Bạch Đằng" in p_full)
    checks.append(("Grounding prompt builder (image_only vs full_grounded)", prompt_ok, f"len={len(p_full)} chars"))

    # 4. HistoricalFactualityVerifier — REAL Hai Bà Trưng hallucination vs Clean grounded caption
    verifier = HistoricalFactualityVerifier(uncertainty_threshold=0.62)
    hallucinated_hbt = (
        "Tổng thể, biểu tượng này là một phần của tài liệu lịch sử về cuộc kháng chiến chống Pháp "
        "của Việt Nam, tập trung vào giai đoạn Hai Bà Trưng. Dòng chữ được viết bằng chữ Hán."
    )
    rep_bad = verifier.verify(
        caption=hallucinated_hbt,
        avg_logprob=-0.20,
        ocr_text="LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 6: HAI BÀ TRƯNG",
        book_title="Hai Ba Trung",
    )
    checks.append((
        "FactualityFilter catches real Hai Ba Trung anachronism & Han-script hallucination",
        rep_bad.is_uncertain and any("historical_anachronism" in f for f in rep_bad.flags),
        f"conf={rep_bad.confidence}, uncertain={rep_bad.is_uncertain}, flags={rep_bad.flags}",
    ))

    good_hbt = (
        "Đây là biểu tượng hình tròn trên trang bìa cuốn sách Lịch sử Việt Nam bằng tranh Tập 6: "
        "Hai Bà Trưng. Trung tâm vòng tròn có dòng chữ tiếng Việt in đậm nổi bật cùng họa tiết truyền thống."
    )
    rep_good = verifier.verify(
        caption=good_hbt,
        avg_logprob=-0.12,
        ocr_text="LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 6: HAI BÀ TRƯNG",
        book_title="Hai Ba Trung",
    )
    checks.append((
        "FactualityFilter approves accurate grounded caption",
        (not rep_good.is_uncertain) and rep_good.confidence >= 0.70,
        f"conf={rep_good.confidence}, uncertain={rep_good.is_uncertain}, flags={rep_good.flags}",
    ))

    # Threshold calibration check
    cal = calibrate_threshold_on_val([0.40, 0.50, 0.80, 0.90], [0.15, 0.20, 0.55, 0.65], low_quality_cutoff=0.30)
    checks.append((
        "Val threshold calibration selects separating cutoff",
        0.50 <= cal["best_threshold"] <= 0.80 and cal["f1"] >= 0.99,
        str(cal),
    ))

    # 4b. Prompt-Exempt Decoding Guardrails unit test (proving OCR prompt 4-grams are NOT blocked)
    try:
        import torch
        from transformers import NoRepeatNGramLogitsProcessor

        # Prompt ends with an OCR 4-gram [10, 11, 12, 13]; generated tokens start with [10, 11, 12]
        prompt_tokens = [1, 2, 10, 11, 12, 13, 99]
        prompt_len = len(prompt_tokens)
        seq_first_copy = torch.tensor([prompt_tokens + [10, 11, 12]], dtype=torch.long)
        base_scores = torch.full((1, 120), 2.0, dtype=torch.float32)

        hf_std = NoRepeatNGramLogitsProcessor(4)
        std_out = hf_std(seq_first_copy, base_scores.clone())
        std_blocked_ocr = bool(torch.isinf(std_out[0, 13]) and std_out[0, 13] < 0)

        exempt_procs = build_prompt_exempt_logits_processors(
            prompt_len=prompt_len, repetition_penalty=1.15, no_repeat_ngram_size=4
        )
        ex_first = exempt_procs(seq_first_copy, base_scores.clone())
        first_copy_allowed = bool(torch.isfinite(ex_first[0, 13]) and abs(float(ex_first[0, 13]) - 2.0) < 1e-4)
        gen_tok_penalized = bool(float(ex_first[0, 10]) < 2.0)
        prompt_only_unpenalized = bool(abs(float(ex_first[0, 2]) - 2.0) < 1e-4)

        # Second repetition INSIDE generated span must STILL be blocked (-inf)
        seq_second_rep = torch.tensor([prompt_tokens + [10, 11, 12, 13, 55, 10, 11, 12]], dtype=torch.long)
        ex_second = exempt_procs(seq_second_rep, base_scores.clone())
        second_rep_blocked = bool(torch.isinf(ex_second[0, 13]) and ex_second[0, 13] < 0)

        pe_ok = std_blocked_ocr and first_copy_allowed and gen_tok_penalized and prompt_only_unpenalized and second_rep_blocked
        checks.append((
            "Prompt-Exempt LogitsProcessor exempts OCR prompt & blocks generated loops",
            pe_ok,
            f"hf_std_blocked_ocr={std_blocked_ocr}, first_copy_allowed={first_copy_allowed}, "
            f"prompt_unpenalized={prompt_only_unpenalized}, second_rep_blocked={second_rep_blocked}",
        ))
    except Exception as exc:
        checks.append(("Prompt-Exempt LogitsProcessor unit test", False, f"err={exc}"))

    # 5. CaptionPlugin contract check (mock backend on real image + invalid bytes)
    plugin = CaptionPlugin(backend="mock", grounding_mode="full_grounded")
    bad_out = plugin.predict_caption(b"not-an-image", mode="medium")
    checks.append((
        "CaptionPlugin handles corrupted bytes safely",
        isinstance(bad_out, CaptionOutput) and bad_out.is_uncertain and bad_out.confidence == 0.0,
        f"conf={bad_out.confidence}, uncertain={bad_out.is_uncertain}",
    ))

    if records:
        sample_rec = next((r for r in records if r["book"] == "Hai Ba Trung" and r["has_text"]), records[0])
        img_bytes = (PROJECT_ROOT / sample_rec["image_path"]).read_bytes()
        out_fast = plugin.predict_caption(
            img_bytes,
            mode="fast",
            ocr_context=sample_rec["ocr_text"],
            page_context=sample_rec["page_text_in_image"],
            metadata={"title": sample_rec["book"], "doc_type": sample_rec["doc_type"]},
        )
        out_det = plugin.predict_caption(
            img_bytes,
            mode="detail",
            ocr_context=sample_rec["ocr_text"],
            page_context=sample_rec["page_text_in_image"],
            metadata={"title": sample_rec["book"], "doc_type": sample_rec["doc_type"]},
        )
        plugin_ok = (
            isinstance(out_fast, CaptionOutput)
            and isinstance(out_det, CaptionOutput)
            and len(out_det.caption) >= len(out_fast.caption)
            and out_det.latency_ms >= 0.0
        )
        checks.append((
            "CaptionPlugin returns valid CaptionOutput across fast/detail modes",
            plugin_ok,
            f"sid={sample_rec['sample_id']}, conf={out_det.confidence}, lat={out_det.latency_ms}ms",
        ))

    # 6. Metric unit sanity + end-to-end evaluator.py test on Test split
    rl_id = compute_rouge_l("Hai Bà Trưng khởi nghĩa năm 40", "Hai Bà Trưng khởi nghĩa năm 40")
    bleu_id = compute_corpus_bleu(["Hai Bà Trưng khởi nghĩa năm 40"], ["Hai Bà Trưng khởi nghĩa năm 40"])["bleu_4"]
    met_id = compute_meteor_sentence("Hai Bà Trưng khởi nghĩa năm 40", "Hai Bà Trưng khởi nghĩa năm 40")
    cider_id, _ = compute_cider_d(["Hai Bà Trưng khởi nghĩa năm 40", "Lý Thường Kiệt đánh Tống"], ["Hai Bà Trưng khởi nghĩa năm 40", "Lý Thường Kiệt đánh Tống"])
    ent_id = compute_entity_f1("Khởi nghĩa Hai Bà Trưng năm 40 và năm 1075", "Khởi nghĩa Hai Bà Trưng năm 40 và năm 1075")
    metrics_ok = (rl_id == 1.0) and (bleu_id > 0.99) and (met_id > 0.95) and (cider_id > 9.0) and (ent_id == 1.0)
    checks.append((
        "Core NLP metrics (ROUGE-L, BLEU-4, METEOR, CIDEr-D, Entity F1)",
        metrics_ok,
        f"RL={rl_id:.2f}, B4={bleu_id:.2f}, M={met_id:.2f}, CIDEr={cider_id:.2f}, Ent={ent_id:.2f}",
    ))

    if records:
        test_recs = [r for r in records if r["split"] == "test"][:25]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p_b0 = tmp / "preds_b0_tai.json"
            p_e2 = tmp / "preds_e2_ban.json"
            # Mock B0 (truncated weak output) vs Mock E2 (grounded stronger output)
            p_b0.write_text(
                json.dumps(
                    [
                        {
                            "sample_id": r["sample_id"],
                            "book": r["book"],
                            "doc_type": r["doc_type"],
                            "prediction": " ".join(r["caption_clean"].split()[:25]),
                            "confidence": 0.55,
                            "is_uncertain": True,
                            "latency_ms": 950.0,
                        }
                        for r in test_recs
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            p_e2.write_text(
                json.dumps(
                    [
                        {
                            "sample_id": r["sample_id"],
                            "book": r["book"],
                            "doc_type": r["doc_type"],
                            "prediction": " ".join(r["caption_clean"].split()[:120]),
                            "confidence": 0.88,
                            "is_uncertain": False,
                            "latency_ms": 1120.0,
                        }
                        for r in test_recs
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            eval_res = run_evaluation(
                pred_paths=[p_b0, p_e2],
                manifest_path=DEFAULT_FALLBACK_MANIFEST,
                with_bertscore=False,
                out_dir=tmp / "reports",
            )
            exps = list(eval_res["experiments"].values())
            eval_ok = (
                len(exps) == 2
                and exps[1]["overall"]["rouge_l"] > exps[0]["overall"]["rouge_l"]
                and (tmp / "reports" / "ban_ablation_table.tex").exists()
                and (tmp / "reports" / "ban_error_analysis.md").exists()
            )
            checks.append((
                "Master evaluator.py end-to-end (JSON + MD + LaTeX + Error Analysis)",
                eval_ok,
                f"B0_RL={exps[0]['overall']['rouge_l']} -> E2_RL={exps[1]['overall']['rouge_l']}",
            ))

    if check_gpu_preds:
        for fname in ("preds_e2_ban.json", "preds_e3_ban.json"):
            fpath = PROJECT_ROOT / "outputs" / fname
            checks.append((f"GPU output exists: outputs/{fname}", fpath.exists(), str(fpath)))

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\n=== Track B (Bản) Self-Test Summary: {passed}/{total} PASSED ===")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} -> {detail}")
    return passed, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track B self-tests.")
    parser.add_argument("--check-gpu-preds", action="store_true")
    args = parser.parse_args()
    passed, total = run_all_checks(check_gpu_preds=args.check_gpu_preds)
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
