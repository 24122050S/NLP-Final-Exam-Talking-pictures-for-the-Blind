"""Quantitative Evaluation on Real Vietnamese History Textbook Dataset (Sang — Track C).

Benchmarks BOTH plugins on real images and real captions extracted from the group's
Vietnamese History dataset (`modules/sang/history_eval_samples/`):
1. 4-Way OCR Ablation on 10 real Vietnamese History timelines, diagrams, charts, and maps:
   - Exp A: EasyOCR Baseline (conf=0.60, raw)
   - Exp B: EasyOCR Improved (conf=0.30, CLAHE+tuned)
   - Exp C: RapidOCR PP-OCRv6 (conf=0.30, CLAHE)
   - Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, CLAHE, det-only + batch)
   Reports CER (order-sensitive), Word Accuracy (order-sensitive), and Token F1 (order-invariant,
   essential for multi-column diagrams/maps where reading order can vary).
2. TTSPlugin Domain Evaluation on 20 real Vietnamese History `figure_detail` captions:
   - Markdown / AI-preamble stripping cleanliness (0% residual `**`/`*`/"Dưới đây là...")
   - Historical abbreviation & Roman numeral normalization (`TCN`, `TK XIX`, `thế kỉ VII-XII`)
   - Word budgets across `concise` (<=38w), `medium` (<=90w), and `detailed` (<=220w)
   - Live Edge-TTS synthesis latency + LRU cache hit latency (< 5ms).

Usage:
    python modules/sang/eval_history_dataset.py --device cuda
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.eval_ocr_tts import compute_cer, compute_word_accuracy
from modules.sang.ocr_safety_plugin import OCRSafetyPlugin
from modules.sang.tts_plugin import TTSPlugin, format_narration, normalize_text_for_speech
from shared.interfaces import CaptionOutput, OCRSafetyOutput

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "history_eval_samples" / "history_ground_truth.json"
DEFAULT_IMG_DIR = Path(__file__).resolve().parent / "history_eval_samples" / "images"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"

_DIACRITIC_TOKEN_RE = re.compile(r"[^\w\s]", re.UNICODE)


def compute_token_f1(reference: str, hypothesis: str) -> float:
    """Order-invariant Vietnamese multiset token F1 (preserves Vietnamese diacritics)."""
    ref_tokens = _DIACRITIC_TOKEN_RE.sub(" ", (reference or "").lower()).split()
    hyp_tokens = _DIACRITIC_TOKEN_RE.sub(" ", (hypothesis or "").lower()).split()
    if not ref_tokens:
        return 1.0 if not hyp_tokens else 0.0
    if not hyp_tokens:
        return 0.0
    ref_cnt = Counter(ref_tokens)
    hyp_cnt = Counter(hyp_tokens)
    overlap = sum((ref_cnt & hyp_cnt).values())
    if overlap == 0:
        return 0.0
    prec = overlap / float(len(hyp_tokens))
    rec = overlap / float(len(ref_tokens))
    return 2.0 * prec * rec / (prec + rec)


def evaluate_history_ocr(
    samples: List[Dict[str, Any]],
    img_dir: Path,
    exp_name: str,
    ocr_backend: str,
    min_ocr_confidence: float,
    enable_preprocess: bool,
    easyocr_tuned: bool,
    device: str,
    enable_spatial: bool = False,
    preprocess_mode: str = "adaptive",
) -> Dict[str, Any]:
    plugin = OCRSafetyPlugin(
        ocr_backend=ocr_backend,
        lang="vi",
        min_ocr_confidence=min_ocr_confidence,
        enable_spatial=enable_spatial,
        enable_preprocess=enable_preprocess,
        preprocess_mode=preprocess_mode,
        easyocr_tuned=easyocr_tuned,
        device=device,
    )

    def _resolve_img(item: Dict[str, Any]) -> Path:
        p = img_dir / item["image"]
        if p.exists():
            return p
        alt = PROJECT_ROOT / str(item.get("source_zip_path") or "")
        if alt.exists():
            return alt
        raise FileNotFoundError(f"Image not found: {p} or {alt}")

    # Warm-up on first image so model loading is excluded from latency
    first_bytes = _resolve_img(samples[0]).read_bytes()
    _ = plugin.analyze_text_and_safety(first_bytes, lang="vi")

    rows: List[Dict[str, Any]] = []
    cers: List[float] = []
    waccs: List[float] = []
    f1s: List[float] = []
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, List[float]]] = {}

    for item in samples:
        img_bytes = _resolve_img(item).read_bytes()
        out = plugin.analyze_text_and_safety(img_bytes, lang="vi")
        gt = item["ground_truth"]
        pred = out.ocr_text

        cer = compute_cer(gt, pred)
        wacc = compute_word_accuracy(gt, pred)
        tok_f1 = compute_token_f1(gt, pred)

        cers.append(cer)
        waccs.append(wacc)
        f1s.append(tok_f1)
        latencies.append(out.latency_ms)

        cat = item.get("category", "other")
        bucket = by_cat.setdefault(cat, {"cer": [], "wacc": [], "f1": [], "lat": []})
        bucket["cer"].append(cer)
        bucket["wacc"].append(wacc)
        bucket["f1"].append(tok_f1)
        bucket["lat"].append(out.latency_ms)

        rows.append(
            {
                "id": item["id"],
                "book": item.get("book", ""),
                "doc_type": item.get("doc_type", ""),
                "category": cat,
                "cer": round(cer, 4),
                "word_accuracy": round(wacc, 4),
                "token_f1": round(tok_f1, 4),
                "latency_ms": round(out.latency_ms, 2),
                "ground_truth": gt,
                "prediction": pred,
            }
        )

    category_breakdown = {
        cat: {
            "num_samples": len(b["cer"]),
            "mean_cer": round(statistics.mean(b["cer"]), 4),
            "mean_word_accuracy": round(statistics.mean(b["wacc"]), 4),
            "mean_token_f1": round(statistics.mean(b["f1"]), 4),
            "latency_mean_ms": round(statistics.mean(b["lat"]), 2),
        }
        for cat, b in sorted(by_cat.items())
    }

    return {
        "exp_name": exp_name,
        "backend": ocr_backend,
        "preprocess_mode": preprocess_mode if enable_preprocess else "none",
        "num_samples": len(samples),
        "mean_cer": round(statistics.mean(cers), 4),
        "mean_word_accuracy": round(statistics.mean(waccs), 4),
        "mean_token_f1": round(statistics.mean(f1s), 4),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "latency_p50_ms": round(statistics.median(latencies), 2),
        "category_breakdown": category_breakdown,
        "details": rows,
    }


def evaluate_history_tts(
    tts_samples: List[Dict[str, Any]],
    skip_tts_network: bool = False,
) -> Dict[str, Any]:
    tts = TTSPlugin(synthesize_audio=not skip_tts_network, detail_mode="medium")

    clean_md_pass = 0
    budget_pass = 0
    concise_words: List[int] = []
    medium_words: List[int] = []
    detailed_words: List[int] = []
    tts_miss_lats: List[float] = []
    tts_hit_lats: List[float] = []
    audio_sizes: List[int] = []
    sample_previews: List[Dict[str, str]] = []

    for idx, item in enumerate(tts_samples):
        raw_cap = (item.get("figure_caption") or item.get("caption_short") or "").strip()
        if not raw_cap:
            continue
        cap_out = CaptionOutput(caption=raw_cap, confidence=0.92, is_uncertain=False, latency_ms=120.0)

        out_c = format_narration(cap_out, lang="vi", detail_mode="concise")
        out_m = format_narration(cap_out, lang="vi", detail_mode="medium")
        out_d = format_narration(cap_out, lang="vi", detail_mode="detailed")

        wc, wm, wd = len(out_c.split()), len(out_m.split()), len(out_d.split())
        concise_words.append(wc)
        medium_words.append(wm)
        detailed_words.append(wd)

        if wc <= 38 and wm <= 90 and wd <= 220:
            budget_pass += 1

        no_md = all(
            ("**" not in s and "Dưới đây là" not in s and "Đây là mô tả chi tiết" not in s)
            for s in (out_c, out_m, out_d)
        )
        if no_md:
            clean_md_pass += 1

        # Live Edge-TTS test on first 5 captions (miss + verified cache hit)
        if idx < 5:
            hits_before_miss = tts.get_cache_stats()["hits"]
            sp_miss = tts.format_and_speak(cap_out, lang="vi", speech_rate=1.05, detail_mode="concise")
            if sp_miss.audio_base64:
                audio_sizes.append(len(sp_miss.audio_base64))
                tts_miss_lats.append(sp_miss.latency_ms)
                hits_before_second = tts.get_cache_stats()["hits"]
                sp_hit = tts.format_and_speak(cap_out, lang="vi", speech_rate=1.05, detail_mode="concise")
                if tts.get_cache_stats()["hits"] > hits_before_second:
                    tts_hit_lats.append(sp_hit.latency_ms)
            elif tts.get_cache_stats()["hits"] > hits_before_miss:
                tts_hit_lats.append(sp_miss.latency_ms)
            if idx < 3:
                sample_previews.append(
                    {
                        "id": item.get("id", f"s{idx}"),
                        "book": item.get("book", ""),
                        "concise": out_c,
                        "normalized_medium": normalize_text_for_speech(out_m, lang="vi"),
                    }
                )

    total = len(concise_words)
    return {
        "num_captions": total,
        "markdown_clean_rate": round(clean_md_pass / float(max(1, total)), 4),
        "word_budget_pass_rate": round(budget_pass / float(max(1, total)), 4),
        "avg_words_concise": round(statistics.mean(concise_words), 1) if concise_words else 0.0,
        "avg_words_medium": round(statistics.mean(medium_words), 1) if medium_words else 0.0,
        "avg_words_detailed": round(statistics.mean(detailed_words), 1) if detailed_words else 0.0,
        "tts_miss_mean_ms": round(statistics.mean(tts_miss_lats), 2) if tts_miss_lats else 0.0,
        "tts_cache_hit_mean_ms": round(statistics.mean(tts_hit_lats), 2) if tts_hit_lats else 0.0,
        "tts_cache_hit_count": len(tts_hit_lats),
        "tts_audio_samples_ok": len(audio_sizes),
        "cache_stats": tts.get_cache_stats(),
        "previews": sample_previews,
    }


def write_markdown_report(
    out_path: Path,
    source_archive: str,
    ocr_ablation: List[Dict[str, Any]],
    tts_eval: Dict[str, Any],
    num_ocr_samples: int = 0,
    num_books: int = 14,
) -> None:
    n_ocr = num_ocr_samples or (ocr_ablation[0]["num_samples"] if ocr_ablation else 0)
    n_tts = tts_eval.get("num_captions", 0)
    lines = [
        "# Sang (Track C) — Real Vietnamese History Dataset Evaluation",
        "",
        f"Source dataset: `{source_archive}` (`{n_ocr}` real Vietnamese textbook & picture-book figures across `{num_books}` books + `{n_tts}` real `figure_detail` captions).",
        "",
    ]
    if ocr_ablation:
        lines.extend(
            [
                f"## 1. Real History OCR 4-Way Ablation ({n_ocr} Real Vietnamese History Figures)",
                "",
                "| Experiment | Token F1 (VI Diacritics) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) | p50 Latency (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in ocr_ablation:
            lines.append(
                f"| {r['exp_name']} | {r['mean_token_f1'] * 100:.2f}% | {r['mean_cer']:.4f} | "
                f"{r['mean_word_accuracy'] * 100:.2f}% | {r['latency_mean_ms']:.2f} | {r['latency_p50_ms']:.2f} |"
            )

        best_breakdown = ocr_ablation[-1].get("category_breakdown") or {}
        if best_breakdown:
            lines.extend(
                [
                    "",
                    f"### Per-Category Breakdown — {ocr_ablation[-1]['exp_name']}",
                    "",
                    "| Figure Category | Count | Token F1 (VI) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for cat, stats in best_breakdown.items():
                lines.append(
                    f"| `{cat}` | {stats['num_samples']} | {stats['mean_token_f1'] * 100:.2f}% | "
                    f"{stats['mean_cer']:.4f} | {stats['mean_word_accuracy'] * 100:.2f}% | {stats['latency_mean_ms']:.2f} |"
                )

    lines.extend(
        [
            "",
            f"## 2. Real History Caption Cleaning & Edge-TTS Benchmark ({n_tts} Real `figure_detail` Captions)",
            "",
            f"- **Markdown & AI-preamble clean rate:** `{tts_eval['markdown_clean_rate'] * 100:.1f}%` (`{int(round(tts_eval['markdown_clean_rate'] * n_tts))}/{n_tts}`)",
            f"- **Word budget compliance (`concise <= 38w`, `medium <= 90w`, `detailed <= 220w`):** `{tts_eval['word_budget_pass_rate'] * 100:.1f}%`",
            f"- **Average spoken length:** concise `{tts_eval['avg_words_concise']} words` | medium `{tts_eval['avg_words_medium']} words` | detailed `{tts_eval['avg_words_detailed']} words`",
            f"- **Edge-TTS latency:** cache miss `{tts_eval['tts_miss_mean_ms']:.2f} ms` → LRU cache hit **`{tts_eval['tts_cache_hit_mean_ms']:.2f} ms`** (`{tts_eval['tts_audio_samples_ok']}/5` MP3 streams verified)",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate OCR + TTS on real Vietnamese History samples")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--skip-tts-network", action="store_true")
    parser.add_argument("--tts-only", action="store_true", help="Run only the TTS caption benchmark (offline/CPU-safe)")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    ocr_samples = manifest["ocr_samples"]
    tts_samples = manifest["tts_samples"]
    num_books = manifest.get("num_books_covered") or len({s.get("book", "") for s in ocr_samples})

    ocr_results: List[Dict[str, Any]] = []
    if not args.tts_only:
        configs = [
            ("Exp A: EasyOCR Baseline (conf=0.60, raw)", "easyocr", 0.60, False, False, "none"),
            ("Exp B: EasyOCR Improved (conf=0.30, Adaptive+tuned)", "easyocr", 0.30, True, True, "adaptive"),
            ("Exp C: RapidOCR PP-OCRv6 (conf=0.30, Adaptive)", "rapidocr", 0.30, True, False, "adaptive"),
            ("Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, Adaptive+XY-Cut)", "rapidocr_vietocr", 0.30, True, False, "adaptive"),
        ]

        for idx, (name, backend, min_conf, prep, tuned, pmode) in enumerate(configs, start=1):
            print(f"\n--- History OCR Ablation [{idx}/{len(configs)}]: {name} ({len(ocr_samples)} figs) ---")
            res = evaluate_history_ocr(
                samples=ocr_samples,
                img_dir=args.img_dir,
                exp_name=name,
                ocr_backend=backend,
                min_ocr_confidence=min_conf,
                enable_preprocess=prep,
                easyocr_tuned=tuned,
                device=args.device,
                enable_spatial=False,
                preprocess_mode=pmode,
            )
            ocr_results.append(res)
            print(
                f"    -> TokenF1={res['mean_token_f1']*100:.2f}% | CER={res['mean_cer']:.4f} "
                f"| WAcc={res['mean_word_accuracy']*100:.2f}% | Latency={res['latency_mean_ms']:.1f}ms"
            )

    print(f"\n--- History TTS Benchmark ({len(tts_samples)} real figure_detail captions) ---")
    tts_eval = evaluate_history_tts(tts_samples, skip_tts_network=args.skip_tts_network)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.out_dir / "sang_history_eval.md"
    json_path = args.out_dir / "sang_history_eval.json"

    summary_ocr = [{k: v for k, v in r.items() if k != "details"} for r in ocr_results]
    if not args.tts_only:
        write_markdown_report(
            md_path,
            manifest.get("source_archive", ""),
            summary_ocr,
            tts_eval,
            num_ocr_samples=len(ocr_samples),
            num_books=num_books,
        )

        payload = {
            "source_archive": manifest.get("source_archive", ""),
            "num_ocr_samples": len(ocr_samples),
            "num_books_covered": num_books,
            "ocr_ablation": summary_ocr,
            "exp_d_details": ocr_results[-1]["details"],
            "tts_eval": tts_eval,
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Markdown -> {md_path}")
        print(f"[SAVED] JSON     -> {json_path}")

    print(json.dumps({"ocr_ablation": summary_ocr, "tts_eval": {k: v for k, v in tts_eval.items() if k != "previews"}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
