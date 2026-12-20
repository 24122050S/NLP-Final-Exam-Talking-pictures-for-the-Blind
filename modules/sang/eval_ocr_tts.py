"""Quantitative evaluation script for Sang's Track C (OCR + Safety + TTS).

Computes:
- OCR Character Error Rate (CER) and Word Accuracy (1 - WER) on:
  (a) Real medicine/label photo dataset (ground_truth.json)
  (b) Team manifest subset where has_text == true (data/manifest.jsonl)
- Latency statistics (mean, P50, P95 in ms) for OCRSafetyPlugin and TTSPlugin.
- Exports CSV + JSON reports into reports/ for the final NLP project report.

Usage on Colab / local:
    python modules/sang/eval_ocr_tts.py --gt-json path/to/ground_truth.json --img-dir path/to/images
    python modules/sang/eval_ocr_tts.py --tts-only
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.ocr_safety_plugin import OCRSafetyPlugin
from modules.sang.tts_plugin import TTSPlugin
from shared.interfaces import CaptionOutput, OCRSafetyOutput

_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_for_metric(text: str) -> str:
    """Normalize text for fair OCR evaluation (lowercase, strip punctuation & extra spaces)."""
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Classic dynamic-programming Levenshtein edit distance."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev_row = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row[j] = min(
                prev_row[j] + 1,        # deletion
                curr_row[j - 1] + 1,    # insertion
                prev_row[j - 1] + cost, # substitution
            )
        prev_row = curr_row
    return prev_row[len_b]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (lower is better; 0.0 is exact match)."""
    ref = normalize_for_metric(reference)
    hyp = normalize_for_metric(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = levenshtein_distance(list(ref), list(hyp))
    return min(1.0, dist / float(len(ref)))


def compute_word_accuracy(reference: str, hypothesis: str) -> float:
    """Word Accuracy = max(0, 1 - WER) (higher is better; 1.0 is exact match)."""
    ref_words = normalize_for_metric(reference).split()
    hyp_words = normalize_for_metric(hypothesis).split()
    if not ref_words:
        return 1.0 if not hyp_words else 0.0
    dist = levenshtein_distance(ref_words, hyp_words)
    wer = dist / float(len(ref_words))
    return max(0.0, 1.0 - wer)


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def load_ocr_samples(
    gt_json: Path | None,
    manifest_jsonl: Path | None,
    img_dir: Path | None,
) -> List[Dict[str, str]]:
    """Load evaluation samples from either ground_truth.json or data/manifest.jsonl."""
    samples: List[Dict[str, str]] = []

    if gt_json and gt_json.exists():
        raw = json.loads(gt_json.read_text(encoding="utf-8"))
        for row in raw:
            rel_img = row.get("image") or row.get("image_path") or row.get("file_name")
            if not rel_img:
                continue
            img_path = (img_dir / rel_img) if img_dir else Path(rel_img)
            samples.append(
                {
                    "id": str(row.get("id", rel_img)),
                    "image_path": str(img_path),
                    "ground_truth": str(row.get("ground_truth") or row.get("text") or ""),
                    "lang": str(row.get("lang", "vi")),
                }
            )

    if manifest_jsonl and manifest_jsonl.exists():
        with manifest_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not row.get("has_text"):
                    continue
                rel_img = row.get("image_path") or row.get("file_name")
                if not rel_img:
                    continue
                img_path = (img_dir / rel_img) if img_dir else (PROJECT_ROOT / rel_img)
                samples.append(
                    {
                        "id": str(row.get("image_id", rel_img)),
                        "image_path": str(img_path),
                        "ground_truth": str(row.get("ocr_text") or row.get("text") or ""),
                        "lang": str(row.get("lang", "en")),
                    }
                )

    return samples


def evaluate_ocr_dataset(
    samples: Sequence[Dict[str, str]],
    backend: str = "easyocr",
    enable_spatial: bool = True,
    lang_override: str | None = None,
    min_ocr_confidence: float = 0.30,
    enable_preprocess: bool = True,
    easyocr_tuned: bool = True,
    exp_name: str | None = None,
) -> Dict[str, Any]:
    """Run OCRSafetyPlugin across all samples and aggregate CER, Word Acc, Latency."""
    plugin = OCRSafetyPlugin(
        ocr_backend=backend,
        min_ocr_confidence=min_ocr_confidence,
        enable_spatial=enable_spatial,
        enable_preprocess=enable_preprocess,
        easyocr_tuned=easyocr_tuned,
    )

    per_sample: List[Dict[str, Any]] = []
    cers: List[float] = []
    word_accs: List[float] = []
    vi_cers: List[float] = []
    vi_word_accs: List[float] = []
    en_cers: List[float] = []
    en_word_accs: List[float] = []
    latencies: List[float] = []
    warmed_langs = set()

    for sample in samples:
        img_path = Path(sample["image_path"])
        if not img_path.exists():
            print(f"[SKIP] Missing image: {img_path}")
            continue

        img_bytes = img_path.read_bytes()
        lang = lang_override or sample.get("lang", "vi")

        # Warm up once per language so model loading time does not distort inference latency
        if lang not in warmed_langs:
            plugin.analyze_text_and_safety(img_bytes, lang=lang)
            warmed_langs.add(lang)

        out = plugin.analyze_text_and_safety(img_bytes, lang=lang)
        gt = sample["ground_truth"]
        cer = compute_cer(gt, out.ocr_text) if gt else None
        w_acc = compute_word_accuracy(gt, out.ocr_text) if gt else None

        if cer is not None:
            cers.append(cer)
            if lang.startswith("vi"):
                vi_cers.append(cer)
            else:
                en_cers.append(cer)
        if w_acc is not None:
            word_accs.append(w_acc)
            if lang.startswith("vi"):
                vi_word_accs.append(w_acc)
            else:
                en_word_accs.append(w_acc)
        latencies.append(out.latency_ms)

        per_sample.append(
            {
                "id": sample["id"],
                "lang": lang,
                "ground_truth": gt,
                "prediction": out.ocr_text,
                "spatial_hint": out.spatial_hint,
                "confidence": out.confidence,
                "cer": round(cer, 4) if cer is not None else "",
                "word_accuracy": round(w_acc, 4) if w_acc is not None else "",
                "latency_ms": out.latency_ms,
            }
        )

    summary = {
        "exp_name": exp_name or f"{backend}_conf{min_ocr_confidence}_prep{int(enable_preprocess)}",
        "backend": backend,
        "min_conf": min_ocr_confidence,
        "preprocess": enable_preprocess,
        "easyocr_tuned": easyocr_tuned if backend == "easyocr" else None,
        "enable_spatial": enable_spatial,
        "device": plugin.device,
        "num_samples": len(per_sample),
        "mean_cer": round(statistics.mean(cers), 4) if cers else None,
        "mean_word_accuracy": round(statistics.mean(word_accs), 4) if word_accs else None,
        "vi_cer": round(statistics.mean(vi_cers), 4) if vi_cers else None,
        "vi_word_accuracy": round(statistics.mean(vi_word_accs), 4) if vi_word_accs else None,
        "en_cer": round(statistics.mean(en_cers), 4) if en_cers else None,
        "en_word_accuracy": round(statistics.mean(en_word_accs), 4) if en_word_accs else None,
        "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
    }
    return {"summary": summary, "details": per_sample}


def run_ocr_ablation(
    samples: Sequence[Dict[str, str]],
    enable_spatial: bool = True,
    lang_override: str | None = None,
    out_dir: Path | None = None,
) -> List[Dict[str, Any]]:
    """Compare OCR Baseline vs Tuned+Preprocess EasyOCR vs RapidOCR on the same dataset."""
    configs = [
        {
            "exp_name": "Exp A: EasyOCR Baseline (conf=0.60, raw)",
            "backend": "easyocr",
            "min_ocr_confidence": 0.60,
            "enable_preprocess": False,
            "easyocr_tuned": False,
        },
        {
            "exp_name": "Exp B: EasyOCR Improved (conf=0.30, CLAHE+tuned)",
            "backend": "easyocr",
            "min_ocr_confidence": 0.30,
            "enable_preprocess": True,
            "easyocr_tuned": True,
        },
        {
            "exp_name": "Exp C: RapidOCR PP-OCRv6 (conf=0.30, CLAHE)",
            "backend": "rapidocr",
            "min_ocr_confidence": 0.30,
            "enable_preprocess": True,
            "easyocr_tuned": False,
        },
        {
            "exp_name": "Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, CLAHE)",
            "backend": "rapidocr_vietocr",
            "min_ocr_confidence": 0.30,
            "enable_preprocess": True,
            "easyocr_tuned": False,
        },
    ]

    summaries: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(configs, start=1):
        print(f"\n--- Running Ablation [{idx}/{len(configs)}]: {cfg['exp_name']} ---")
        try:
            res = evaluate_ocr_dataset(
                samples=samples,
                backend=cfg["backend"],
                enable_spatial=enable_spatial,
                lang_override=lang_override,
                min_ocr_confidence=cfg["min_ocr_confidence"],
                enable_preprocess=cfg["enable_preprocess"],
                easyocr_tuned=cfg["easyocr_tuned"],
                exp_name=cfg["exp_name"],
            )
            summaries.append(res["summary"])
            if out_dir is not None and res["details"]:
                detail_path = out_dir / f"sang_ocr_details_exp{idx}_{cfg['backend']}.csv"
                with detail_path.open("w", encoding="utf-8-sig", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(res["details"][0].keys()))
                    writer.writeheader()
                    writer.writerows(res["details"])
        except Exception as exc:
            print(f"[WARN] Ablation config '{cfg['exp_name']}' failed: {exc}")
            summaries.append({"exp_name": cfg["exp_name"], "error": str(exc)})

    if out_dir is not None and summaries:
        ablation_csv = out_dir / "sang_ocr_ablation.csv"
        fieldnames = list(dict.fromkeys(k for row in summaries for k in row.keys()))
        with ablation_csv.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)
        print(f"\n[SAVED] OCR Ablation table -> {ablation_csv}")

        # Also export a clean Markdown table ready for the NLP final report
        md_lines = [
            "# Sang (Track C) — OCR Ablation Study Results",
            "",
            "| Experiment | CER (All) ↓ | Word Acc (All) ↑ | CER (VI) ↓ | Word Acc (VI) ↑ | CER (EN) ↓ | Word Acc (EN) ↑ | Mean Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for row in summaries:
            if "error" in row:
                md_lines.append(f"| {row['exp_name']} | ERROR | - | - | - | - | - | - |")
                continue
            md_lines.append(
                f"| {row['exp_name']} | {row.get('mean_cer', '-')} | "
                f"{(row.get('mean_word_accuracy') or 0) * 100:.2f}% | "
                f"{row.get('vi_cer', '-')} | {(row.get('vi_word_accuracy') or 0) * 100:.2f}% | "
                f"{row.get('en_cer', '-')} | {(row.get('en_word_accuracy') or 0) * 100:.2f}% | "
                f"{row.get('latency_mean_ms', '-')} |"
            )
        md_path = out_dir / "sang_ocr_ablation.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"[SAVED] OCR Ablation markdown -> {md_path}")

    return summaries


def benchmark_tts(
    lang: str = "vi",
    rates: Sequence[float] = (0.8, 1.0, 1.25, 1.5),
) -> Dict[str, Any]:
    """Benchmark TTSPlugin latency across speech rates."""
    plugin = TTSPlugin()
    test_cases = [
        (
            CaptionOutput(
                caption="Một hộp thuốc màu trắng đặt trên bàn gỗ",
                confidence=0.92,
                is_uncertain=False,
                latency_ms=120.0,
            ),
            OCRSafetyOutput(
                ocr_text="Paracetamol 500mg, uống sau ăn",
                spatial_hint="Có chai ở bên phải",
                confidence=0.89,
                latency_ms=180.0,
            ),
        ),
        (
            CaptionOutput(
                caption="Một ngã tư đông xe cộ vào buổi chiều",
                confidence=0.45,
                is_uncertain=True,
                latency_ms=140.0,
            ),
            OCRSafetyOutput(
                ocr_text="",
                spatial_hint="Chú ý: có ô tô rất gần ở giữa",
                confidence=0.0,
                latency_ms=90.0,
            ),
        ),
    ]

    results = []
    for rate in rates:
        latencies = []
        audio_sizes = []
        for cap, ocr in test_cases:
            out = plugin.format_and_speak(cap, ocr, lang=lang, speech_rate=rate)
            latencies.append(out.latency_ms)
            audio_sizes.append(len(out.audio_base64) if out.audio_base64 else 0)
        results.append(
            {
                "lang": lang,
                "speech_rate": rate,
                "latency_mean_ms": round(statistics.mean(latencies), 2),
                "latency_p95_ms": round(percentile(latencies, 95), 2),
                "avg_audio_b64_bytes": int(statistics.mean(audio_sizes)),
            }
        )
    return {"tts_benchmark": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Sang's OCR, Safety & TTS plugins")
    parser.add_argument("--gt-json", type=Path, default=None, help="Path to ground_truth.json")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to data/manifest.jsonl")
    parser.add_argument("--img-dir", type=Path, default=None, help="Base folder for images")
    parser.add_argument(
        "--backend",
        type=str,
        default="rapidocr_vietocr",
        choices=["rapidocr_vietocr", "rapidocr", "easyocr", "paddleocr"],
    )
    parser.add_argument("--min-conf", type=float, default=0.30, help="Minimum OCR confidence threshold")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable CLAHE/sharpen/pad preprocessing")
    parser.add_argument("--no-tuned", action="store_true", help="Disable tuned EasyOCR thresholds")
    parser.add_argument("--ablation", action="store_true", help="Run 3-way OCR Ablation (Exp A vs B vs C)")
    parser.add_argument("--no-spatial", action="store_true", help="Disable YOLOv8n spatial hints")
    parser.add_argument("--lang", type=str, default=None, help="Force language (vi or en)")
    parser.add_argument("--tts-only", action="store_true", help="Run only TTS latency benchmark")
    parser.add_argument("--skip-tts", action="store_true", help="Skip TTS benchmark to speed up OCR runs")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory to save CSV/JSON reports",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    if not args.tts_only:
        samples = load_ocr_samples(args.gt_json, args.manifest, args.img_dir)
        if not samples:
            print("[INFO] No OCR dataset provided. Running TTS benchmark only.")
        elif args.ablation:
            report["ocr_ablation"] = run_ocr_ablation(
                samples=samples,
                enable_spatial=not args.no_spatial,
                lang_override=args.lang,
                out_dir=args.out_dir,
            )
        else:
            ocr_eval = evaluate_ocr_dataset(
                samples=samples,
                backend=args.backend,
                enable_spatial=not args.no_spatial,
                lang_override=args.lang,
                min_ocr_confidence=args.min_conf,
                enable_preprocess=not args.no_preprocess,
                easyocr_tuned=not args.no_tuned,
            )
            report["ocr_eval"] = ocr_eval["summary"]

            csv_path = args.out_dir / "sang_ocr_eval_details.csv"
            if ocr_eval["details"]:
                with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(ocr_eval["details"][0].keys()))
                    writer.writeheader()
                    writer.writerows(ocr_eval["details"])
                print(f"[SAVED] OCR details -> {csv_path}")

    if not args.skip_tts:
        tts_lang = args.lang or "vi"
        report.update(benchmark_tts(lang=tts_lang))

    json_path = args.out_dir / "sang_eval_summary.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] Summary report -> {json_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
