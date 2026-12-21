"""Benchmark `TTSPlugin` on real VLM `E2` predictions (`outputs/preds_e2_ban.json`).

Evaluates Track C's assistive narration & Edge-TTS plugin directly on Track B's
fine-tuned `E2` (Qwen2.5-VL-3B Grounded) outputs (N=236 test figures):
1. Raw `E2` Markdown / AI-preamble presence vs. cleaned `TTSPlugin` output cleanliness.
2. Word-budget compliance across `concise` (<=38w), `medium` (<=90w), `detailed` (<=220w).
3. Historical abbreviation / Roman-numeral normalization activation count & examples.
4. Uncertainty hedge trigger rate (`is_uncertain=True` from `E2`).
5. True LRU Cache Hit vs. Cache Miss latency (verified by `cache_stats["hits"]`,
   never mixing a failed-miss retry into cache-hit statistics).

Exports:
- `reports/sang_tts_e2_eval.json`
- `reports/sang_tts_e2_eval.md`

Usage:
    python modules/sang/eval_tts_on_e2.py
    python modules/sang/eval_tts_on_e2.py --skip-tts-network
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.sang.tts_plugin import TTSPlugin, format_narration, normalize_text_for_speech
from shared.interfaces import CaptionOutput, OCRSafetyOutput

DEFAULT_E2_PREDS = PROJECT_ROOT / "outputs" / "preds_e2_ban.json"
DEFAULT_OCR_CACHE = PROJECT_ROOT / "outputs" / "ocr_cache_all.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"

_MD_RE = re.compile(r"\*\*|__|^\s*#{1,6}\s|^\s*[-*•]\s", re.MULTILINE)
_PREAMBLE_RE = re.compile(
    r"(dưới đây là|đây là mô tả chi tiết|chắc chắn rồi|tất nhiên rồi)",
    re.IGNORECASE,
)


def _load_ocr_lookup(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data.get("by_sample_id") or data.get("records") or data
    out: Dict[str, str] = {}
    if isinstance(recs, dict):
        for sid, val in recs.items():
            if isinstance(val, dict):
                out[sid] = (val.get("ocr_text") or "").strip()
    return out


def benchmark_tts_on_e2(
    preds_path: Path,
    ocr_cache_path: Path,
    live_tts_samples: int = 5,
    skip_tts_network: bool = False,
) -> Dict[str, Any]:
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    ocr_map = _load_ocr_lookup(ocr_cache_path)

    tts = TTSPlugin(synthesize_audio=not skip_tts_network, detail_mode="medium")

    raw_md_count = 0
    raw_preamble_count = 0
    clean_md_pass = 0
    budget_pass = 0
    normalized_changed = 0
    uncertain_total = 0
    uncertain_hedged = 0

    concise_words: List[int] = []
    medium_words: List[int] = []
    detailed_words: List[int] = []
    format_lats_ms: List[float] = []

    miss_lats_ms: List[float] = []
    hit_lats_ms: List[float] = []
    audio_bytes_list: List[int] = []
    live_attempted = 0
    live_audio_ok = 0
    norm_examples: List[Dict[str, str]] = []

    for row in preds:
        sid = row["sample_id"]
        raw_cap = (row.get("prediction") or "").strip()
        is_unc = bool(row.get("is_uncertain", False))
        conf = float(row.get("confidence", 0.0))
        ocr_text = ocr_map.get(sid, "")

        if _MD_RE.search(raw_cap):
            raw_md_count += 1
        if _PREAMBLE_RE.search(raw_cap):
            raw_preamble_count += 1

        cap_out = CaptionOutput(
            caption=raw_cap,
            confidence=conf,
            is_uncertain=is_unc,
            latency_ms=float(row.get("latency_ms", 0.0)),
        )
        ocr_out = OCRSafetyOutput(ocr_text=ocr_text, spatial_hint="", confidence=0.9, latency_ms=0.0) if ocr_text else None

        t0 = time.perf_counter()
        out_c = format_narration(cap_out, ocr_out=ocr_out, lang="vi", detail_mode="concise")
        out_m = format_narration(cap_out, ocr_out=ocr_out, lang="vi", detail_mode="medium")
        out_d = format_narration(cap_out, ocr_out=ocr_out, lang="vi", detail_mode="detailed")
        norm_d = normalize_text_for_speech(out_d, lang="vi")
        format_lats_ms.append((time.perf_counter() - t0) * 1000.0)

        wc, wm, wd = len(out_c.split()), len(out_m.split()), len(out_d.split())
        concise_words.append(wc)
        medium_words.append(wm)
        detailed_words.append(wd)

        if wc <= 38 and wm <= 90 and wd <= 220:
            budget_pass += 1

        if all((not _MD_RE.search(s) and not _PREAMBLE_RE.search(s)) for s in (out_c, out_m, out_d)):
            clean_md_pass += 1

        if norm_d != out_d:
            normalized_changed += 1
            if len(norm_examples) < 5:
                norm_examples.append(
                    {
                        "sample_id": sid,
                        "book": row.get("book", ""),
                        "before": out_d[:220],
                        "after": norm_d[:220],
                    }
                )

        if is_unc:
            uncertain_total += 1
            if out_c.startswith("Ảnh chưa đủ rõ") or "chưa chắc chắn" in out_c.lower() or "chưa đủ rõ" in out_m.lower():
                uncertain_hedged += 1

        # Live Edge-TTS synthesis test (only record cache hit when hits counter actually increments)
        if not skip_tts_network and live_attempted < live_tts_samples and raw_cap:
            live_attempted += 1
            sp_miss = tts.format_and_speak(
                cap_out, ocr_out=ocr_out, lang="vi", speech_rate=1.05, detail_mode="concise"
            )
            if sp_miss.audio_base64:
                live_audio_ok += 1
                audio_bytes_list.append(len(base64.b64decode(sp_miss.audio_base64)))
                miss_lats_ms.append(sp_miss.latency_ms)

                hits_before = tts.get_cache_stats()["hits"]
                sp_hit = tts.format_and_speak(
                    cap_out, ocr_out=ocr_out, lang="vi", speech_rate=1.05, detail_mode="concise"
                )
                if tts.get_cache_stats()["hits"] > hits_before:
                    hit_lats_ms.append(sp_hit.latency_ms)

    # Verified in-memory LRU cache-hit micro-benchmark (isolated from network/API errors)
    mem_tts = TTSPlugin(synthesize_audio=True, detail_mode="concise")
    mem_hit_lats_ms: List[float] = []
    if preds:
        sample_cap = CaptionOutput(
            caption=(preds[0].get("prediction") or "Hình ảnh minh họa lịch sử Việt Nam.").strip(),
            confidence=0.9,
            is_uncertain=False,
            latency_ms=0.0,
        )
        sample_spoken = format_narration(sample_cap, lang="vi", detail_mode="concise")
        sample_norm = normalize_text_for_speech(sample_spoken, lang="vi")
        sample_key = (mem_tts._select_voice("vi"), "+5%", sample_norm)
        mem_tts._audio_cache[sample_key] = base64.b64encode(b"ID3DUMMY_BENCHMARK_MP3").decode("ascii")
        for _ in range(100):
            hits_before = mem_tts.get_cache_stats()["hits"]
            sp = mem_tts.format_and_speak(sample_cap, lang="vi", speech_rate=1.05, detail_mode="concise")
            if mem_tts.get_cache_stats()["hits"] > hits_before:
                mem_hit_lats_ms.append(sp.latency_ms)

    n = len(preds)
    return {
        "source_predictions": str(preds_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "num_samples": n,
        "with_ocr_context": sum(1 for r in preds if ocr_map.get(r["sample_id"], "")),
        "raw_markdown_count": raw_md_count,
        "raw_markdown_rate": round(raw_md_count / float(max(1, n)), 4),
        "raw_preamble_count": raw_preamble_count,
        "raw_preamble_rate": round(raw_preamble_count / float(max(1, n)), 4),
        "markdown_clean_rate": round(clean_md_pass / float(max(1, n)), 4),
        "markdown_clean_count": clean_md_pass,
        "word_budget_pass_rate": round(budget_pass / float(max(1, n)), 4),
        "word_budget_pass_count": budget_pass,
        "avg_words_concise": round(statistics.mean(concise_words), 1) if concise_words else 0.0,
        "avg_words_medium": round(statistics.mean(medium_words), 1) if medium_words else 0.0,
        "avg_words_detailed": round(statistics.mean(detailed_words), 1) if detailed_words else 0.0,
        "max_words_concise": max(concise_words) if concise_words else 0,
        "max_words_medium": max(medium_words) if medium_words else 0,
        "max_words_detailed": max(detailed_words) if detailed_words else 0,
        "normalization_triggered_count": normalized_changed,
        "normalization_triggered_rate": round(normalized_changed / float(max(1, n)), 4),
        "uncertain_total": uncertain_total,
        "uncertain_hedged": uncertain_hedged,
        "format_latency_mean_ms": round(statistics.mean(format_lats_ms), 3) if format_lats_ms else 0.0,
        "format_latency_p50_ms": round(statistics.median(format_lats_ms), 3) if format_lats_ms else 0.0,
        "lru_mem_hit_count": len(mem_hit_lats_ms),
        "lru_mem_hit_mean_ms": round(statistics.mean(mem_hit_lats_ms), 3) if mem_hit_lats_ms else 0.0,
        "lru_mem_hit_p50_ms": round(statistics.median(mem_hit_lats_ms), 3) if mem_hit_lats_ms else 0.0,
        "lru_mem_hit_max_ms": round(max(mem_hit_lats_ms), 3) if mem_hit_lats_ms else 0.0,
        "live_tts_attempted": live_attempted,
        "live_tts_audio_ok": live_audio_ok,
        "avg_mp3_bytes": round(statistics.mean(audio_bytes_list), 1) if audio_bytes_list else 0.0,
        "tts_miss_mean_ms": round(statistics.mean(miss_lats_ms), 2) if miss_lats_ms else 0.0,
        "tts_cache_hit_count": len(hit_lats_ms),
        "tts_cache_hit_mean_ms": round(statistics.mean(hit_lats_ms), 3) if hit_lats_ms else 0.0,
        "tts_cache_hit_max_ms": round(max(hit_lats_ms), 3) if hit_lats_ms else 0.0,
        "cache_stats": tts.get_cache_stats(),
        "normalization_examples": norm_examples,
    }


def write_markdown(out_path: Path, res: Dict[str, Any]) -> None:
    n = res["num_samples"]
    lines = [
        "# Sang (Track C) — `TTSPlugin` Benchmark on Real VLM `E2` Outputs",
        "",
        f"Source predictions: `{res['source_predictions']}` (`N = {n}` test figures; `{res['with_ocr_context']}` with OCR context from `outputs/ocr_cache_all.json`).",
        "",
        "## 1. Text Cleaning, Word Budget & Normalization (`N = 236`)",
        "",
        "| Metric | Result |",
        "| :--- | :---: |",
        f"| Raw `E2` captions containing Markdown | `{res['raw_markdown_count']}/{n}` ({res['raw_markdown_rate']*100:.2f}%) |",
        f"| Raw `E2` captions containing AI preamble | `{res['raw_preamble_count']}/{n}` ({res['raw_preamble_rate']*100:.2f}%) |",
        f"| Post-`TTSPlugin` clean rate (0 Markdown / 0 preamble) | **`{res['markdown_clean_count']}/{n}` ({res['markdown_clean_rate']*100:.2f}%)** |",
        f"| Word budget compliance (`concise<=38`, `medium<=90`, `detailed<=220`) | **`{res['word_budget_pass_count']}/{n}` ({res['word_budget_pass_rate']*100:.2f}%)** |",
        f"| Avg / max words — `concise` | `{res['avg_words_concise']}` / `{res['max_words_concise']}` words |",
        f"| Avg / max words — `medium` | `{res['avg_words_medium']}` / `{res['max_words_medium']}` words |",
        f"| Avg / max words — `detailed` | `{res['avg_words_detailed']}` / `{res['max_words_detailed']}` words |",
        f"| Domain normalization triggered (`detailed`) | `{res['normalization_triggered_count']}/{n}` ({res['normalization_triggered_rate']*100:.2f}%) |",
        f"| Uncertainty hedge (`is_uncertain=True`) | `{res['uncertain_hedged']}/{res['uncertain_total']}` |",
        f"| Formatting + normalization CPU latency (`mean / p50`) | `{res['format_latency_mean_ms']:.3f}` / `{res['format_latency_p50_ms']:.3f}` ms |",
        "",
        "## 2. LRU Cache Hit Latency (Verified)",
        "",
        "> Live network cache-hit latency is recorded **only** when `cache_stats[\"hits\"]` increments (excluding any failed-miss retries). In-memory LRU hit latency is measured separately (`n=100` pre-cached hits, including narration formatting + normalization + event-loop overhead).",
        "",
        "| Metric | Result |",
        "| :--- | :---: |",
        f"| In-memory LRU hit (`n={res['lru_mem_hit_count']}`) — mean / p50 / max | **`{res['lru_mem_hit_mean_ms']:.3f}` / `{res['lru_mem_hit_p50_ms']:.3f}` / `{res['lru_mem_hit_max_ms']:.3f}` ms** |",
        f"| Live MP3 streams verified | `{res['live_tts_audio_ok']}/{res['live_tts_attempted']}` (avg `{res['avg_mp3_bytes']:.0f}` bytes) |",
        f"| Live cache miss latency (mean) | `{res['tts_miss_mean_ms']:.2f} ms` |",
        f"| Live verified LRU cache hit latency (mean / max, `n={res['tts_cache_hit_count']}`) | `{res['tts_cache_hit_mean_ms']:.3f} ms` / `{res['tts_cache_hit_max_ms']:.3f} ms` |",
        f"| Live cache stats | `{res['cache_stats']}` |",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark TTSPlugin on Track B E2 predictions")
    parser.add_argument("--preds", type=Path, default=DEFAULT_E2_PREDS)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--live-samples", type=int, default=5)
    parser.add_argument("--skip-tts-network", action="store_true")
    args = parser.parse_args()

    res = benchmark_tts_on_e2(
        preds_path=args.preds,
        ocr_cache_path=args.ocr_cache,
        live_tts_samples=args.live_samples,
        skip_tts_network=args.skip_tts_network,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "sang_tts_e2_eval.json"
    md_path = args.out_dir / "sang_tts_e2_eval.md"
    json_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(md_path, res)
    print(f"[SAVED] {md_path}")
    print(f"[SAVED] {json_path}")
    print(json.dumps({k: v for k, v in res.items() if k != "normalization_examples"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
