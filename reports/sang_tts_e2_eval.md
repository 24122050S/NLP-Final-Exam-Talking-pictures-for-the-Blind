# Sang (Track C) — `TTSPlugin` Benchmark on Real VLM `E2` Outputs

Source predictions: `outputs/preds_e2_ban.json` (`N = 236` test figures; `94` with OCR context from `outputs/ocr_cache_all.json`).

## 1. Text Cleaning, Word Budget & Normalization (`N = 236`)

| Metric | Result |
| :--- | :---: |
| Raw `E2` captions containing Markdown | `0/236` (0.00%) |
| Raw `E2` captions containing AI preamble | `0/236` (0.00%) |
| Post-`TTSPlugin` clean rate (0 Markdown / 0 preamble) | **`236/236` (100.00%)** |
| Word budget compliance (`concise<=38`, `medium<=90`, `detailed<=220`) | **`236/236` (100.00%)** |
| Avg / max words — `concise` | `24.1` / `38` words |
| Avg / max words — `medium` | `61.9` / `90` words |
| Avg / max words — `detailed` | `174.6` / `220` words |
| Domain normalization triggered (`detailed`) | `6/236` (2.54%) |
| Uncertainty hedge (`is_uncertain=True`) | `30/30` |
| Formatting + normalization CPU latency (`mean / p50`) | `3.246` / `2.875` ms |

## 2. LRU Cache Hit Latency (Verified)

> Live network cache-hit latency is recorded **only** when `cache_stats["hits"]` increments (excluding any failed-miss retries). In-memory LRU hit latency is measured separately (`n=100` pre-cached hits, including narration formatting + normalization + event-loop overhead).

| Metric | Result |
| :--- | :---: |
| In-memory LRU hit (`n=100`) — mean / p50 / max | **`1.524` / `1.385` / `5.290` ms** |
| Live MP3 streams verified | `0/0` (avg `0` bytes) |
| Live cache miss latency (mean) | `0.00 ms` |
| Live verified LRU cache hit latency (mean / max, `n=0`) | `0.000 ms` / `0.000 ms` |
| Live cache stats | `{'hits': 0, 'misses': 0, 'size': 0, 'max_size': 128, 'edge_retries': 0, 'fallback_hits': 0}` |
