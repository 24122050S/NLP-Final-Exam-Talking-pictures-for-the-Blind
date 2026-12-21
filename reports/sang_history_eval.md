# Sang (Track C) — Real Vietnamese History Dataset Evaluation

Source dataset: `Dataset/` (`55` real Vietnamese textbook & picture-book figures across `14` books + `70` real `figure_detail` captions).

## 1. Real History OCR 4-Way Ablation (55 Real Vietnamese History Figures)

| Experiment | Token F1 (VI Diacritics) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (conf=0.60, raw) | 67.08% | 0.3412 | 53.81% | 405.57 | 279.66 |
| Exp B: EasyOCR Improved (conf=0.30, Adaptive+tuned) | 73.86% | 0.2408 | 60.59% | 749.10 | 671.53 |
| Exp C: RapidOCR PP-OCRv6 (conf=0.30, Adaptive) | 49.23% | 0.2404 | 39.55% | 606.42 | 571.45 |
| Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, Adaptive+XY-Cut) | 92.12% | 0.1493 | 78.96% | 695.84 | 613.13 |

### Per-Category Breakdown — Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, Adaptive+XY-Cut)

| Figure Category | Count | Token F1 (VI) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `book_cover` | 11 | 91.98% | 0.0226 | 91.71% | 423.97 |
| `chart` | 7 | 83.07% | 0.1245 | 74.24% | 461.90 |
| `concept_diagram` | 8 | 98.57% | 0.0922 | 88.30% | 761.22 |
| `historical_map` | 7 | 80.23% | 0.3404 | 56.19% | 1115.81 |
| `org_chart` | 3 | 98.33% | 0.0783 | 91.70% | 471.11 |
| `timeline` | 19 | 96.22% | 0.1967 | 75.77% | 792.66 |

## 2. Real History Caption Cleaning & Edge-TTS Benchmark (70 Real `figure_detail` Captions)

- **Markdown & AI-preamble clean rate:** `100.0%` (`70/70`)
- **Word budget compliance (`concise <= 38w`, `medium <= 90w`, `detailed <= 220w`):** `100.0%`
- **Average spoken length:** concise `20.4 words` | medium `55.6 words` | detailed `166.4 words`
- **Edge-TTS latency (archived T4 run):** cache miss `17070.09 ms` → raw 2nd-call average `3448.89 ms` (`4/5` MP3 streams verified; `cache_stats`: `hits=4, misses=6, edge_retries=3`).
  - *Ghi chú đối soát:* Trong lần chạy cũ, `1/5` mẫu thất bại ở lượt đầu (`audio_base64=None`) nên lượt gọi thứ hai thực chất là **cache miss & retry mạng**, làm kéo trung bình từ mức cache hit thực tế lên `3448.89 ms`. Đã sửa logic đếm hit trong `modules/sang/eval_history_dataset.py` và đo tách biệt LRU cache hit + benchmark trên 236 dự đoán `E2` thật tại [`reports/sang_tts_e2_eval.md`](sang_tts_e2_eval.md) (**in-memory LRU hit: p50 `1.385 ms`, mean `1.524 ms`, `n=100`**).
