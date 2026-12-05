# Sang (Track C) — Real Vietnamese History Dataset Evaluation

Source dataset: `Dataset- History-23125009_23125018_23125019_23125090.zip` (`10` real Vietnamese textbook timelines/diagrams/charts/maps + `20` real `figure_detail` captions).

## 1. Real History OCR 4-Way Ablation (10 Real Vietnamese Textbook Figures)

| Experiment | Token F1 (VI Diacritics) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (conf=0.60, raw) | 58.34% | 0.5057 | 37.85% | 368.51 | 260.09 |
| Exp B: EasyOCR Improved (conf=0.30, CLAHE+tuned) | 63.16% | 0.4434 | 37.48% | 507.57 | 445.39 |
| Exp C: RapidOCR PP-OCRv6 (conf=0.30, CLAHE) | 56.29% | 0.3888 | 32.98% | 664.64 | 709.06 |
| Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, CLAHE) | 89.00% | 0.3510 | 51.18% | 524.32 | 481.35 |

## 2. Real History Caption Cleaning & Edge-TTS Benchmark (20 Real `figure_detail` Captions)

- **Markdown & AI-preamble clean rate:** `100.0%` (`20/20`)
- **Word budget compliance (`concise <= 38w`, `medium <= 90w`, `detailed <= 220w`):** `100.0%`
- **Average spoken length:** concise `20.2 words` | medium `56.4 words` | detailed `167.6 words`
- **Edge-TTS latency:** cache miss `1000.01 ms` → LRU cache hit **`0.94 ms`** (`5/5` MP3 streams verified)
