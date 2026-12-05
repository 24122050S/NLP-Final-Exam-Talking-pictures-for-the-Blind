# Sang (Track C) — Real Vietnamese History Dataset Evaluation

Source dataset: `Dataset- History-23125009_23125018_23125019_23125090.zip` (`10` real Vietnamese textbook timelines/diagrams/charts/maps + `20` real `figure_detail` captions).

## 1. Real History OCR 4-Way Ablation (10 Real Vietnamese Textbook Figures)

| Experiment | Token F1 (VI Diacritics) ↑ | CER ↓ | Word Acc ↑ | Mean Latency (ms) | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (conf=0.60, raw) | 58.34% | 0.4523 | 45.01% | 331.12 | 254.50 |
| Exp B: EasyOCR Improved (conf=0.30, CLAHE+tuned) | 65.55% | 0.3318 | 52.86% | 652.36 | 488.41 |
| Exp C: RapidOCR PP-OCRv6 (conf=0.30, CLAHE) | 54.84% | 0.2657 | 41.79% | 541.35 | 521.26 |
| Exp D: RapidOCR + VietOCR Hybrid (conf=0.30, CLAHE) | 87.99% | 0.1951 | 70.09% | 648.73 | 625.85 |

## 2. Real History Caption Cleaning & Edge-TTS Benchmark (20 Real `figure_detail` Captions)

- **Markdown & AI-preamble clean rate:** `100.0%` (`20/20`)
- **Word budget compliance (`concise <= 38w`, `medium <= 90w`, `detailed <= 220w`):** `100.0%`
- **Average spoken length:** concise `20.2 words` | medium `56.4 words` | detailed `167.6 words`
- **Edge-TTS latency:** cache miss `840.85 ms` → LRU cache hit **`0.77 ms`** (`5/5` MP3 streams verified)

## 3. Reading-Order & Watermark Suppression Ablation (Row-Sort → +XY-Cut → +Watermark Filter)

All 4 OCR backends evaluated on the exact same 10 real Vietnamese History textbook figures (Tesla T4 GPU, Colab):

| Experiment | CER (Before) | CER (After XY-Cut + WM Filter) | Δ CER | Word Acc (Before) | Word Acc (After XY-Cut + WM Filter) | Δ Word Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline | 0.5057 | **0.4523** | -0.0534 | 37.85% | **45.01%** | +7.16% |
| Exp B: EasyOCR Improved | 0.4434 | **0.3318** | -0.1116 | 37.48% | **52.86%** | +15.38% |
| Exp C: RapidOCR PP-OCRv6 | 0.3888 | **0.2657** | -0.1231 | 32.98% | **41.79%** | +8.81% |
| **Exp D: RapidOCR + VietOCR Hybrid** | 0.3510 | **0.1951** | **-0.1559 (-44.4%)** | 51.18% | **70.09%** | **+18.91%** |

### Progressive Step Breakdown (`Exp D: RapidOCR + VietOCR Hybrid`)

| Upgrade Stage | CER ↓ | Word Acc ↑ | Key Impact |
| :--- | :---: | :---: | :--- |
| Stage 0 — Horizontal Row-Sort Baseline | 0.3510 | 51.18% | Multi-column cards interleaved; NXB watermarks read as text |
| Stage 1 — + Layout-Aware Recursive XY-Cut + Soft-Wrap Merge | 0.2147 | 68.18% | `hist_01` → `100%`, `hist_03` → `100%`, `hist_02` → `81.0%`, 0 regression on charts |
| **Stage 2 — + Bright-Background Watermark Suppression + Auto-Deskew** | **0.1951** | **70.09%** | `hist_05` → **`97.2%` (`CER 0.006`)**, `hist_07` → `64.5%`, `hist_08` → `60.7%` |

### Per-Image Highlights (`Exp D`, Before → Final)

| Sample | Layout Type | CER (Before → Final) | Word Acc (Before → Final) | Token F1 | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `hist_01` | Timeline | `0.200 → 0.000` | `73.3% → 100.0%` | 100.0% | Perfect reading order (`Chúa Giê-su ra đời`) |
| `hist_02` | Org chart (3 cards) | `0.423 → 0.106` | `57.1% → 81.0%` | 85.0% | Separated all 3 institution cards cleanly |
| `hist_03` | Concept diagram (4 cards) | `0.530 → 0.000` | `24.5% → 100.0%` | 100.0% | All 4 tightly-spaced cards separated (**+75.5% WAcc**) |
| `hist_05` | Multi-event timeline + watermark | `0.418 → 0.006` | `45.1% → 97.2%` | 97.2% | Watermark erased + cards separated (**+52.1% WAcc**) |
| `hist_06` | WW1 timeline | `0.519 → 0.424` | `34.0% → 46.8%` | 97.9% | Rightmost phase card isolated cleanly |
| `hist_07` | Dual-axis bar chart + logo | `0.176 → 0.167` | `58.1% → 64.5%` | 73.7% | Watermark logo cleared + row order preserved |
| `hist_08` | Dual-axis bar chart + watermark | `0.317 → 0.250` | `57.1% → 60.7%` | 74.1% | `"SỐNG"` watermark erased; axis labels recovered |
| `hist_09` | GDP bar chart | `0.038 → 0.038` | `86.4% → 86.4%` | 90.5% | Preserved clean row order (0 regression) |

