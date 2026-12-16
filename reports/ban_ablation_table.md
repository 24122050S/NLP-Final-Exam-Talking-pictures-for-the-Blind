# Track B (Bản) — Unified Ablation Evaluation Report

## 1. Overall Test Split Results

| Experiment | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | 236 | 14.12 | 4.11 | 17.43 | 0.256 | 84.02 | 27.66 | 47.90 | 0.47% | 22404.1 |
| E2: Qwen2.5-VL-3B Grounded | 236 | 27.00 | 16.57 | 37.00 | 0.895 | 88.14 | 43.53 | 55.15 | 0.41% | 57401.5 |
| E2-Greedy: Decoding Ablation | 60 | 32.07 | 23.04 | 41.31 | 1.079 | 89.10 | 66.68 | 70.89 | 14.19% | 67954.8 |
| E3: Qwen2-VL-2B Grounded | 236 | 23.23 | 9.36 | 27.74 | 0.384 | 87.50 | 47.63 | 42.51 | 0.35% | 28043.3 |

## 2. Breakdown by Document Type (`Picture Book` vs `SGK`) & `Has-OCR-Text`

| Experiment | Slice | N | ROUGE-L ↑ | BLEU-4 ↑ | CIDEr-D ↑ | Entity F1 ↑ | OCR Rec ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | `picture_book` | 96 | 15.34 | 4.14 | 0.228 | 30.67 | 52.91 |
| B0: Zero-Shot Qwen2.5-VL-3B | `sgk` | 140 | 13.29 | 4.06 | 0.256 | 25.60 | 46.33 |
| B0: Zero-Shot Qwen2.5-VL-3B | `has_text` | 94 | 14.63 | 5.21 | 0.355 | 28.74 | 47.90 |
| E2: Qwen2.5-VL-3B Grounded | `picture_book` | 96 | 27.90 | 17.28 | 0.823 | 50.77 | 46.54 |
| E2: Qwen2.5-VL-3B Grounded | `sgk` | 140 | 26.39 | 15.98 | 0.910 | 38.57 | 57.85 |
| E2: Qwen2.5-VL-3B Grounded | `has_text` | 94 | 25.40 | 14.59 | 0.889 | 36.31 | 55.15 |
| E2-Greedy: Decoding Ablation | `picture_book` | 60 | 32.07 | 23.04 | 1.079 | 66.68 | 70.89 |
| E2-Greedy: Decoding Ablation | `has_text` | 17 | 33.40 | 26.27 | 1.588 | 70.62 | 70.89 |
| E3: Qwen2-VL-2B Grounded | `picture_book` | 96 | 23.53 | 8.78 | 0.247 | 62.08 | 29.36 |
| E3: Qwen2-VL-2B Grounded | `sgk` | 140 | 23.03 | 9.61 | 0.466 | 37.71 | 46.64 |
| E3: Qwen2-VL-2B Grounded | `has_text` | 94 | 22.67 | 9.14 | 0.471 | 32.51 | 42.51 |
