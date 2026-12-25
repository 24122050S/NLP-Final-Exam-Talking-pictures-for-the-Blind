# Track B (Bản) — Unified Ablation Evaluation Report

## 1. Overall Test Split Results

| Experiment | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | 236 | 14.12 | 4.11 | 17.43 | 0.256 | 84.02 | 27.66 | 47.90 | 0.47% | 22404.1 |
| B1: Standard QLoRA (Raw) | 236 | 26.98 | 14.99 | 35.20 | 0.823 | 88.07 | 46.24 | 61.76 | 0.57% | 50962.9 |
| E1: + Data Cleaning & Norm | 236 | 28.04 | 16.79 | 36.93 | 0.943 | 88.30 | 48.98 | 63.13 | 0.50% | 47064.2 |
| E2: Qwen2.5-VL-3B Grounded | 236 | 27.00 | 16.57 | 37.00 | 0.895 | 88.14 | 43.53 | 55.15 | 0.41% | 57401.5 |
| E3: Qwen2-VL-2B Grounded | 236 | 23.23 | 9.36 | 27.74 | 0.384 | 87.50 | 47.63 | 42.51 | 0.35% | 28043.3 |

## 2. Breakdown by Document Type (`Picture Book` vs `SGK`) & `Has-OCR-Text`

| Experiment | Slice | N | ROUGE-L ↑ | BLEU-4 ↑ | CIDEr-D ↑ | Entity F1 ↑ | OCR Rec ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | `picture_book` | 96 | 15.34 | 4.14 | 0.228 | 30.67 | 52.91 |
| B0: Zero-Shot Qwen2.5-VL-3B | `sgk` | 140 | 13.29 | 4.06 | 0.256 | 25.60 | 46.33 |
| B0: Zero-Shot Qwen2.5-VL-3B | `has_text` | 94 | 14.63 | 5.21 | 0.355 | 28.74 | 47.90 |
| B0: Zero-Shot Qwen2.5-VL-3B | `gold_test` | 60 | 13.29 | 3.56 | 0.228 | 30.74 | 53.77 |
| B1: Standard QLoRA (Raw) | `picture_book` | 96 | 27.25 | 15.31 | 0.739 | 47.20 | 63.46 |
| B1: Standard QLoRA (Raw) | `sgk` | 140 | 26.79 | 14.71 | 0.852 | 45.57 | 61.22 |
| B1: Standard QLoRA (Raw) | `has_text` | 94 | 26.03 | 14.65 | 0.909 | 38.61 | 61.76 |
| B1: Standard QLoRA (Raw) | `gold_test` | 60 | 25.80 | 14.50 | 0.813 | 51.50 | 74.16 |
| E1: + Data Cleaning & Norm | `picture_book` | 96 | 28.98 | 17.30 | 0.857 | 58.10 | 65.65 |
| E1: + Data Cleaning & Norm | `sgk` | 140 | 27.39 | 16.32 | 0.976 | 42.73 | 62.34 |
| E1: + Data Cleaning & Norm | `has_text` | 94 | 26.64 | 16.49 | 1.060 | 44.87 | 63.13 |
| E1: + Data Cleaning & Norm | `gold_test` | 60 | 27.38 | 16.68 | 0.962 | 54.17 | 72.51 |
| E2: Qwen2.5-VL-3B Grounded | `picture_book` | 96 | 27.90 | 17.28 | 0.823 | 50.77 | 46.54 |
| E2: Qwen2.5-VL-3B Grounded | `sgk` | 140 | 26.39 | 15.98 | 0.910 | 38.57 | 57.85 |
| E2: Qwen2.5-VL-3B Grounded | `has_text` | 94 | 25.40 | 14.59 | 0.889 | 36.31 | 55.15 |
| E2: Qwen2.5-VL-3B Grounded | `gold_test` | 60 | 26.41 | 16.58 | 0.900 | 53.24 | 64.67 |
| E3: Qwen2-VL-2B Grounded | `picture_book` | 96 | 23.53 | 8.78 | 0.247 | 62.08 | 29.36 |
| E3: Qwen2-VL-2B Grounded | `sgk` | 140 | 23.03 | 9.61 | 0.466 | 37.71 | 46.64 |
| E3: Qwen2-VL-2B Grounded | `has_text` | 94 | 22.67 | 9.14 | 0.471 | 32.51 | 42.51 |
| E3: Qwen2-VL-2B Grounded | `gold_test` | 60 | 23.00 | 9.34 | 0.344 | 48.91 | 53.36 |
