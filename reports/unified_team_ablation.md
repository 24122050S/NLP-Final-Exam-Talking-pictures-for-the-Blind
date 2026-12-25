# Unified Team Ablation Report (`main` — Complete 6-Model Evaluation Across All 4 Tracks)

- **Frozen Manifest:** `data/manifest.jsonl` (`N=236` book-level Test: *Hai Bà Trưng* 96 + *SGK LS&ĐL 9* 140)
- **Gold Test Subset:** `data/gold_test_subset.jsonl` (`60` stratified samples; **`30/60` visually human-verified** by Sang [15] + Bản [15])
- **GPU BERTScore (`xlm-roberta-base`):** Carried verbatim from 5-way GPU run (`reports/dat_ablation_5way.json`).

## 1. Full Held-Out Test Split (`N = 236`)

| Experiment | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | Unc% | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | 236 | 14.12 | 4.11 | 17.43 | 0.256 | 84.02 | 27.66 | 47.90 | 0.47% | 84.3% | 22404.1 |
| B0: Zero-Shot Pretrained VLM | 236 | 14.69 | 3.27 | 16.54 | 0.189 | — | 38.72 | 50.00 | 0.36% | 99.6% | 15543.5 |
| B1: Standard QLoRA (Raw) | 236 | 26.98 | 14.99 | 35.20 | 0.823 | 88.07 | 46.24 | 61.76 | 0.57% | 10.6% | 50962.9 |
| E1: + Data Cleaning & Norm | 236 | 28.04 | 16.79 | 36.93 | 0.943 | 88.30 | 48.98 | 63.13 | 0.50% | 11.0% | 47064.2 |
| E2: Qwen2.5-VL-3B Grounded | 236 | 27.00 | 16.57 | 37.00 | 0.895 | 88.14 | 43.53 | 55.15 | 0.41% | 12.7% | 57401.5 |
| E3: Qwen2-VL-2B Grounded | 236 | 23.23 | 9.36 | 27.74 | 0.384 | 87.50 | 47.63 | 42.51 | 0.35% | 23.3% | 28043.3 |

## 2. Human-Verified Gold Test Subset (`N = 30`: Sang 15 + Bản 15) & Full Gold Subset (`N = 60`)

| Experiment | Gold Slice | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | Entity F1 ↑ | OCR Rec ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | `gold_verified_30` | 30 | 12.55 | 3.67 | 17.64 | 0.242 | 24.74 | 43.89 |
| B0: Zero-Shot Qwen2.5-VL-3B | `gold_test` | 60 | 13.29 | 4.58 | 17.74 | 0.270 | 26.26 | 53.77 |
| B0: Zero-Shot Pretrained VLM | `gold_verified_30` | 30 | 14.87 | 3.39 | 19.97 | 0.224 | 29.65 | 51.76 |
| B0: Zero-Shot Pretrained VLM | `gold_test` | 60 | 14.38 | 4.06 | 18.29 | 0.208 | 33.98 | 64.77 |
| B1: Standard QLoRA (Raw) | `gold_verified_30` | 30 | 19.59 | 7.76 | 34.22 | 0.238 | 41.17 | 73.10 |
| B1: Standard QLoRA (Raw) | `gold_test` | 60 | 22.29 | 12.73 | 34.47 | 0.542 | 45.20 | 74.16 |
| E1: + Data Cleaning & Norm | `gold_verified_30` | 30 | 19.97 | 8.06 | 35.99 | 0.109 | 49.79 | 76.65 |
| E1: + Data Cleaning & Norm | `gold_test` | 60 | 22.97 | 12.81 | 36.01 | 0.479 | 47.81 | 72.51 |
| E2: Qwen2.5-VL-3B Grounded | `gold_verified_30` | 30 | 18.35 | 6.22 | 33.86 | 0.107 | 36.35 | 63.65 |
| E2: Qwen2.5-VL-3B Grounded | `gold_test` | 60 | 21.89 | 12.14 | 35.09 | 0.484 | 46.19 | 64.67 |
| E3: Qwen2-VL-2B Grounded | `gold_verified_30` | 30 | 18.87 | 6.84 | 28.05 | 0.269 | 32.64 | 40.08 |
| E3: Qwen2-VL-2B Grounded | `gold_test` | 60 | 20.93 | 10.42 | 28.24 | 0.326 | 41.65 | 53.36 |
