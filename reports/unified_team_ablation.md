# Unified Team Ablation Report (`main` — Complete 6-Model Evaluation Across All 4 Tracks)

- **Frozen Manifest:** `data/manifest.jsonl` (`N=236` book-level Test: *Hai Bà Trưng* 96 + *SGK LS&ĐL 9* 140)
- **Gold Test Subset:** `data/gold_test_subset.jsonl` (`60` stratified samples; **`60/60` visually human-verified** across all 4 reviewers: Dat [15] + Bản [15] + Sang [15] + Tài [15])
- **GPU BERTScore (`xlm-roberta-base`):** Carried verbatim from 5-way GPU run (`reports/dat_ablation_5way.json`).

## 1. Full Held-Out Test Split (`N = 236`)

| Experiment | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | Unc% | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | 236 | 14.12 | 4.11 | 17.43 | 0.256 | 84.02 | 27.66 | 47.90 | 0.47% | 84.3% | 22404.1 |
| B0: Zero-Shot Pretrained VLM | 236 | 14.69 | 3.27 | 16.54 | 0.189 | 84.72 | 38.72 | 50.00 | 0.36% | 99.6% | 15543.5 |
| B1: Standard QLoRA (Raw) | 236 | 26.98 | 14.99 | 35.20 | 0.823 | 88.07 | 46.24 | 61.76 | 0.57% | 10.6% | 50962.9 |
| E1: + Data Cleaning & Norm | 236 | 28.04 | 16.79 | 36.93 | 0.943 | 88.30 | 48.98 | 63.13 | 0.50% | 11.0% | 47064.2 |
| E2: Qwen2.5-VL-3B Grounded | 236 | 27.00 | 16.57 | 37.00 | 0.895 | 88.14 | 43.53 | 55.15 | 0.41% | 12.7% | 57401.5 |
| E3: Qwen2-VL-2B Grounded | 236 | 23.23 | 9.36 | 27.74 | 0.384 | 87.50 | 47.63 | 42.51 | 0.35% | 23.3% | 28043.3 |

## 2. Human-Verified Gold Test Subset (`N = 60`: Dat 15 + Bản 15 + Sang 15 + Tài 15)

| Experiment | Gold Slice | N | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | Entity F1 ↑ | OCR Rec ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: Zero-Shot Qwen2.5-VL-3B | `gold_verified_60` | 60 | 13.35 | 4.37 | 19.11 | 0.230 | 28.33 | 53.77 |
| B0: Zero-Shot Pretrained VLM | `gold_verified_60` | 60 | 14.33 | 3.96 | 19.38 | 0.235 | 34.34 | 64.77 |
| B1: Standard QLoRA (Raw) | `gold_verified_60` | 60 | 20.11 | 7.87 | 33.95 | 0.221 | 44.83 | 74.16 |
| E1: + Data Cleaning & Norm | `gold_verified_60` | 60 | 20.10 | 7.80 | 34.83 | 0.150 | 47.35 | 72.51 |
| E2: Qwen2.5-VL-3B Grounded | `gold_verified_60` | 60 | 18.37 | 6.38 | 33.59 | 0.128 | 45.88 | 64.67 |
| E3: Qwen2-VL-2B Grounded | `gold_verified_60` | 60 | 18.88 | 7.24 | 27.71 | 0.238 | 41.97 | 53.36 |
