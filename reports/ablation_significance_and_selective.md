# OCR-Gated Selective Routing (`E4-Selective`) & Paired Bootstrap Significance Report

## 1. `E4-Selective` (OCR-Gated Routing: `has_text=False -> E1`, `has_text=True -> E2`)

- **Routing Split (`N=236`):** `142` visual-only figures → `E1` (`image_only`) | `94` text-bearing figures → `E2` (`OCR+Context Grounded`).
- **Zero Test Leakage:** Gate uses solely Track C's input `OCRSafetyPlugin` output (`outputs/ocr_cache_all.json`).

| System | R-L (236) | B-4 (236) | MET (236) | CIDEr (236) | Ent.F1 (236) | G60-MET | G60-EntF1 | Halluc (N=50) ↓ | Judge Visual | Judge Fact | Judge Clarity | **Judge Avg ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Cleaned QLoRA (Dat) | 28.04 | 16.79 | 36.93 | 0.943 | 48.98 | 34.83 | 47.35 | 20.57% | 2.70 | 2.78 | 2.16 | **2.55** |
| `E2`: Grounded 3B (Ban) | 27.00 | 16.57 | 37.00 | 0.895 | 43.53 | 33.59 | 45.88 | 20.98% | 2.82 | 2.86 | 2.02 | **2.57** |
| **`E4-Selective`: OCR-Gated (Ours)** | 27.55 | 16.12 | 36.65 | 0.861 | 45.57 | 33.70 | 45.82 | 20.32% | 2.84 | 2.86 | 2.10 | **2.60** |

## 2. Paired Bootstrap Significance Tests (`B = 1,000`, `seed = 42`, Two-Sided p-value & 95% CI)

| Comparison | Δ ROUGE-L (95% CI, p) | Δ METEOR (95% CI, p) | Δ Entity F1 (95% CI, p) | Δ Gemini Judge (95% CI, p) |
| :--- | :---: | :---: | :---: | :---: |
| QLoRA Fine-Tuning (B0 -> B1) | +12.86 [+11.97, +13.79] (p=<0.001)** | +17.77 [+16.55, +19.03] (p=<0.001)** | +18.57 [+11.86, +25.54] (p=<0.001)** | +0.83 [+0.56, +1.11] (p=<0.001)** |
| Data Cleaning (B1 -> E1) | +1.06 [+0.39, +1.69] (p=0.004)** | +1.73 [+0.94, +2.54] (p=<0.001)** | +2.74 [-3.14, +8.70] (p=0.356) | +0.11 [-0.13, +0.34] (p=0.436) |
| Grounded QLoRA (B0 -> E2) | +12.88 [+11.96, +13.82] (p=<0.001)** | +19.57 [+18.25, +20.89] (p=<0.001)** | +15.87 [+8.45, +23.50] (p=<0.001)** | +0.95 [+0.76, +1.17] (p=<0.001)** |
| Selective Routing vs E2 (E2 -> E4-Sel) | +0.54 [+0.02, +1.00] (p=0.038)* | -0.35 [-0.95, +0.26] (p=0.258) | +2.04 [-2.84, +7.22] (p=0.422) | +0.03 [-0.09, +0.16] (p=0.606) |
| Selective Routing vs E1 (E1 -> E4-Sel) | -0.49 [-0.97, -0.03] (p=0.038)* | -0.28 [-0.94, +0.39] (p=0.416) | -3.41 [-6.76, -0.10] (p=0.040)* | +0.05 [-0.09, +0.20] (p=0.450) |
| Full Pipeline vs Zero-Shot (B0 -> E4-Sel) | +13.42 [+12.47, +14.39] (p=<0.001)** | +19.22 [+17.87, +20.66] (p=<0.001)** | +17.91 [+11.07, +25.28] (p=<0.001)** | +0.99 [+0.80, +1.19] (p=<0.001)** |
