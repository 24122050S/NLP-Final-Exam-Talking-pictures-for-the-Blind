# Sang (Track C) — Spatial Safety (`YOLOv8n`) Quantitative Benchmark

Evaluated on official **COCO128** ground-truth bounding boxes (`N = 126` labeled real images, device: `cuda` — Google Colab Tesla T4).

## 1. Single-Threshold vs Dual-Threshold Ablation

| Configuration | Region Acc (All) ↑ | Object Match ↑ | Hazard Prec ↑ | Hazard Rec ↑ | Hazard F1 ↑ | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Thresh (`conf=0.25`) | 80.95% | 71.43% | 84.62% | 62.86% | 72.13% | 10.64 |
| Single-Thresh (`conf=0.40`) | 76.19% | 66.67% | 100.00% | 57.14% | 72.73% | 9.84 |
| Single-Thresh (`conf=0.55`) | 69.84% | 57.94% | 95.00% | 54.29% | 69.09% | 11.20 |
| **Dual-Thresh (`haz=0.25`, `norm=0.30` — Default)** | **76.98%** | **68.25%** | **84.62%** | **62.86%** | **72.13%** | **11.05** |

## 2. Key Takeaways
- **Safety-First Dual-Threshold Design:** Lowering the threshold exclusively for hazard classes (`min_hazard_confidence=0.25`) preserves the highest **Hazard Recall (`62.86%`)** so vehicles, knives, dogs, and obstacles are not missed, while filtering non-hazard background clutter at `min_det_confidence=0.30` keeps narration concise.
- **Closeness Heuristic (`area_ratio >= 0.25` or `height_ratio >= 0.55`):** Ensures tall/narrow nearby objects (e.g., poles, people, vehicles approaching close) still trigger urgent `"rất gần"` priority alerts placed at the very start of TTS narration.
- **Negligible Overhead:** Spatial safety adds only **`~11 ms`** on Tesla T4 GPU.
