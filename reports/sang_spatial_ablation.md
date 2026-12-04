# Sang (Track C) — Spatial Safety (`YOLOv8n`) Quantitative Benchmark

Evaluated on official **COCO128** ground-truth bounding boxes (`N = 126` labeled real images, device: `cuda` — Google Colab Tesla T4).

## 1. Threshold Ablation (`conf = 0.25 / 0.40 / 0.55`)

| Configuration | Region Acc (All) ↑ | Left ↑ | Center ↑ | Right ↑ | Object Match ↑ | Hazard Prec ↑ | Hazard Rec ↑ | Hazard F1 ↑ | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n Spatial (conf=0.25) | 80.95% | 70.59% | 84.95% | 68.75% | 71.43% | 84.62% | 62.86% | 72.13% | 10.70 |
| YOLOv8n Spatial (conf=0.40) | 76.19% | 70.59% | 78.49% | 68.75% | 66.67% | 100.00% | 57.14% | 72.73% | 8.83 |
| YOLOv8n Spatial (conf=0.55) | 69.84% | 64.71% | 72.04% | 62.50% | 57.94% | 95.00% | 54.29% | 69.09% | 9.10 |

## 2. Spatial Region Confusion Matrix (`YOLOv8n Spatial (conf=0.40)`)

| Ground Truth \ Predicted | Left (`bên trái`) | Center (`ở giữa`) | Right (`bên phải`) | None |
| :--- | :---: | :---: | :---: | :---: |
| **Left** | 12 | 3 | 1 | 1 |
| **Center** | 5 | 73 | 8 | 7 |
| **Right** | 2 | 1 | 11 | 2 |
