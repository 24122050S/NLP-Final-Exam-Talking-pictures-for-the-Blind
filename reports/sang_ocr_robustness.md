# Sang (Track C) — Blind-Photography OCR Robustness Breakdown

Backend: `rapidocr_vietocr` | Device: `cuda` | Samples per condition: `10` Vietnamese labels.

Compares **Raw OCR** (`enable_preprocess=False`) vs **Assistive Preprocessed OCR** (`Watermark suppression + Auto-Deskew + CLAHE + Sharpen`).

| Condition | Raw CER ↓ | Improved CER ↓ | Δ CER | Raw Word Acc ↑ | Improved Word Acc ↑ | Δ Word Acc | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean (Original) | 0.0055 | **0.0078** | +0.0023 | 97.66% | **96.75%** | -0.91% | 293.4 |
| Low-Light (Gamma 2.6) | 0.0081 | **0.0096** | +0.0015 | 96.75% | **95.98%** | -0.77% | 234.7 |
| Motion Blur (7px Hand-Shake) | 0.0187 | **0.0352** | +0.0165 | 93.51% | **87.50%** | -6.01% | 247.3 |
| Camera Tilt (+8°) | 0.0144 | **0.0165** | +0.0022 | 93.75% | **92.99%** | -0.76% | 301.4 |
| Hard Combined (Dark + Blur + -7° Tilt) | 0.0906 | **0.0199** | -0.0707 | 85.23% | **93.29%** | +8.05% | 238.1 |
