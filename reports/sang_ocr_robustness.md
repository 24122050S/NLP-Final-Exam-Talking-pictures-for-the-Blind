# Sang (Track C) — Blind-Photography OCR Robustness Breakdown (Raw vs Fixed vs Adaptive)

Backend: `rapidocr_vietocr` | Device: `cuda` | Samples per condition: `10` Vietnamese images.

Compares **Raw OCR** (`none`) vs **Fixed Preprocessing** (`fixed`, unconditional CLAHE+Sharpen+Deskew) vs **Adaptive Preprocessing (Ours)** (`adaptive`, quality-gated).

| Condition | Raw CER ↓ | Fixed CER ↓ | Adaptive CER ↓ | Raw WAcc ↑ | Fixed WAcc ↑ (Δ) | Adaptive WAcc ↑ (Δ) | Adaptive Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean (Original) | 0.0055 | 0.0078 | **0.0113** | 97.66% | 96.75% (-0.91%) | **95.32% (-2.34%)** | 219.1 |
| Low-Light (Gamma 2.6) | 0.0081 | 0.0096 | **0.0034** | 96.75% | 95.98% (-0.77%) | **98.57% (+1.82%)** | 244.0 |
| Motion Blur (7px Hand-Shake) | 0.0206 | 0.0362 | **0.0295** | 91.69% | 87.33% (-4.36%) | **88.58% (-3.11%)** | 253.8 |
| Camera Tilt (+8°) | 0.0167 | 0.0131 | **0.0131** | 92.84% | 94.42% (+1.57%) | **94.42% (+1.57%)** | 261.3 |
| Hard Combined (Dark + Blur + -7° Tilt) | 0.0846 | 0.0196 | **0.0138** | 86.14% | 92.47% (+6.32%) | **94.29% (+8.14%)** | 237.6 |
