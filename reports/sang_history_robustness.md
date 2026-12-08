# Sang (Track C) — Blind-Photography OCR Robustness Breakdown (Raw vs Fixed vs Adaptive)

Backend: `rapidocr_vietocr` | Device: `cuda` | Samples per condition: `55` Vietnamese images.

Compares **Raw OCR** (`none`) vs **Fixed Preprocessing** (`fixed`, unconditional CLAHE+Sharpen+Deskew) vs **Adaptive Preprocessing (Ours)** (`adaptive`, quality-gated).

| Condition | Raw CER ↓ | Fixed CER ↓ | Adaptive CER ↓ | Raw WAcc ↑ | Fixed WAcc ↑ (Δ) | Adaptive WAcc ↑ (Δ) | Adaptive Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean (Original) | 0.1445 | 0.1621 | **0.1493** | 79.29% | 77.09% (-2.20%) | **78.96% (-0.33%)** | 571.3 |
| Low-Light (Gamma 2.6) | 0.1602 | 0.1740 | **0.1598** | 78.64% | 76.17% (-2.47%) | **78.09% (-0.55%)** | 570.0 |
| Motion Blur (7px Hand-Shake) | 0.2192 | 0.2308 | **0.2263** | 64.97% | 64.33% (-0.64%) | **64.85% (-0.12%)** | 556.1 |
| Camera Tilt (+8°) | 0.3219 | 0.2004 | **0.1959** | 58.58% | 73.65% (+15.07%) | **74.34% (+15.76%)** | 592.7 |
| Hard Combined (Dark + Blur + -7° Tilt) | 0.3768 | 0.2482 | **0.2444** | 50.30% | 64.79% (+14.49%) | **66.22% (+15.91%)** | 565.4 |
