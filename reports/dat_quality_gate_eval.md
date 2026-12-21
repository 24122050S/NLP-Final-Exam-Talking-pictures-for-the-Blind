# Track A (Đạt) — `QualityGatePlugin` Quantitative Benchmark

> Đánh giá trên toàn bộ **1.629 ảnh thật** (`Dataset/`) và **800 mẫu suy biến có kiểm soát** (100 ảnh phân tầng `val/test` × 6 lỗi nặng + 2 mức nhẹ kích hoạt Adaptive Preprocessing). Chạy thuần CPU (`PIL + NumPy`, không cần OpenCV).

## 1. Tổng Kết Chỉ Số Chính

| Chỉ số | Kết quả | Mục tiêu |
| :--- | :---: | :---: |
| Clean False Reject Rate (`N=1.629`) | **0.0%** (0/1629) | < 1.0% |
| Hard-Degraded Precision (`N=600` lỗi vs `1.629` sạch) | **100.0%** | ≥ 95% |
| Hard-Degraded Recall (`6` nhóm lỗi nặng) | **100.0%** (600/600) | ≥ 95% |
| Hard-Degraded **F1 / Accuracy** | **100.0% / 100.0%** | ≥ 95% |
| Mild-Degraded Adaptive Trigger (`N=200`) | **16.5%** (usable 50.0%) | Cao |
| CPU Latency (`mean / p50 / p95 / max`) | **30.53 / 28.24 / 60.51 / 113.13 ms** | p50 < 30 ms |

## 2. Kết Quả Chi Tiết Theo Loại Ảnh & Điều Kiện Suy Biến

| Tập / Điều kiện | N | Rejected (%) | Usable Direct (%) | Usable + Adaptive (%) | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean — `Picture Book` | 1131 | 0.0% | 97.79% | 2.21% | — |
| Clean — `SGK` | 498 | 0.0% | 87.15% | 12.85% | — |
| `low_resolution` | 100 | **100.0%** | 0.0% | 0.0% | 0.74 |
| `too_dark` | 100 | **100.0%** | 0.0% | 0.0% | 24.32 |
| `overexposed` | 100 | **100.0%** | 0.0% | 0.0% | 20.8 |
| `too_blurry` | 100 | **100.0%** | 0.0% | 0.0% | 26.16 |
| `occluded_low_contrast` | 100 | **100.0%** | 0.0% | 0.0% | 22.12 |
| `corrupted_bytes` | 100 | **100.0%** | 0.0% | 0.0% | 0.09 |
| `mild_low_light` | 100 | **2.0%** | 67.0% | 31.0% | 21.71 |
| `mild_blur_contrast` | 100 | **98.0%** | 0.0% | 2.0% | 25.27 |

## 3. Biểu Đồ Đã Xuất

- `reports/charts/dat_quality_gate_benchmark.png`
