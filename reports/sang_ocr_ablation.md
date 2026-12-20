# Sang (Track C) — OCR Ablation Study Results

Measured on Google Colab (`Tesla T4`, `PyTorch 2.14.1+cu130`, `RapidOCR PP-OCRv6 + VietOCR`, 30-image mixed benchmark: 10 Vietnamese TrueType labels + 10 TextVQA real scene images + 10 CORD real receipts).

## 1. 4-Way OCR Ablation (Default `vgg_seq2seq`, `det-only + predict_batch`)

| Experiment | CER (All) ↓ | Word Acc (All) ↑ | CER (VI) ↓ | Word Acc (VI) ↑ | CER (EN) ↓ | Word Acc (EN) ↑ | Mean Latency (ms) | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (`conf=0.60`, raw) | 0.4824 | 46.26% | 0.0968 | 86.27% | 0.6753 | 26.25% | 254.93 | 193.67 |
| Exp B: EasyOCR Improved (`conf=0.30`, CLAHE+tuned) | 0.3346 | 57.23% | 0.0170 | 94.36% | 0.4934 | 38.66% | 518.87 | 437.44 |
| Exp C: RapidOCR PP-OCRv6 (`conf=0.30`, CLAHE) | 0.2705 | 53.48% | 0.1104 | 53.88% | 0.3505 | 53.28% | 361.67 | 305.88 |
| **Exp D: RapidOCR + VietOCR Hybrid (`vgg_seq2seq`, det-only + batch)** | **0.2351** | **68.25%** | **0.0041** | **98.18%** | **0.3505** | **53.28%** | **374.46** | **295.33** |

## 2. VietOCR Recognizer Variant Comparison (Accuracy vs Latency Trade-off)

| VietOCR Variant (Hybrid Exp D) | CER (All) ↓ | Word Acc (All) ↑ | CER (VI) ↓ | Word Acc (VI) ↑ | Mean Latency (ms) | p50 Latency (ms) | `self_test.py` GPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vgg_seq2seq` (Default — Production)** | 0.2351 | 68.25% | 0.0041 | 98.18% | **374.46** | **295.33** | **247.0 ms (`PASS < 500 ms`)** |
| `vgg_transformer` (High-Accuracy Option) | **0.2342** | **68.61%** | **0.0017** | **99.29%** | 435.10 | 393.34 | 500.3 ms |

## 3. Key Takeaways
- **Vietnamese Diacritics Breakthrough:** Adding VietOCR (`vgg_seq2seq`) on RapidOCR detection polygons reduces Vietnamese CER from `0.1104` (RapidOCR alone) and `0.0968` (EasyOCR Baseline) down to **`0.0041`** (**98.18% Word Accuracy**), and `0.0017` (**99.29% Word Accuracy**, 9/10 labels at `CER=0.0`) with `vgg_transformer`.
- **Real-Time Speed (`< 500 ms`):** Skipping RapidOCR's redundant recognition pass (`use_rec=False`) when VietOCR is active + batched GPU inference (`predict_batch`) keeps default hybrid latency at **`247.0 ms`** on `self_test.py` and **`374.46 ms`** mean (`295.33 ms` median) across the 30-image benchmark.
