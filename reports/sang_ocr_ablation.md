# Sang (Track C) — OCR Ablation Study Results

Measured on Google Colab (`Tesla T4`, `PyTorch 2.14.1+cu130`, `onnxruntime-gpu`, 30-image mixed benchmark: 10 Vietnamese labels + 10 TextVQA scene images + 10 CORD receipts).

| Experiment | CER (All) ↓ | Word Acc (All) ↑ | CER (VI) ↓ | Word Acc (VI) ↑ | CER (EN) ↓ | Word Acc (EN) ↑ | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (conf=0.60, raw) | 0.7464 | 20.97% | 0.8886 | 10.41% | 0.6753 | 26.25% | 243.82 |
| Exp B: EasyOCR Improved (conf=0.30, CLAHE+tuned) | 0.5918 | 31.20% | 0.7884 | 16.27% | 0.4934 | 38.66% | 446.77 |
| Exp C: RapidOCR PP-OCR (conf=0.30, CLAHE) | **0.3117** | **45.31%** | **0.2342** | **29.38%** | **0.3505** | **53.28%** | **336.58** |
