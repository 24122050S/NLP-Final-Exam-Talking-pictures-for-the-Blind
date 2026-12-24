# ACL Short Paper Draft — Đạt (Track A: Sec. 4.0, Sec. 5 & Sec. 6 `B1`/`E1`)

> **Scope (per [TEAM_ROLES.md](../TEAM_ROLES.md)):** Publication-ready English draft with **100% verified local CPU audit/benchmark & Colab GPU numbers** (`N=1,629` real figures, `0` book leakage, `QualityGatePlugin` stress test, `N=236` Test split + `N=60` Gold Test subset, GPU `xlm-roberta-base` BERTScore) for **Section 4.0 (Input Quality Gate)**, **Section 5 (Dataset Audit, Book-Level Split & Experimental Setup)**, and **Section 6 (`B0 -> B1 -> E1 -> E2 -> E3`)**.

---

## Section 4 (Track A Portion)

### 4.0 Calibrated Input Quality Gate (`QualityGatePlugin`)

Mobile captures taken by blind and low-vision (BLV) users frequently suffer from extreme darkness, glare, defocus blur, lens occlusion, or tiny/corrupted payloads. Because feeding unusable images into a Vision-Language Model (VLM) wastes latency and invites confident hallucinations, we place a lightweight, pure-CPU quality gate (`PIL + NumPy`, no OpenCV dependency) ahead of OCR and captioning.

Thresholds are calibrated directly on the empirical distribution of all **1,629** real historical figures (`max_side <= 512` grayscale analysis; median `867 x 755 px`, `min_side` min `91 px`, Laplacian variance min `41.9` / median `1,691.8`, brightness range `41.4–247.3`, `p99 - p01` contrast span min `97.0`):

- **Hard Rejection (`is_usable = False` -> spoken Vietnamese retaking guidance):** `corrupted_image` (unreadable/empty bytes), `low_resolution` (`min(w, h) < 80 px`, preserving valid 91 px textbook icons), `too_dark` (`brightness < 35.0`), `overexposed` (`brightness > 248.0` **and** low contrast `std < 20.0` or `span < 60.0` to avoid rejecting crisp white-background line art), `low_contrast` / occluded (`std < 12.0` or `span < 35.0`), and `too_blurry` (`lap_var < 32.0`).
- **Soft Adaptive Advisory (`is_usable = True`, `needs_adaptive_preprocess = True`):** Flags mildly degraded images (`35 <= brightness < 90`, `std < 26` or `span < 110`, `32 <= lap_var < 120`, or optional skew `>= 4.5°`) so downstream OCR can trigger CLAHE/sharpening/deskew selectively without harming clean scans.

Across **1,629 clean figures** and **600 controlled hard-degraded variants** (100 stratified `val/test` figures x 6 severe conditions: 48 px resize, `x0.12` darkness, white glare, `GaussianBlur(r=6.0)`, simulated lens occlusion, and truncated PNG bytes), `QualityGatePlugin` achieves **0.0% clean False Reject Rate (0/1,629)**, **100.0% Precision / Recall / F1** on hard defects, and **28.24 ms median CPU latency** (`mean = 30.53 ms`, `p95 = 60.51 ms`).

```latex
\begin{table}[t]
\centering
\small
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccc}
\toprule
\textbf{Evaluation Suite} & \textbf{N} & \textbf{Reject (\%)} & \textbf{Adaptive (\%)} & \textbf{p50 (ms)} \\
\midrule
Clean Real Figures (PB + SGK) & 1,629 & \textbf{0.00} & 5.46 & \textbf{28.24} \\
6 Hard-Defect Suites (combined) & 600 & \textbf{100.00} & 0.00 & 0.1–26.2 \\
Mild Low-Light ($\gamma=2.6$) & 100 & 2.00 & 31.00 & 21.71 \\
Mild Blur + Low Contrast ($r=2.2, \times 0.28$) & 100 & 98.00 & 2.00 & 25.27 \\
\bottomrule
\end{tabular}
}
\caption{Quantitative benchmark of `QualityGatePlugin` on pure CPU. On combined Clean vs. Hard-Defect binary gating, Precision = Recall = F1 = Accuracy = 100.0\%.}
\label{tab:quality-gate}
\end{table}
```

**Calibration Note:** While mild low-light darkening (`gamma=2.6`) passes 98% of white-paper figures (routing 31% to adaptive enhancement), simultaneously blurring (`r=2.2`) and scaling contrast by `0.28` depresses unnormalized Laplacian variance quadratically (`0.28^2 ≈ 12.8x`), rejecting 98% safely. Contrast-normalized sharpness estimation is noted as future refinement.

---

## 5. Dataset Audit, Book-Level Split, and Experimental Setup

### 5.1 Corpus Composition & Leak-Free Book-Level Split

We construct a frozen, auditable benchmark (`data/manifest.jsonl`) from **14 Vietnamese historical books** (**1,417 JSONL pages** with `caption_short`, `caption_detail`, and `1,339` `text_in_image` page-context records), yielding **1,629 cropped figure PNGs** aligned 1-to-1 with Track C's `outputs/ocr_cache_all.json`. Unlike short natural-scene captioning benchmarks (~10–15 words), raw `figure_detail` captions average **341.9 words** (median **344**, min **55**, max **6,416**), framing the task as **Vietnamese Dense Historical Figure Captioning**.

To prevent cross-page memorization within the same volume, we enforce a strict **stratified Book-Level Split** with **zero book overlap** (Table~\ref{tab:dataset-split}), pairing *Picture Books* (*Lịch sử Việt Nam bằng tranh*, 10 volumes, `1,131` figures, `22.6%` OCR-bearing) and *SGK* textbooks (*Lịch sử và Địa lí 6–9*, 4 volumes, `498` figures, `52.2%` OCR-bearing).

```latex
\begin{table}[t]
\centering
\small
\resizebox{\columnwidth}{!}{
\begin{tabular}{lccccc}
\toprule
\textbf{Split} & \textbf{Books} & \textbf{PB / SGK} & \textbf{Total (\%)} & \textbf{Has OCR} & \textbf{Degen.} \\
\midrule
Train & 10 & 920 / 263 & 1,183 (72.6\%) & 349 & 1 \\
Val   & 2  & 115 / 95  & 210 (12.9\%)   & 73  & 3 \\
Test  & 2  & 96 / 140  & 236 (14.5\%)   & 94  & 0 \\
\midrule
\textbf{Total} & \textbf{14} & \textbf{1,131 / 498} & \textbf{1,629 (100\%)} & \textbf{516 (31.7\%)} & \textbf{4} \\
\bottomrule
\end{tabular}
}
\caption{Stratified Book-Level Split with zero book leakage (Val: *Lý Thường Kiệt*, *SGK 7*; Test: *Hai Bà Trưng*, *SGK 9*).}
\label{tab:dataset-split}
\end{table}
```

### 5.2 Synthetic Label Quality Audit & Gold Test Subset

Our automated audit of all 1,629 raw `figure_detail` captions uncovers four systematic quality defects inherent to synthetically generated textbook datasets:

1. **Degenerate Repetition Loops:** **4** `figure_detail` entries exceed 850 words (**3,304 to 6,416 words**; peak 4-gram repetition ratio `0.98`, plus `1` `caption_short` and `3` `caption_detail` page records). Removing loops during `E1` training and truncating runaway tails lowers max 4-gram repetition from **`0.98` to `0.38`** (clean median **`326` words**, mean **`311.6` words**, max **`450` words**).
2. **Markdown Artifacts:** **1,507 / 1,629 (92.51%)** captions (`96.0%` PB, `84.5%` SGK) contain `**`, `*`, `#`, or bullet syntax that disrupts TTS prosody.
3. **AI Preambles:** **1,086 / 1,629 (66.67%)** captions (`78.2%` PB, `40.6%` SGK) begin with extraneous boilerplate phrases (e.g., *"Dưới đây là mô tả..."*).
4. **Historical Anachronism Signals:** Rule-based auditing flags **22** pre-colonial Picture Book entries (`1.9%` of PB), exemplified by the *Hai Bà Trưng* cover (`Hai_Ba_Trung__figure_page2_0`), where OCR cleanly reads *"TẬP 6: HAI BÀ TRƯNG"* while the raw caption introduces anachronistic modern-war references (*"kháng chiến chống Pháp"*).

To ensure reliable evaluation alongside full-test metrics, we construct a **60-sample stratified Gold Test Subset** (`data/gold_test_subset.jsonl`: 30 *Hai Bà Trưng* + 30 *SGK 9*, prioritizing flagged anachronisms and balancing OCR-bearing vs. visual-only figures), assigned evenly across 4 human reviewers (15 samples each) for manual factual verification.

### 5.3 Controlled Ablation Setup (`B1` vs. `E1`)

To isolate the exact contribution of data cleaning from visual fine-tuning (`B1`) and OCR/page-context grounding (`E2`), both `B1` and `E1` train the identical `Qwen/Qwen2.5-VL-3B-Instruct` backbone with identical 4-bit NF4 QLoRA settings (`r=16, \alpha=32, lr=2\times10^{-4}, epochs=2, grad\_accum=8, max\_target\_tokens=420, max\_image\_side=768, seed=42`), `image_only` prompts, and `balanced` decoding (`repetition_penalty=1.15, no_repeat_ngram_size=4`). The **sole controlled variable** is target cleanliness:
- **`B1` (Raw QLoRA):** Uncleaned `caption_raw` keeping all degenerate loops (`train=1,183`, `val=210`).
- **`E1` (Cleaned QLoRA):** NFC-normalized, Markdown/preamble-stripped `caption_clean` dropping the 4 degenerate samples (`train=1,182`, `val=207`).

---

## Section 6 (Track A Portion): Effect of Fine-Tuning (`B1`) & Data Cleaning (`E1`)

All five experiments (`B0 -> B1 -> E1 -> E2 -> E3`) are evaluated simultaneously on the identical leak-free **Book-Level Test Split (`N=236`)** and **60-sample Gold Test Subset** using the shared `modules/ban/evaluator.py` with GPU multilingual `BERTScore` (`xlm-roberta-base`). Both `B1` and `E1` trained to completion on Google Colab GPU in ~91 minutes each (296 optimizer steps, 2 epochs).

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular}{lccccccccc}
\toprule
\textbf{Experiment} & \textbf{N} & \textbf{ROUGE-L} $\uparrow$ & \textbf{BLEU-4} $\uparrow$ & \textbf{METEOR} $\uparrow$ & \textbf{CIDEr-D} $\uparrow$ & \textbf{BERTScore} $\uparrow$ & \textbf{Ent. F1} $\uparrow$ & \textbf{OCR Rec} $\uparrow$ & \textbf{Rep-4g} $\downarrow$ \\
\midrule
B0: Zero-Shot Qwen2.5-VL-3B & 236 & 14.12 & 4.11 & 17.43 & 0.256 & 84.02 & 27.66 & 47.90 & 0.47\% \\
B1: Raw QLoRA (`image_only`) & 236 & 26.98 & 14.99 & 35.20 & 0.823 & 88.07 & 46.24 & 61.76 & 0.57\% \\
\textbf{E1: Cleaned QLoRA (`image_only`)} & 236 & \textbf{28.04} & \textbf{16.79} & 36.93 & \textbf{0.943} & \textbf{88.30} & \textbf{48.98} & \textbf{63.13} & 0.50\% \\
E2: Grounded QLoRA (`full_grounded`) & 236 & 27.00 & 16.57 & \textbf{37.00} & 0.895 & 88.14 & 43.53 & 55.15 & 0.41\% \\
E3: Qwen2-VL-2B Grounded & 236 & 23.23 & 9.36 & 27.74 & 0.384 & 87.50 & 47.63 & 42.51 & \textbf{0.35\%} \\
\bottomrule
\end{tabular}
\caption{Unified 5-way ablation isolating visual QLoRA fine-tuning (`B0->B1`), data cleaning (`B1->E1`), OCR+context grounding (`E1->E2`), and backbone scale (`E2->E3`) on the book-level Test split ($N=236$, GPU `xlm-roberta-base` BERTScore).}
\label{tab:dat-b1-e1}
\end{table*}
```

1. **Visual QLoRA Fine-Tuning (`B0` $\rightarrow$ `B1`):** Fine-tuning `Qwen2.5-VL-3B-Instruct` on raw `figure_detail` captions nearly doubles **ROUGE-L** (`14.12 -> 26.98`, **+12.86**), more than triples **BLEU-4** (`4.11 -> 14.99`, **+10.88**) and **CIDEr-D** (`0.256 -> 0.823`, **3.2$\times$**), lifts **BERTScore** by **+4.05** (`84.02 -> 88.07`), boosts **Entity F1** by **+18.58** (`27.66 -> 46.24`), and raises **OCR Recall** by **+13.86** (`47.90 -> 61.76`).
2. **Data Cleaning & Format Normalization (`B1` $\rightarrow$ `E1`):** Under identical architecture and hyperparameters, removing the 4 degenerate loops and stripping Markdown/AI preambles improves **every single automatic metric**: **+1.06 ROUGE-L** (`26.98 -> 28.04`), **+1.80 BLEU-4** (`14.99 -> 16.79`), **+1.73 METEOR** (`35.20 -> 36.93`), **+0.120 CIDEr-D** (`0.823 -> 0.943`), **+0.23 BERTScore** (`88.07 -> 88.30`), **+2.74 Entity F1** (`46.24 -> 48.98`), and **+1.37 OCR Recall** (`61.76 -> 63.13`), while cutting 4-gram repetition by **12.3% relative** (`0.57% -> 0.50%`) and median latency by **7.6%** (`50.96s -> 47.06s`). Gains are strongest on **Picture Books** (`Entity F1: 47.20 -> 58.10`, **+10.90 pts**) and on the **60-sample Gold Test subset** (`ROUGE-L: 25.80 -> 27.38`, `CIDEr-D: 0.813 -> 0.962`, `Entity F1: 51.50 -> 54.17`).
3. **Training Dynamics & Loss-Metric Divergence (`reports/charts/dat_b1_e1_loss.png`):** Both `B1` (`91.41` min) and `E1` (`91.14` min) converge smoothly over 296 steps. Notably, `B1`'s raw validation loss (`0.8132` @ step 280) appears numerically lower than `E1`'s (`0.8742` @ step 296) because the raw validation split contains **3 degenerate repetition loops** plus formulaic Markdown/AI-preamble tokens with artificially low entropy — demonstrating that raw cross-entropy validation loss underestimates the true test-time benefit of data cleaning.
4. **Complementary Trade-off (`E1` vs. `E2`):** `E1` (`image_only`, cleaned) achieves the highest overall surface and entity scores by avoiding distraction from unrelated surrounding page prose, whereas `E2` (`full_grounded`) further reduces repetition (`0.41%` vs. `0.50%`), edges **METEOR** (`37.00`), and enables explicit OCR-coverage uncertainty flagging in `HistoricalFactualityVerifier`. Note that balanced anti-hallucination prompting yields `0.0%` raw Markdown/preamble leakage across all fine-tuned outputs (`B1`, `E1`, `E2`), while `E1` keeps outputs slightly richer (`270.7` vs. `253.3` avg. words).
