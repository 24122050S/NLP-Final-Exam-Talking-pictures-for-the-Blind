# ACL Short Paper Draft — Sang (Track C: Sec. 4 & Sec. 6)

> **Scope (per [TEAM_ROLES.md](../TEAM_ROLES.md#L167)):** Concise, publication-ready English text and LaTeX tables/figures for **Section 4 (OCR + Adaptive Preprocessing + Assistive TTS)** and **Section 6 (OCR/TTS Quantitative Results & Error Analysis)**, sized to fit within a **4-page ACL Short Paper** alongside Track A (Đạt), Track B (Bản), and Track D (Tài).

---

## Section 4 (Track C Portion): Document OCR, Adaptive Preprocessing, and Assistive Narration

### 4.2 Vietnamese Historical Document OCR with Adaptive Preprocessing and XY-Cut

A corpus-wide audit of all 1,629 extracted figures reveals that **31.7%** of all figures (516/1,629) and **52.2%** of textbook figures (260/498) contain embedded Vietnamese text such as historical years, dynasty names, chart quantities, and map legends. Without explicit OCR grounding, VLMs frequently hallucinate anachronistic entities (e.g., describing the cover of *Hai Bà Trưng* as the anti-French resistance).

To supply accurate, reading-order-preserving text (`ocr_text`) to our grounded VLM (`E2`), we design a three-stage OCR pipeline (`OCRSafetyPlugin`):

1. **Quality-Gated Adaptive Preprocessing:** Textbook figures frequently contain faint neutral-gray publisher watermarks (e.g., *"KẾT NỐI TRI THỨC VỚI CUỘC SỐNG"*) or bronze-drum background motifs, while real-world captures by blind users suffer from low light, camera tilt, and hand-shake motion blur. Applying fixed CLAHE, unsharp masking, and deskewing unconditionally degrades crisp clean figures and introduces ringing artifacts under directional motion blur. We therefore introduce a lightweight (< 5 ms) diagnostic gate that measures luminance (`mean`, `p95`), wide-percentile contrast span (`p99 - p01`, avoiding false triggers on sparse white-background charts), Laplacian sharpness, Sobel gradient anisotropy (`max(|Gx|/|Gy|, |Gy|/|Gx|)`) for directional motion blur, and horizontal-projection skew angle. Bright low-saturation watermarks (`luma >= 224`) are suppressed first; thereafter, CLAHE (with mild gamma lift when `mean < 85`) activates only on dark/low-contrast inputs, deskewing triggers only for substantial tilts (`>= 4.5°`, or `>= 3.0°` when co-occurring with darkness/blur), and gentle unsharp masking (`1.15/-0.15`) is disabled whenever directional motion blur (`anisotropy > 1.85`) is detected.
2. **Hybrid Detection and Diacritic Recognition:** We decouple text localization from Vietnamese diacritic recognition by running `RapidOCR (PP-OCRv6)` in detection-only mode, perspective-rectifying each 4-point polygon with height-proportional padding (preserving above/below tone marks), and batch-recognizing crops with `VietOCR (vgg_seq2seq)`.
3. **Recursive XY-Cut Reading Order:** Because naïve top-to-bottom row sorting interleaves text across multi-column diagrams and timeline cards, we apply recursive horizontal-then-vertical XY-Cut segmentation with numeric-column protection (preserving row-wise reading in charts/tables) followed by Vietnamese soft-wrap sentence merging.

### 4.3 Multi-Level Assistive Narration and Historical TTS

Raw VLM captions average ~342 words and frequently include Markdown formatting (`**`, bullets) and AI preambles (*"Dưới đây là..."*), causing cognitive overload when read aloud by screen readers. Our `TTSPlugin` enforces three assistive constraints: (i) regex-based stripping of Markdown syntax and leading/mid-paragraph AI preambles; (ii) domain normalization of Vietnamese historical notation (e.g., `TCN` -> *"trước Công nguyên"*, `TK XIX` -> *"thế kỉ 19"*, `thế kỉ XI-XIII` -> *"thế kỉ 11 đến 13"*, `7-1776` -> *"tháng 7 năm 1776"*); and (iii) user-selectable listening granularity across three strict word budgets — **concise** ($\le 38$ words), **medium** ($\le 90$ words), and **detailed** ($\le 220$ words) — synthesized via neural Vietnamese `Edge-TTS` (`vi-VN-HoaiMyNeural`) with an in-memory LRU cache (`1.39 ms` median / `1.52 ms` mean end-to-end cache-hit latency including narration formatting and normalization, `n=100`) and `gTTS` fallback.

---

## Section 6 (Track C Portion): OCR & TTS Quantitative Results and Error Analysis

### 6.X Vietnamese Historical OCR Ablation and Corpus Coverage

We evaluate our OCR pipeline on **55 manually verified real figures** spanning all **14 books** in `Dataset/` across six figure types: timelines (19), book covers (11), concept diagrams (8), charts (7), historical maps (7), and organization charts (3). We report order-sensitive Character Error Rate (**CER** $\downarrow$) and Word Accuracy (**WAcc** $\uparrow$), alongside order-invariant Vietnamese diacritic **Token F1** ($\uparrow$).

As shown in Table~\ref{tab:ocr-ablation}, decoupling detection and recognition via `RapidOCR + VietOCR` with XY-Cut and Adaptive Preprocessing (`Exp D`) yields substantial gains over all baselines on Tesla T4 GPU: Token F1 rises from **67.08%** (`EasyOCR` baseline) to **92.12%** (+25.04 pts), CER drops by **56.2%** relative (**0.3412 $\rightarrow$ 0.1493**), and order-sensitive Word Accuracy improves from **53.81%** to **78.96%** (+25.15 pts) at a median latency of **613.1 ms**. Notice that `RapidOCR PP-OCRv6` alone (`Exp C`) achieves low CER (0.2404) but poor diacritic Token F1 (49.23%), confirming that dedicated Vietnamese sequence recognition (`VietOCR`) is critical for accurate historical names and tone marks. Running `Exp D` across all **1,629 dataset figures** completed with **0 errors** in 9.42 minutes (mean **345.7 ms/fig**, median **274.0 ms/fig**), producing `ocr_cache_all.json` (`516/1,629` non-empty figures) for Track B's grounded VLM (`E2`).

```latex
\begin{table}[t]
\centering
\small
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccc}
\toprule
\textbf{OCR Configuration} & \textbf{Tok F1} $\uparrow$ & \textbf{CER} $\downarrow$ & \textbf{WAcc} $\uparrow$ & \textbf{p50 (ms)} \\
\midrule
Exp A: EasyOCR Baseline (raw) & 67.08 & 0.3412 & 53.81 & 279.7 \\
Exp B: EasyOCR Imp. (Adap.+tuned) & 73.86 & 0.2408 & 60.59 & 671.5 \\
Exp C: RapidOCR PP-OCRv6 (Adap.) & 49.23 & 0.2404 & 39.55 & 571.5 \\
\textbf{Exp D: Rapid+VietOCR (Ours)} & \textbf{92.12} & \textbf{0.1493} & \textbf{78.96} & \textbf{613.1} \\
\bottomrule
\end{tabular}
}
\caption{4-way OCR ablation on 55 manually verified Vietnamese history figures across all 14 books (Tesla T4 GPU).}
\label{tab:ocr-ablation}
\end{table}
```

### 6.Y Adaptive vs. Fixed Preprocessing Robustness

To evaluate blind-photography resilience, we benchmark `Exp D` across five capture conditions on the same 55 real historical figures (Table~\ref{tab:ocr-robustness}). Unconditional **Fixed** preprocessing harms Clean (-2.20 pts WAcc), Low-Light (-2.47 pts), and Motion Blur (-0.64 pts) inputs. In contrast, **Adaptive** preprocessing outperforms Fixed across **all 5/5 conditions**, reducing Clean and Motion-Blur degradation to near zero (-0.33 and -0.12 pts) while achieving stronger gains under severe **Camera Tilt (+8°)** (**+15.76 pts**, 58.58% $\rightarrow$ 74.34%) and **Hard Combined** degradation (**+15.91 pts**, 50.30% $\rightarrow$ 66.22%).

```latex
\begin{table}[t]
\centering
\small
\resizebox{\columnwidth}{!}{
\begin{tabular}{lccccc}
\toprule
\textbf{Condition (N=55)} & \textbf{Raw} & \textbf{Fixed} & \textbf{Adaptive} & \textbf{$\Delta_{\text{Adp}}$} & \textbf{CER$_{\text{Adp}}$} \\
\midrule
Clean (Original) & 79.29 & 77.09 & \textbf{78.96} & -0.33 & 0.1493 \\
Low-Light ($\gamma$=2.6) & 78.64 & 76.17 & \textbf{78.09} & -0.55 & 0.1598 \\
Motion Blur (7px) & 64.97 & 64.33 & \textbf{64.85} & -0.12 & 0.2263 \\
Camera Tilt (+8$^\circ$) & 58.58 & 73.65 & \textbf{74.34} & \textbf{+15.76} & 0.1959 \\
Hard Combined & 50.30 & 64.79 & \textbf{66.22} & \textbf{+15.91} & 0.2444 \\
\bottomrule
\end{tabular}
}
\caption{Word Accuracy (\%) and Adaptive CER across simulated blind-photography degradations on 55 historical figures (Tesla T4 GPU). Adaptive beats Fixed on 5/5 conditions.}
\label{tab:ocr-robustness}
\end{table}
```

### 6.Z Per-Category Error Analysis and Assistive TTS Evaluation

**Figure-Type Breakdown:** Figure~\ref{fig:ocr-category} (`reports/charts/history_ocr_by_category.png`) breaks down `Exp D` across figure categories: structured layouts achieve near-ceiling diacritic recall — **concept diagrams** (**98.57% F1**, 88.30% WAcc), **org charts** (**98.33% F1**, 91.70% WAcc), **timelines** (**96.22% F1**, 75.77% WAcc), and **book covers** (**91.98% F1**, **0.0226 CER**, successfully eliminating the *Hai Bà Trưng* cover hallucination). The primary error modes occur on **charts** (83.07% F1, where small axis ticks lose decimal commas) and **historical maps** (80.23% F1, 56.19% WAcc, 0.3404 CER), where curved river names, angled labels, and scattered map legends disrupt reading order and occasionally trigger repetition loops in greedy seq2seq decoding on low-contrast map crops. Incorporating beam/repetition guards and curved-text rectification remains promising future work.

**Assistive TTS Benchmark:** Evaluated across **70 real `figure_detail` captions** spanning all 14 books, `TTSPlugin` achieves **100.0% (70/70)** Markdown and AI-preamble stripping cleanliness and **100.0% (70/70)** word-budget compliance across all three tiers, averaging **20.4** words (*concise*), **55.6** words (*medium*), and **166.4** words (*detailed*), with **4/5** live Vietnamese MP3 streams verified (`reports/sang_history_eval.md`). When further evaluated directly on **all 236 real fine-tuned VLM `E2` test predictions** (`outputs/preds_e2_ban.json`, **94** enriched with OCR context from `ocr_cache_all.json`; `reports/sang_tts_e2_eval.md`), `TTSPlugin` maintains **100.0% (236/236)** clean narration and word-budget compliance (avg **24.1 / 61.9 / 174.6** words; max **38 / 90 / 220**), applies domain normalization on **6/236** outputs, prepends uncertainty safety hedges on **30/30 (100.0%)** flagged `is_uncertain=True` predictions, and achieves **1.385 ms median** (**1.524 ms mean**, `n=100`) verified in-memory LRU cache-hit latency. *(Note: in the archived T4 live TTS run, 1/5 uncached failed synthesis retried on the second call, inflating the naive 2nd-call average to 3,448.89 ms; `eval_history_dataset.py` now gates hit timing on `cache_stats["hits"]`.)*

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{charts/history_ocr_by_category.png}
  \caption{Exp D (RapidOCR + VietOCR + XY-Cut + Adaptive) Token F1 and Word Accuracy across six historical figure categories ($N=55$).}
  \label{fig:ocr-category}
\end{figure}
```
