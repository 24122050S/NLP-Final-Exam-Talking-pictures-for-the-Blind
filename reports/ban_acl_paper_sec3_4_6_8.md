# ACL Short Paper Draft — Bản (Track B: Sec. 3, Sec. 4.1, Sec. 6 & Sec. 8)

> **Scope (per [TEAM_ROLES.md](../TEAM_ROLES.md)):** Publication-ready English draft with **100% verified Kaggle Tesla T4 GPU numbers** (`N=236` leak-free book-level Test split, GPU `xlm-roberta-base` BERTScore, fair 60-sample decoding ablation, and real qualitative Error Analysis) for **Section 3**, **Section 4.1 & 4.4**, **Section 6**, and **Section 8** of the 4-page ACL Short Paper.

---

## 3. Related Work

**Image Captioning for Blind and Low-Vision (BLV) Users.** Early assistive captioning benchmarks such as VizWiz-Captions (Gurari et al., 2020) highlighted the gap between clean web datasets and real-world BLV accessibility needs. Subsequent work incorporated Optical Character Recognition (OCR) tokens into pointer-generator captioning networks to verbalize embedded scene text (e.g., product labels and signs), and introduced quality-aware architectures to prevent unsafe hallucinations on degraded inputs. More recently, educational accessibility research has explored LLM/VLM-generated descriptions of lecture slides and diagrams for BLV students alongside VLM-as-a-Judge evaluation protocols.

**Positioning Our Work.** Unlike short-caption English natural-scene benchmarks (~10–15 words), Vietnamese illustrated history books and national textbooks contain dense visual structures (timelines, multi-column diagrams, maps, charts) requiring **long-form Vietnamese descriptions (~342 words median)** and strict historical fidelity. While modern multilingual VLMs (`Qwen2.5-VL`, `Qwen2-VL`) can generate fluent Vietnamese prose, our zero-shot experiments show that ungrounded models suffer from severe visual hallucinations (flagging 84.3% outputs as uncertain and fabricating maps from agricultural photographs) as well as runaway repetition under greedy decoding. Our system bridges this gap by coupling reading-order-preserving Vietnamese document OCR (`RapidOCR + VietOCR + XY-Cut`) directly with QLoRA-tuned grounded VLMs and a post-hoc historical factuality verifier.

---

## 4. Method (Track B Portion)

### 4.1 OCR-Aware and Page-Context Grounded Vietnamese VLM (`E2` & `E3`)

Given a cropped historical figure image $I$, extracted reading-order OCR text $T_{\text{ocr}}$ from Track C (`OCRSafetyPlugin`), book metadata $M$ (book title and document category: *Picture Book* vs. *SGK*), and a condensed surrounding page excerpt $T_{\text{page}}$ ($\le 320$ chars), we formulate grounded dense captioning as conditional generation $P_\theta(Y \mid I, P(T_{\text{ocr}}, M, T_{\text{page}}))$.

- **Structured Anti-Hallucination Prompting:** The Vietnamese prompt explicitly anchors named entities, dates, and chart numbers to $T_{\text{ocr}}$ and $T_{\text{page}}$, forbids Markdown syntax and AI preambles, and instructs the model never to extrapolate unsupported historical eras or figures.
- **Resource-Efficient QLoRA Fine-Tuning (`E2`):** We fine-tune `Qwen2.5-VL-3B-Instruct` using 4-bit NF4 QLoRA ($r=16, \alpha=32$, dropout $0.05$) on all linear attention and MLP projections with cosine learning-rate warmup (6%), gradient checkpointing, and capped dynamic resolution (`max_pixels` $= 512 \times 28^2$) to fit within a single 16GB T4 GPU. Crucially, cross-entropy loss is computed **exclusively on assistant target tokens** (prompt tokens masked with `-100`), selecting the best validation checkpoint evaluated periodically during training.
- **Backbone Comparison & Decoding Controls (`E3`):** We compare `Qwen2.5-VL-3B-Instruct` (`E2`) against the more compact `Qwen2-VL-2B-Instruct` (`E3`, 4-bit QLoRA, native `transformers` without brittle `trust_remote_code` dependencies, ~72 MB adapter) under identical book-level splits and grounding prompts to quantify the accuracy--latency trade-off across model scales and generations. To suppress degenerate repetition loops in dense >300-word generation, we ablate greedy decoding against balanced decoding (`repetition_penalty=1.15`, `no_repeat_ngram_size=4`).

### 4.4 Hallucination-Aware Confidence and Historical Consistency Filter

For BLV learners, confidently speaking a fabricated historical fact is worse than expressing uncertainty. We design `HistoricalFactualityVerifier` to compute a calibrated reliability score $c \in [0, 1]$ and uncertainty flag `is_uncertain` combining four signals:
1. **Token Confidence ($c_{\text{tok}}$):** Mean generated sequence log-probability $\exp(\frac{1}{|Y|}\sum_t \log P_\theta(y_t \mid y_{<t}))$.
2. **Degeneration Guard:** Penalizes captions with 4-gram repetition ratio $> 0.30$ or runaway length $> 600$ words.
3. **OCR Entity Coverage ($c_{\text{ocr}}$) & Year Consistency ($c_{\text{yr}}$):** Verifies that salient content tokens from $T_{\text{ocr}}$ appear in $Y$ and flags 4-digit years absent from both $T_{\text{ocr}}$ and $T_{\text{page}}$.
4. **Anachronism & Script Checks:** Flags severe era contradictions (e.g., citing modern anti-French/US wars on pre-colonial feudal books such as *Hai Bà Trưng*, or misidentifying Latin-script Quốc ngữ book titles as Hán script).

Whenever `is_uncertain=True` ($c < \tau$, calibrated via `calibrate_threshold_on_val`), `TTSPlugin` prepends an explicit Vietnamese caution hedge.

---

## 6. Results and Analysis (Track B Portion)

### 6.1 Unified Ablation Study (`B0` → `E2` & `E3`)

All models are evaluated on the exact same leak-free **Book-Level Test Split** (`N=236` figures from *Hai Bà Trưng* [96 Picture Book] and *SGK Lịch sử & Địa lí 9* [140 SGK], `94` figures with OCR text, zero book overlap with Train [1,183] or Val [210]) using our shared `evaluator.py` with GPU multilingual `BERTScore` (`xlm-roberta-base`).

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular}{lcccccccccc}
\toprule
\textbf{Experiment} & \textbf{N} & \textbf{ROUGE-L} $\uparrow$ & \textbf{BLEU-4} $\uparrow$ & \textbf{METEOR} $\uparrow$ & \textbf{CIDEr-D} $\uparrow$ & \textbf{BERTScore} $\uparrow$ & \textbf{Ent. F1} $\uparrow$ & \textbf{OCR Rec} $\uparrow$ & \textbf{Rep-4g} $\downarrow$ & \textbf{p50 (s)} \\
\midrule
B0: Zero-Shot Qwen2.5-VL-3B & 236 & 14.12 & 4.11 & 17.43 & 0.256 & 84.02 & 27.66 & 47.90 & 0.47\% & \textbf{22.4} \\
\textbf{E2: Qwen2.5-VL-3B Grounded} & 236 & \textbf{27.00} & \textbf{16.57} & \textbf{37.00} & \textbf{0.895} & \textbf{88.14} & 43.53 & \textbf{55.15} & 0.41\% & 57.4 \\
E3: Qwen2-VL-2B Grounded & 236 & 23.23 & 9.36 & 27.74 & 0.384 & 87.50 & \textbf{47.63} & 42.51 & \textbf{0.35\%} & 28.0 \\
\bottomrule
\end{tabular}
\caption{Main quantitative results on the book-level held-out Test split ($N=236$, Tesla T4 GPU).}
\label{tab:main-ablation}
\end{table*}
```

- **Substantial Gains from Grounded QLoRA (`B0` → `E2`):** Grounded QLoRA fine-tuning nearly doubles **ROUGE-L** (**14.12 $\rightarrow$ 27.00**, +12.88 pts), quadruples **BLEU-4** (**4.11 $\rightarrow$ 16.57**, $\times 4.03$), triples **CIDEr-D** (**0.256 $\rightarrow$ 0.895**, $\times 3.50$), raises **BERTScore** by **+4.12 pts** (**84.02 $\rightarrow$ 88.14**), and boosts **Entity F1** by **+15.87 pts** (**27.66 $\rightarrow$ 43.53**). On text-heavy **SGK** figures (`N=140`), **OCR Recall** improves by **+11.52 pts** (**46.33 $\rightarrow$ 57.85**), while uncertainty alerts drop 6.6$\times$ (**84.3% $\rightarrow$ 12.7%**, mean confidence **0.553 $\rightarrow$ 0.686**).
- **Backbone Accuracy--Latency Trade-off (`E2` vs. `E3`):** `E3` (`Qwen2-VL-2B`, validation loss converging monotonically from `1.2238` to `1.0520` over 296 steps; Figure `reports/charts/ban_training_loss.png`) runs **2.05$\times$ faster** than `E2` (**28.0 s** vs. **57.4 s** p50 latency) with the lowest repetition (**0.35%**) and strong Picture-Book Entity F1 (**62.08%** vs. **50.77%**), whereas the larger `Qwen2.5-VL-3B` (`E2`) clearly dominates dense linguistic quality (**+3.77** ROUGE-L, **+7.21** BLEU-4, **+0.511** CIDEr-D, **+12.64** OCR Recall).

### 6.2 Controlled Decoding Ablation (Matched $N=60$ Subset)

To isolate decoding effects fairly on the exact same 60 *Hai Bà Trưng* figures (Table~\ref{tab:decoding-ablation}), we compare unpenalized **Greedy** decoding against **Balanced** decoding (`repetition_penalty=1.15`, `no_repeat_ngram_size=4`).

```latex
\begin{table}[t]
\centering
\small
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccccc}
\toprule
\textbf{E2 Decoding ($N=60$)} & \textbf{ROUGE-L} & \textbf{BLEU-4} & \textbf{Ent. F1} & \textbf{OCR Rec} & \textbf{Rep-4g} $\downarrow$ & \textbf{p50 (s)} \\
\midrule
Greedy (no penalty) & \textbf{32.07} & \textbf{23.04} & \textbf{66.68} & \textbf{70.89} & 14.19\% & 68.0 \\
Balanced (pen=1.15, ng=4) & 27.85 & 17.40 & 46.57 & 45.09 & \textbf{0.42\%} & \textbf{59.1} \\
\bottomrule
\end{tabular}
}
\caption{Matched 60-sample decoding ablation on `E2` (*Hai Bà Trưng* subset).}
\label{tab:decoding-ablation}
\end{table}
```

**Key Trade-off Finding:** Unpenalized Greedy decoding suffers from severe **14.19% 4-gram repetition** (unusable when read aloud via TTS), whereas Balanced decoding slashes repetition by **97.0% relative** (**14.19% $\rightarrow$ 0.42%**) and cuts median latency by **13.1%**. However, strict `no_repeat_ngram_size=4` also blocks legitimately recurring multi-word Vietnamese historical titles (e.g., *"Lịch sử Việt Nam bằng tranh"*, *"Hai Bà Trưng"*), explaining the drop in OCR Recall (**70.89 $\rightarrow$ 45.09**). This reveals an actionable future-work direction: **Entity-Exempt Repetition Penalties** that protect verified OCR entities while still banning prose loops.

### 6.3 Qualitative Error Analysis (Before vs. After)

Inspection of `reports/ban_error_analysis.md` uncovers four concrete qualitative patterns:
1. **Eliminating Zero-Shot Apology & Generic-Map Hallucinations:** On real textbook photos — e.g., combine harvesters in a golden rice field (`Lich_Su_va_Dia_Li_9__figure_page99_1`) and cyclists on a forest trail (`figure_page70_0`) — `B0` apologizes (*"Xin lỗi vì đã gây hiểu lầm trước đó..."*) and hallucinates *"a small map of Vietnam with Hanoi and HCMC"* (ROUGE-L `0.058`, `0.100`). Grounded fine-tuning (`E2`/`E3`) restores faithful descriptions (`0.294`, `0.257`) and eliminates `B0`'s cultural misattribution on `Hai_Ba_Trung__figure_page28_0` (*"Chinese traditional painting style"*).
2. **Cross-Lingual Code-Switching in Compact `E3` (`Qwen2-VL-2B`):** On dense historical maps with noisy OCR (`Lich_Su_va_Dia_Li_9__figure_page65_0`) and multi-branch diagrams (`figure_page98_0`), the 2B model occasionally drifts into Chinese characters (*"Bối背景是越南北部的地形..."*, *"cấp層"*). Crucially, **`HistoricalFactualityVerifier` flagged 4 of the 5 worst failure cases (`is_uncertain=True`)**, protecting blind listeners via `TTSPlugin`'s safety hedge.
3. **Non-Latin Historical Posters:** On a Soviet–Vietnam poster (`figure_page38_2`) containing Cyrillic Russian text, Vietnamese-only `VietOCR` emits garbled Latin tokens (`"BLETHAM. Beauko..."`), correctly caught as `is_uncertain=True`.
4. **Reference Noise Confirmed by Grounded OCR:** On `figure_page98_0`, even the original synthetic reference misprints *"TRỤ CỔ TỬ CỦA CỘNG ĐỒNG ASEAN"*, whereas Track C's OCR accurately extracts *"TRỤ CỘT CỦA CỘNG ĐỒNG ASEAN"*.

---

## 8. Summarization of the Proposed Method

Compared to standard ungrounded image captioning baselines and the initial reference framework, our system introduces four synergistic improvements tailored to blind Vietnamese learners:

1. **Leak-Free Book-Level Benchmark & Data Audit:** We uncover and repair severe quality defects in synthetic Vietnamese historical captions (4 runaway repetition loops >850 words, Markdown artifacts, historical anachronisms) and establish a strict book-level split (`1,629` figures across `14` books: `1,183` train / `210` val / `236` test, zero book leakage).
2. **Reading-Order-Preserving Vietnamese Document OCR (`RapidOCR + VietOCR + Recursive XY-Cut + Adaptive Preprocessing`):** Achieves **92.12% Vietnamese diacritic Token F1** across 55 real historical figures and gains up to **+15.91% Word Accuracy** under hard blind-photography degradations without degrading clean scans, supplying `ocr_cache_all.json` across all 1,629 figures.
3. **OCR & Page-Context Grounded QLoRA VLM (`E2`/`E3`) with Post-Hoc Factuality Verification:** Nearly doubles ROUGE-L (**14.12 $\rightarrow$ 27.00**), quadruples BLEU-4 (**4.11 $\rightarrow$ 16.57**), raises BERTScore (**84.02 $\rightarrow$ 88.14**), slashes 4-gram repetition by **97%** via balanced decoding, and pairs generation with `HistoricalFactualityVerifier` (reducing uncertainty rate **84.3% $\rightarrow$ 12.7%** while flagging 4/5 hardest failure cases).
4. **Multi-Level Accessible Historical TTS (`TTSPlugin`):** Strips 100% Markdown/preambles, normalizes Vietnamese historical notation (`TCN`, Roman numerals), and delivers user-selectable concise/medium/detailed Vietnamese audio with LRU caching.
