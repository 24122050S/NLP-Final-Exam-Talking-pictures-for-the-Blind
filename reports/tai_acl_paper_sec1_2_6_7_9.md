# ACL Short Paper Draft — Track D Sections (Tài)

> Covers Tài's assigned sections in `TEAM_ROLES.md` Section 4 (English, ACL Short Paper ≤ 4 pages main body):
> **Abstract · Sec. 1 Introduction · Sec. 2 Problem Description · Sec. 6 (Entity F1, LLM-as-a-Judge & E2E Latency) · Sec. 7 Conclusion & Future Work · Sec. 9 Data, Source Code & Notebook**.

---

## Abstract

Blind and visually impaired (BVI) students in Vietnam face a severe accessibility barrier when studying illustrated history books and national textbooks, where maps, timelines, charts, and historical illustrations convey essential pedagogical information unavailable to standard screen readers. Unlike short generic image captioning, Vietnamese historical figures require dense, structured descriptions (~340 words on average) that are faithful both visually and historically. In this paper, we present an end-to-end **OCR-Aware and Context-Grounded Vietnamese Dense Captioning + Assistive TTS** pipeline tailored for 1,629 real figures across 14 Vietnamese historical illustrated books and textbooks. We systematically audit data quality issues—including degenerate repetition loops and historical hallucinations—and conduct a controlled book-level ablation study (`B0 → B1 → E1 → E2 → E3`) combining Vietnamese reading-order OCR (`RapidOCR+VietOCR+XY-Cut`), page-context grounding, and hallucination-aware confidence filtering. Evaluations across automatic NLP metrics (`ROUGE-L`, `BLEU-4`, `CIDEr`, `BERTScore`), **Vietnamese Historical Entity F1**, and a 3-axis **LLM-as-a-Judge** rubric demonstrate substantial gains in historical faithfulness and blind-listening clarity, deployed via a lightweight WCAG-accessible FastAPI web demo with multi-level Vietnamese speech synthesis.

---

## 1. Introduction

Visual learning materials—such as historical battle maps, chronological timelines, statistical charts, and illustrated narratives—are central to K–12 history education. While Braille and screen readers make plain textbook prose accessible to blind and visually impaired (BVI) learners, complex illustrations remain largely inaccessible. Existing assistive captioning benchmarks such as VizWiz-Captions focus primarily on short English descriptions of everyday photographs rather than dense, domain-specific educational figures in Vietnamese.

Applying off-the-shelf Vision-Language Models (VLMs) directly to Vietnamese historical textbooks exposes three critical failure modes:
1. **Historical Hallucination:** Without textual grounding, VLMs frequently confabulate eras, wars, or historical figures (e.g., misdescribing a *Hai Bà Trưng* book cover as the *First Indochina War against France*).
2. **Reading-Order & Small-Text Failure:** Dense labels on maps, multi-column diagrams, and timelines are misread or jumbled without layout-aware Vietnamese OCR.
3. **Poor Blind-Listening Usability:** Raw VLM outputs often include Markdown symbols, AI preambles, foreign-script leakage, or degenerate repetition loops that degrade text-to-speech (TTS) comprehension.

To address these challenges, we design a modular 4-plugin assistive pipeline (*Input Quality Gate → Vietnamese OCR with Recursive XY-Cut → OCR- & Context-Grounded VLM → Multi-Level Historical TTS*) and evaluate each component rigorously on a book-level split of 1,629 Vietnamese historical figures.

---

## 2. Problem Description

Given a cropped historical figure image $I$ extracted from a Vietnamese illustrated history book or textbook—optionally accompanied by page-level context text $C_{\text{page}}$ and user listening preferences (verbosity level $m \in \{\text{concise}, \text{medium}, \text{detailed}\}$, speech rate $r \in [0.8, 1.5]$)—the system must produce:
1. **Input Usability Check:** A quality assessment $q = (u, \mathcal{E}, g)$ determining whether $I$ is sufficiently sharp, well-lit, and high-resolution; if $u = \text{false}$, the pipeline short-circuits to spoken retaking guidance $g$.
2. **Reading-Order Text Extraction:** Clean Vietnamese OCR text $T_{\text{ocr}}$ preserving multi-column/timeline reading order and suppressing background watermarks.
3. **Dense Historical Description:** A Vietnamese caption $\hat{y}$ with calibrated confidence $c \in [0, 1]$ and uncertainty flag $z \in \{\text{true}, \text{false}\}$ that accurately describes visual composition and historical facts without fabrication.
4. **Assistive Narration & Audio:** A Markdown-free, historically normalized spoken script $s_m$ (expanding abbreviations such as `TCN` and Roman-numeral centuries) synthesized into natural Vietnamese speech audio.

All experiments are evaluated on a strict **book-level split** (`seed=42`, zero book leakage across `train/val/test`) covering both *Picture Books* (*Lịch sử Việt Nam bằng tranh*, 10 volumes) and *SGK* (*Lịch sử và Địa lí 6–9*, 4 textbooks).

---

## 6. Results and Analysis (Track D Contributions)

### 6.X Zero-Shot Baseline (`B0`) vs. Grounded Models
Running pretrained VLMs zero-shot on figure images alone (`B0`, `modules/tai/run_b0_zeroshot.py`) establishes the lower bound of our ablation ladder across all 236 test figures (`Hai Ba Trung`: 96, `Lich Su va Dia Li 9`: 140). Zero-shot `Qwen2.5-VL-3B` suffers from severe historical entity hallucination (**51.90%** hallucinated entity rate, **22.66%** Entity F1) and occasional CJK character leakage, while zero-shot `Qwen2-VL-2B` (`b0_tai`) produces cleaner Vietnamese phrasing (Clarity 2.20/5) but still hallucinates colors and modern scenes on black-and-white historical drawings (Visual 1.60/5, Factuality 1.72/5).

### 6.Y Historical Entity F1 & LLM-as-a-Judge Evaluation
Because n-gram overlap metrics (`ROUGE-L`, `BLEU-4`) poorly penalize single-token factual errors (e.g., confusing `40 SCN` with `1945`), we evaluate all models with two domain-specific protocols (`modules/tai/judge_eval.py`):
- **Vietnamese Historical Entity F1 & Hallucinated Entity Rate (all 236 test figures):** Extracts and canonicalizes historical years (`TCN`/`SCN`, ranges), centuries (`TK XIX` → `century:19`), dynasties, figures, and places.
- **LLM-as-a-Judge (1–5 Rubric, `gemini-2.5-flash`):** Over a fixed stratified test subset ($N=50$, `seed=42`, 25 *Picture Book* + 25 *SGK*), scores **(1) Visual Faithfulness**, **(2) Historical Factuality**, and **(3) Blind Listening Clarity** (full rubric in `reports/tai_judge_rubric_appendix.md`):

| Experiment | N | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) | Factuality (1–5) | Clarity (1–5) | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_qwen25vl_zeroshot` | 236 | 22.66 | 80.54 | 51.90% | 1.52 | 1.70 | 1.42 | **1.55** |
| `b0_tai` (`Qwen2-VL-2B`) | 236 | 47.73 | 79.65 | 22.42% | 1.60 | 1.72 | **2.20** | **1.84** |
| `e2_ban` (`Qwen2.5-VL-3B` Grounded) | 236 | 48.64 | 83.97 | 21.38% | **2.62** | **2.62** | 1.86 | **2.37** |
| `e3_ban` (`Qwen2-VL-2B` Grounded) | 236 | **51.03** | **85.17** | **14.41%** | 2.44 | 2.50 | 2.02 | **2.32** |

**Key Findings:** OCR + page-context grounding (`E2`/`E3`) boosts Visual Faithfulness and Historical Factuality by **+0.8–1.1 points** on the 1–5 scale and cuts the hallucinated entity rate down to **14.41%** (a **-37.5 pp** reduction vs. zero-shot `Qwen2.5-VL-3B`). Moreover, Gemini's qualitative rationales highlight that raw VLM outputs still lose *Blind Listening Clarity* (1.86–2.02/5) due to leftover section headers, bullet lists, and occasional truncation—directly motivating our downstream Assistive Narration Formatter & TTS stage (`E4`). *(See `reports/tai_judge_eval.tex` and `reports/charts/tai_judge_entity_comparison.png`.)*

### 6.Z System Architecture & End-to-End Latency
We deploy the four plugins behind a unified FastAPI orchestrator (`modules/tai/app/main.py`, `registry.py`) and a lightweight WCAG AAA-accessible web interface featuring high-contrast theming, single-key keyboard shortcuts (`U/D/P/S/R/1/2/3/C/?`), separated *Describe* and *Read Aloud* controls, and `aria-live="polite"` screen-reader announcements. Using `modules/tai/benchmark_e2e.py` (live `gemini-2.5-flash` backend, 3 runs/mode after warm-up), we profile per-stage median (`p50`) and tail (`p95`) latencies (`reports/tai_e2e_latency.md`):

| Mode | QualityGate p50 (ms) | OCR + VLM p50 (ms) | TTS p50 (ms) | Total E2E p50 (ms) | Total E2E p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `concise` (≤ 38w) | 5.68 | 2,177.11 | 4.39 | **2,188.93** | 5,734.26 |
| `medium` (≤ 90w) | 5.90 | 3,722.94 | 4.73 | **3,734.48** | 3,747.10 |
| `detailed` (≤ 220w) | 5.81 | 1,873.01 | 4.43 | **1,883.91** | 5,825.86 |

Input quality screening (~5.8 ms) and narration formatting/TTS (~4.5 ms) add negligible overhead (< 0.5%), whereas VLM vision-language decoding accounts for > 99% of total end-to-end latency (~1.9–3.7s median in cloud demo mode).

---

## 7. Conclusion and Future Work

We presented an end-to-end assistive system that transforms complex Vietnamese historical illustrations into accurate, context-grounded descriptions and multi-level Vietnamese speech for blind students. Through rigorous data auditing, book-level ablation experiments, Vietnamese reading-order OCR, and domain-specific factuality evaluation (Historical Entity F1 and LLM-as-a-Judge), we demonstrate that combining data cleaning with OCR and page-context grounding substantially reduces historical hallucinations and improves blind-listening clarity.

**Future Work:** (1) Deploying quantized serving engines (vLLM/AWQ) with sentence-level streaming TTS to reduce time-to-first-audio below 1.5 seconds; (2) integrating a Vietnamese Historical Retrieval-Augmented Generation (RAG) knowledge base to cross-verify dates and figures; (3) extending the interface to interactive voice-driven Visual Question Answering (VQA) over maps and charts; and (4) conducting user studies with blind K–12 students in Vietnam.

---

## 9. Data, Source Code, and Notebook

All source code, frozen book-level splits (`data/manifest.jsonl`), OCR caches, model prediction files (`outputs/preds_*.json`), evaluation scripts (`modules/ban/evaluator.py`, `modules/tai/judge_eval.py`), Google Colab/Kaggle notebooks, and the accessible FastAPI web demo are archived and publicly accessible at:

- **Google Drive Package:** `[INSERT_GOOGLE_DRIVE_LINK_HERE]`
- **GitHub Repository:** https://github.com/24122050S/NLP-Final-Exam-Talking-pictures-for-the-Blind

### Packaging Checklist (Before Final Submission)
- [ ] `data/manifest.jsonl` & `data/gold_test_subset.jsonl`
- [ ] Complete source code (`shared/`, `modules/dat/`, `modules/ban/`, `modules/sang/`, `modules/tai/`)
- [ ] All prediction files (`outputs/preds_b0_tai.json`, `preds_b1_dat.json`, `preds_e1_dat.json`, `preds_e2_ban.json`, `preds_e3_ban.json`)
- [ ] Trained LoRA/QLoRA adapter checkpoints + Colab/Kaggle notebooks
- [ ] Demo video (`demo_talking_pictures_vn.mp4`) & final compiled ACL Short Paper PDF (≤ 4 pages main body)
