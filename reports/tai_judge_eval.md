# Track D (Tài) — Historical Entity F1 & LLM-as-a-Judge Evaluation Report

> **Mock test only.** This archived run compared four simulated predictions with themselves because references were missing. Exclude these scores from model comparisons. Run judge_eval.py with a matching reference manifest for evaluation.

- **Judge Backend:** `heuristic` (`heuristic-v1`)
- **Stratified Judge Subset:** `N = 4` (`seed=42`)

## 1. Overall Results Across Experiments

| Experiment | N | Entity P ↑ | Entity R ↑ | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) ↑ | Factuality (1–5) ↑ | Clarity (1–5) ↑ | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_tai` | 4 | 100.00 | 100.00 | **100.00** | 100.00 | 0.00% | 5.00 | 5.00 | 5.00 | **5.00** |

## 2. Breakdown by Document Type (`Picture Book` vs. `SGK`)

| Experiment | Doc Type | N | Entity F1 ↑ | Halluc Rate ↓ | Judge Avg (1–5) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `b0_tai` | `Picture Book` | 2 | 100.00 | 0.00% | 5.00 |
| `b0_tai` | `SGK` | 2 | 100.00 | 0.00% | 5.00 |

## 3. Sample Qualitative Judge Rationales

### `b0_tai`
- **Hai_Ba_Trung__figure_page2_0** (Picture Book): Visual=5/5, Factuality=5/5, Clarity=5/5 — *Strong historical entity alignment (f1=100.0%); clean tts-ready vietnamese phrasing.*
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=5/5, Factuality=5/5, Clarity=5/5 — *Strong historical entity alignment (f1=100.0%); clean tts-ready vietnamese phrasing.*
- **Lich_Su_va_Dia_Li_9__figure_page45_0** (SGK): Visual=5/5, Factuality=5/5, Clarity=5/5 — *Strong historical entity alignment (f1=100.0%); clean tts-ready vietnamese phrasing.*
