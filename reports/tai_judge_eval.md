# Track D (Tài) — Historical Entity F1 & LLM-as-a-Judge Evaluation Report

- **Judge Backend:** `gemini` (`gemini-2.5-flash`)
- **Stratified Judge Subset:** `N = 50` (`seed=42`)

## 1. Overall Results Across Experiments

| Experiment | N | Entity P ↑ | Entity R ↑ | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) ↑ | Factuality (1–5) ↑ | Clarity (1–5) ↑ | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_tai` | 236 | 49.94 | 47.99 | **47.73** | 79.65 | 22.42% | 1.60 | 1.72 | 2.20 | **1.84** |
| `b0_qwen25vl_zeroshot` | 236 | 23.88 | 23.90 | **22.66** | 80.54 | 51.90% | 1.52 | 1.70 | 1.42 | **1.55** |
| `e2_ban` | 236 | 50.80 | 48.76 | **48.64** | 83.97 | 21.38% | 2.62 | 2.62 | 1.86 | **2.37** |
| `e3_ban` | 236 | 53.67 | 50.83 | **51.03** | 85.17 | 14.41% | 2.44 | 2.50 | 2.02 | **2.32** |

## 2. Breakdown by Document Type (`Picture Book` vs. `SGK`)

| Experiment | Doc Type | N | Entity F1 ↑ | Halluc Rate ↓ | Judge Avg (1–5) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `b0_tai` | `Picture Book` | 96 | 56.41 | 21.24% | 1.85 |
| `b0_tai` | `SGK` | 140 | 41.77 | 23.22% | 1.83 |
| `b0_qwen25vl_zeroshot` | `Picture Book` | 96 | 16.36 | 74.50% | 1.91 |
| `b0_qwen25vl_zeroshot` | `SGK` | 140 | 26.99 | 36.41% | 1.19 |
| `e2_ban` | `Picture Book` | 96 | 58.51 | 13.93% | 2.47 |
| `e2_ban` | `SGK` | 140 | 41.87 | 26.49% | 2.27 |
| `e3_ban` | `Picture Book` | 96 | 65.99 | 5.42% | 2.33 |
| `e3_ban` | `SGK` | 140 | 40.77 | 20.57% | 2.31 |

## 3. Sample Qualitative Judge Rationales

### `b0_tai`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=3/5 — *Candidate accurately identifies the image as a historical map with regions like Giao Chỉ, but contains several OCR misreadings and fabrications (e.g., 'Biên Đông', 'Nhà Trang') and hallucinates visual details like black areas.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=3/5 — *Mô tả của thí sinh có nhiều chi tiết không khớp với ảnh gốc (như 'mặc đồ bảo hộ', 'cây cỏ xanh mướt' trong khi ảnh đen trắng, hay tả sai bối cảnh tranh lịch sử truyền thống), đồng thời tự bịa đặt các yếu tố không có thật.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=3/5 — *The candidate incorrectly describes a black-and-white historical illustration as a colorful painting with a dining table, and contains typos ('tranho') and meta-commentary about image resolution.*

### `b0_qwen25vl_zeroshot`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=2/5 — *Candidate includes Chinese characters ('突出轮廓和重要区域') which ruins blind listening clarity, and mixes some layout details, though it correctly identifies the map of Giao Chi.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=2/5, Factuality=3/5, Clarity=2/5 — *The candidate has formatting noise like bullet points and numbering, and contains strange AI artifacts ('áo vá发生的'). It captures the general scene of people fighting a tiger in black and white, but misinterprets some visual details.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=2/5 — *The candidate prediction hallucinates several visual details (children lying under the table, food on a round table, pottery jars) that do not match the reference or historical context, and includes formatting artifacts and redundant structures.*

### `e2_ban`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate captures the visual content and historical names of the map reasonably well, but includes formatting artifacts like bullet points and unhelpful conversational phrases at the beginning and end, making it less suitable for blind listening.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=3/5 — *Candidate accurately describes the black and white illustration of men fighting a tiger in a rugged environment. However, it retains structural bullet points and introductory headers that slightly detract from pure text-to-speech clarity.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=2/5 — *Candidate has severe formatting and structural issues (truncated text, includes section headers and markdown-like labels), hallucinates details like modern short skirts and little boys instead of historical figures like Lac Tuong, and fails TTS friendliness guidelines.*

### `e3_ban`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=1/5 — *The candidate captures that the image is a historical map of Giao Chi, but it deteriorates into a chaotic, repetitive list of misidentified river and place names and ends abruptly with a hanging quote, making it completely unsuitable for blind listening.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *Candidate provides a mostly faithful description of the black-and-white illustration showing a tiger attacking people in a jungle, but it abruptly cuts off at the end and retains structural bullet/heading labels rather than being optimized for fluid blind listening.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=2/5 — *The candidate provides a decent general description of the black-and-white illustration, but includes some formatting noise (headings/labels) which affects blind listening clarity, and cuts off mid-sentence.*
