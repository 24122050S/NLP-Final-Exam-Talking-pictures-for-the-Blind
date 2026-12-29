# Track D (Tài) — Historical Entity F1 & LLM-as-a-Judge Evaluation Report

- **Judge Backend:** `gemini` (`gemini-3.5-flash-lite`)
- **Stratified Judge Subset:** `N = 50` (`seed=42`)

## 1. Overall Results Across Experiments

| Experiment | N | Entity P ↑ | Entity R ↑ | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) ↑ | Factuality (1–5) ↑ | Clarity (1–5) ↑ | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_tai` | 236 | 49.94 | 48.10 | **47.78** | 79.70 | 22.42% | 1.58 | 1.78 | 2.22 | **1.86** |
| `b0_qwen25vl_zeroshot` | 236 | 24.26 | 24.40 | **23.14** | 80.47 | 51.90% | 1.60 | 1.76 | 1.48 | **1.61** |
| `b1_dat` | 236 | 51.87 | 49.90 | **49.54** | 86.74 | 23.53% | 2.54 | 2.76 | 2.02 | **2.44** |
| `e1_dat` | 236 | 52.69 | 51.64 | **51.13** | 86.52 | 19.18% | 2.70 | 2.78 | 2.16 | **2.55** |
| `e2_ban` | 236 | 50.77 | 48.87 | **48.68** | 83.97 | 21.38% | 2.82 | 2.86 | 2.02 | **2.57** |
| `e3_ban` | 236 | 53.67 | 50.90 | **51.07** | 85.17 | 14.41% | 2.54 | 2.72 | 2.18 | **2.48** |

## 2. Breakdown by Document Type (`Picture Book` vs. `SGK`)

| Experiment | Doc Type | N | Entity F1 ↑ | Halluc Rate ↓ | Judge Avg (1–5) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `b0_tai` | `Picture Book` | 96 | 56.41 | 21.24% | 1.87 |
| `b0_tai` | `SGK` | 140 | 41.86 | 23.22% | 1.85 |
| `b0_qwen25vl_zeroshot` | `Picture Book` | 96 | 16.36 | 74.50% | 1.97 |
| `b0_qwen25vl_zeroshot` | `SGK` | 140 | 27.79 | 36.41% | 1.25 |
| `b1_dat` | `Picture Book` | 96 | 54.83 | 26.08% | 2.24 |
| `b1_dat` | `SGK` | 140 | 45.91 | 21.78% | 2.64 |
| `e1_dat` | `Picture Book` | 96 | 61.82 | 15.26% | 2.71 |
| `e1_dat` | `SGK` | 140 | 43.80 | 21.87% | 2.39 |
| `e2_ban` | `Picture Book` | 96 | 58.51 | 13.93% | 2.71 |
| `e2_ban` | `SGK` | 140 | 41.93 | 26.49% | 2.43 |
| `e3_ban` | `Picture Book` | 96 | 65.99 | 5.42% | 2.43 |
| `e3_ban` | `SGK` | 140 | 40.84 | 20.57% | 2.53 |

## 3. Sample Qualitative Judge Rationales

### `b0_tai`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=3/5 — *Candidate attempts to describe a historical map with ancient commanderies like Giao Chi and Cuu Chan, but introduces major transcription and spelling errors (e.g., Bien Dong, Cu Chan turned into Cư Chân/Cư Châu, and heavy hallucination of unrelated modern names like Nhà Trang). The structure is reasonably clear for TTS though.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=4/5 — *Mô tả nắm bắt được nội dung chính (cuộc chiến giữa con người và hổ trong rừng), nhưng có một số chi tiết suy diễn không chính xác so với tranh đen trắng (như cây cỏ xanh mướt, đồ bảo hộ) và một vài lỗi đánh máy nhỏ.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=2/5 — *The candidate prediction misinterprets several visual elements (e.g., claiming all are sitting at a dining table, meta-commentary about image resolution) and includes conversational filler unsuitable for blind listeners.*

### `b0_qwen25vl_zeroshot`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=3/5, Factuality=4/5, Clarity=2/5 — *Candidate contains foreign Chinese characters ('突出轮廓和重要区域') which ruins the blind listening clarity for Vietnamese text-to-speech, and includes minor formatting/structural labels.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=2/5 — *Candidate accurately identifies the black-and-white illustration of people fighting a tiger, matching the context about collecting tiger skin. However, it uses structural formatting (numbered lists) and includes some awkward or mixed-language phrasing ('mặc áo vá发生的'), making it less ideal for blind listening.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=2/5, Factuality=3/5, Clarity=1/5 — *Candidate hallucinated details not present in the image (e.g., children eating under the table, round table with various foods) and used a structured outline format with numbering and markdown-like headings, which is unsuitable for blind listening.*

### `b1_dat`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate accurately describes the historical map layout and many historical place names, but includes structural formatting noise like bullet points and conversational filler ('Hy vọng mô tả này đầy đủ và chi tiết!') which lowers the listening clarity for blind students.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate accurately describes the visual scene of people fighting a tiger in black and white, though it includes minor formatting noise and repetitive headings that affect blind listening clarity.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=3/5 — *Candidate accurately describes the black and white illustration of the three characters (likely the Lạc tướng and related figures based on context), but contains some minor formatting noises like '+ Ngươi duyên ông 2' and slight descriptive variations.*

### `e1_dat`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=2/5 — *Candidate uses structured headings that resemble Markdown layout noise rather than smooth flowing text for blind listeners, and introduces an anachronistic or incorrect term 'Gia Định'. However, it generally identifies the geographic map content correctly.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate accurately describes the black-and-white tiger attack scene and aligns well with the context about gathering tiger skins, but includes unnecessary conversational filler at the end and some minor formatting noise.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=3/5, Factuality=3/5, Clarity=2/5 — *The candidate description captures the general black-and-white sketch of three figures in a traditional room, but contains mixed-up details (e.g., misidentifying the men/women and mixing English/Vietnamese words like 'food' and '食物'). It also includes conversational AI filler at the end, which lowers listening clarity.*

### `e2_ban`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate accurately describes the historical map and its geographical features, but includes some formatting noise, markdown-like symbols, and stray foreign text such as 'Bản的地图' and '(dấu chấm企业在)' which lowers the listening clarity for blind students.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate provides a detailed description of the black-and-white illustration depicting men fighting a tiger, closely matching the visual reference and context about hunting tigers in the jungle. However, it includes structural formatting headers and boilerplate notes ('Mô tả tổng quan:', 'Đối tượng chính:', 'Lưu ý:') which detract from a natural reading experience for blind listeners.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=3/5, Factuality=2/5, Clarity=3/5 — *Candidate accurately identifies the black-and-white sketch style and three figures, but includes some minor visual misinterpretations (e.g., describing a young boy instead of a young man, modern clothing terms like 'áo sơ mi') and misses the specific historical context of the Lac General meeting mentioned in the reference and OCR context.*

### `e3_ban`
- **Hai_Ba_Trung__figure_page7_0** (Picture Book): Visual=2/5, Factuality=2/5, Clarity=1/5 — *The candidate description hallucinates a massive, disorganized list of rivers and locations that do not match the reference or map context, uses markdown formatting symbols, and cuts off abruptly at the end.*
- **Hai_Ba_Trung__figure_page11_0** (Picture Book): Visual=4/5, Factuality=4/5, Clarity=2/5 — *The candidate provides a good visual description of the tiger and people fighting, but it cuts off abruptly at the end and includes some formatting noise and minor markdown-like headings which are not ideal for blind listening.*
- **Hai_Ba_Trung__figure_page19_0** (Picture Book): Visual=4/5, Factuality=3/5, Clarity=4/5 — *The candidate accurately describes the visual elements and composition of the black-and-white illustration (three figures, indoor setting, serving food/objects) with minor descriptive variations, though it misses specific historical naming context from the OCR like Lac tuong Melinh and Chu Dien.*
