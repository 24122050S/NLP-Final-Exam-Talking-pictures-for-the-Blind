# Bài Trình Bày Seminar Hoàn Chỉnh (Đúng 20 Slide — Hợp Nhất 4 Thành Viên)

> **Tuân thủ tuyệt đối [LM-code_requirements.pdf](../LM-code_requirements.pdf) (Mục II):**
> - **Tổng số slide:** Đúng **20 slide** (bao gồm Slide Tiêu đề và Slide Tài liệu tham khảo).
> - **Đủ 9 mục bắt buộc:** (1) Giới thiệu & động lực · (2) Mô tả bài toán · (3) Các hướng tiếp cận liên quan · (4) Dữ liệu · (5) Mô hình/phương pháp dự kiến · (6) Kế hoạch thực nghiệm & đánh giá · (7) Phân tích kết quả định lượng & định tính · (8) Hướng phát triển · (9) Tài liệu tham khảo.
> - **Phân công thuyết trình 4 thành viên (25% × 4):** Tài (`Slide 1–3, 16–20`) · Bản (`Slide 4–6, 10–12`) · Đạt (`Slide 7–9`) · Sang (`Slide 13–15`).

---

## SLIDE 1 — Trang Bìa *(Tài)*
- **Tên đề tài:** *Talking Pictures for the Blind: OCR-Aware & Context-Grounded Vietnamese Dense Captioning + Assistive TTS cho Sách Tranh & SGK Lịch Sử Việt Nam*
- **Môn học:** Xử lý Ngôn ngữ Tự nhiên / Mô hình Ngôn ngữ (NLP / LM)
- **Nhóm thực hiện (4 thành viên — 25% × 4):** Đạt (Track A) · Bản (Track B) · Sang (Track C) · Tài (Track D)
- **Thông điệp cốt lõi:** Chuyển đổi 1.629 hình minh họa lịch sử Việt Nam (tranh vẽ, bản đồ, biểu đồ, dòng thời gian) thành mô tả tiếng Việt trung thực lịch sử và giọng đọc trợ năng 3 mức độ cho học sinh khiếm thị.

---

## SLIDE 2 — Giới Thiệu & Động Lực *(Tài)*
- **Bối cảnh thực tế tại Việt Nam:**
  - Học sinh khiếm thị đọc được văn bản thuần qua Braille / Screen Reader nhưng **mất hoàn toàn thông tin thị giác** từ bản đồ chiến dịch, dòng thời gian, biểu đồ và tranh minh họa trong *Lịch sử Việt Nam bằng tranh* & *SGK Lịch sử – Địa lí 6–9*.
  - Các mô hình captioning truyền thống (như `BLIP`) chỉ sinh câu tiếng Anh ngắn 10–15 từ, không đọc nổi chữ tiếng Việt có dấu trên sơ đồ nhiều cột và dễ **ảo giác lịch sử nghiêm trọng**.
- **3 thách thức cốt lõi cần giải quyết:**
  1. **Ảo giác lịch sử:** Bìa *Hai Bà Trưng* bị nhãn gốc bịa thành *"kháng chiến chống Pháp"*; ảnh Cách mạng tháng Tám tại Nhà hát Lớn Hà Nội bị bịa thành *"độc lập Pakistan 1947"*.
  2. **Đọc sai thứ tự bố cục & watermark:** Hơn nửa ảnh SGK (`52,2%`) chứa chữ dày đặc trong bảng/cột/bản đồ kèm watermark NXB.
  3. **Khó nghe qua TTS:** Mô tả gốc dài ~342 từ, `92,5%` dính ký hiệu Markdown (`**`, `#`) và `66,7%` chứa lời mở đầu kiểu AI.

---

## SLIDE 3 — Mô Tả Bài Toán: Phát Biểu, Phạm Vi & I/O *(Tài)*
- **Phát biểu & Mục tiêu:** Biến ảnh hình minh họa cắt từ sách lịch sử Việt Nam (`figure_image`) thành mô tả tiếng Việt trung thực cả về thị giác lẫn lịch sử và âm thanh đọc thân thiện cho người khiếm thị.
- **Đầu vào (Input):** Ảnh `figure_pageX_Y.png` + tùy chọn ngữ cảnh trang (`metadata`, `text_in_image`) + chế độ nghe (`concise / medium / detailed`) + tốc độ đọc (`0.8x–1.5x`).
- **Đầu ra (Output):**
  1. Trạng thái kiểm định ảnh (`is_usable` + câu nhắc chụp lại nếu ảnh mờ/tối).
  2. Văn bản chữ Việt trích xuất đúng thứ tự đọc (`ocr_text`).
  3. Mô tả tiếng Việt có neo ngữ cảnh kèm độ tin cậy `confidence` & cờ `is_uncertain`.
  4. Câu thuyết minh đã làm sạch/chuẩn hóa thuật ngữ lịch sử (`TCN`, số La Mã) + tệp âm thanh MP3 (`Edge-TTS`).
- **Ví dụ minh họa trực quan:** Bìa *Hai Bà Trưng* (`figure_page2_0.png`) → OCR đọc đúng 100% *"LỊCH SỬ VIỆT NAM BẰNG TRANH — TẬP 6: HAI BÀ TRƯNG"* → loại bỏ ảo giác *"kháng chiến chống Pháp"*.
- **Phạm vi:** Tập trung hoàn toàn vào sách tranh & SGK Lịch sử Việt Nam (loại bỏ bài toán vật cản giao thông đường phố khỏi phạm vi báo cáo).

---

## SLIDE 4 — Các Hướng Tiếp Cận Liên Quan *(Bản)*
| Hướng tiếp cận | Đại diện tiêu biểu | Ưu điểm | Hạn chế với sách Lịch sử Việt Nam |
| :--- | :--- | :--- | :--- |
| **1. General / Blind Scene Captioning** | VizWiz-Captions (Gurari et al., 2020), `BLIP` / `ViT-GPT2` | Nhẹ, chuẩn cho câu tiếng Anh ngắn 10–15 từ | Không sinh được mô tả dài tiếng Việt (~342 từ), bỏ sót chữ trong bản đồ/biểu đồ |
| **2. OCR-Augmented Captioning** | Multi-Modal Captioning for Visually Impaired (2021) | Tích hợp token OCR giúp đọc nhãn/biển báo | Chưa xử lý dấu tiếng Việt, watermark SGK và thứ tự đọc sơ đồ nhiều cột |
| **3. Multilingual VLMs** | `Qwen2.5-VL-3B`, `Qwen2-VL-2B`, `InternVL2.5` | Hỗ trợ văn bản dài tiếng Việt, tinh chỉnh nhẹ bằng QLoRA 4-bit | Zero-shot bịa ảnh thành bản đồ (`84,3%` uncertain), dễ lặp câu nặng dưới greedy decoding |

---

## SLIDE 5 — Đối Chiếu Với Tài Liệu Tham Khảo & Đóng Góp Của Nhóm *(Bản)*
- **Kế thừa từ tài liệu tham khảo nền:** Bài toán *Talking Pictures for the Blind*, chuẩn VizWiz-Captions (Gurari et al., 2020), tích hợp OCR (2021) và kiểm soát chất lượng ảnh đầu vào (2023) *(+ paper gốc cột Notes)*.
- **4 điểm mới có cơ sở của nhóm:**
  1. **Dữ liệu Việt Nam & Book-Level Split:** Chuẩn hóa 1.629 hình từ 14 cuốn sách/SGK Lịch sử VN, kiểm định lỗi nhãn gốc và xây tập **Gold Test 60 mẫu** (**`60/60` đã xác minh trực quan bằng mắt**).
  2. **Hybrid Vietnamese Document OCR (`RapidOCR + VietOCR + Recursive XY-Cut + Adaptive Preprocessing`):** Tăng Token F1 tiếng Việt lên **`92,12%`** và xuất kho `ocr_cache_all.json` cho toàn bộ 1.629 ảnh.
  3. **OCR & Page-Context Grounded QLoRA VLM (`E2`/`E3`) + `HistoricalFactualityVerifier`:** Gần gấp đôi ROUGE-L, gấp 4 lần BLEU-4 và giảm mạnh tỷ lệ ảo giác thực thể.
  4. **Multi-Level Historical TTS + WCAG AAA Web Demo:** Chuẩn hóa thuật ngữ lịch sử, kiểm soát độ dài 3 mức độ (`100%` đạt chuẩn trên 236 đầu ra `E2`).

---

## SLIDE 6 — Kiến Trúc Hệ Thống 4 Plugin Độc Lập *(Bản)*
- **Giao tiếp qua hợp đồng duy nhất `shared/interfaces.py` (`0%` xung đột Git):**
  `QualityGatePlugin (Đạt)` → `OCRSafetyPlugin (Sang)` → `CaptionPlugin (Bản)` → `TTSPlugin (Sang)` → `FastAPI + Accessible Web Demo (Tài)`
- **Thang thực nghiệm Ablation thống nhất (trên cùng 236 ảnh Test chia theo đầu sách):**
  - `B0` (Tài & Bản): Zero-Shot Pretrained VLM (`Qwen2.5-VL-3B` & `Qwen2-VL-2B`, `image_only`).
  - `B1` → `E1` (Đạt): Standard QLoRA trên nhãn thô vs. nhãn đã làm sạch (`image_only`).
  - `E2` (Bản): QLoRA `Qwen2.5-VL-3B` + **OCR (`ocr_cache_all.json`) & Page-Context Grounding** + Balanced Decoding.
  - `E3` (Bản): So sánh backbone nhỏ gọn **`Qwen2-VL-2B`** + **`HistoricalFactualityVerifier`**.
  - `E4` (Sang + Tài): Tích hợp Multi-Level Historical TTS & Web Demo WCAG AAA.

---

## SLIDE 7 — Bộ Dữ Liệu Thật & Chiến Lược Book-Level Split *(Đạt)*
- **Hình chèn:** `reports/charts/dat_dataset_split_and_books.png`
- **Quy mô thực tế (`data/manifest.jsonl` — 14 cuốn, 1.417 trang JSONL, 1.629 ảnh PNG khớp 100%):**
  - **10 cuốn *Lịch sử Việt Nam bằng tranh* (`Picture Book`):** `1.131` hình (`22,6%` có chữ OCR).
  - **4 cuốn *SGK Lịch sử & Địa lí 6–9* (`SGK`):** `498` hình (`52,2%` có chữ OCR).
  - **Caption rất dài:** TB **`341,9` từ** (trung vị **`344` từ**, min 55, max **6.416**) → *Vietnamese Dense Captioning*.
- **Book-Level Split nghiêm ngặt (`seed=42`, `0` rò rỉ sách):**
  - **Train (10 cuốn — `1.183` hình, `72,6%`):** 8 Picture Book + SGK 6, 8 (`349` có OCR).
  - **Val (2 cuốn — `210` hình, `12,9%`):** *Lý Thường Kiệt* + SGK 7 (`73` có OCR).
  - **Test (2 cuốn — `236` hình, `14,5%`):** *Hai Bà Trưng* (96) + SGK 9 (140) (`94` có OCR).

---

## SLIDE 8 — Kiểm Định Chất Lượng Nhãn Gốc & Tập Gold Test 60 Mẫu *(Đạt)*
- **Hình chèn:** `reports/charts/dat_caption_length_and_defects.png`
- **4 lỗi hệ thống phát hiện trong nhãn tổng hợp gốc (`1.629` mẫu):**
  1. **Lặp vô tận (`Degenerate`):** **4 mẫu `figure_detail`** dài **3.304–6.416 từ** (`max rep-4g = 0,98`) → lọc bỏ giúp kéo `max rep-4g` xuống `0,38`, độ dài sạch TB `311,6` từ.
  2. **Nhiễu Markdown (`**`, `*`, `#`, bullet):** **`1.507/1.629` (`92,51%`)** gây rác khi đọc TTS.
  3. **Lời mở đầu kiểu AI:** **`1.086/1.629` (`66,67%`)** (*"Dưới đây là..."*).
  4. **Ảo giác lịch sử / sai nội dung:** **22 mẫu** bị gắn cờ tự động; khi kiểm định trực quan toàn bộ **60/60 mẫu Gold** (Đạt 15 + Bản 15 + Sang 15 + Tài 15) còn phát hiện thêm nhiều lỗi cực nặng (VD: lược đồ *Việt Bắc 1947* bị bịa thành *"chiến dịch Bình Lộc 1950 của Việt Minh và Liên Xô"*, *Quốc huy Việt Nam* bị gọi bông lúa thành *"cây tre"*, ảnh Cách mạng tháng Tám tại Nhà hát Lớn Hà Nội bị ghi *"độc lập Pakistan 1947"*, chữ Hán tranh *Hai Bà Trưng* bị dịch ngược thành *"đầu hàng nhà Hán"*).
- **Tập chuẩn `data/gold_test_subset.jsonl`:** 60 mẫu phân tầng (`30 PB + 30 SGK`), đã hoàn tất kiểm định trực quan **`60/60` mẫu** (mỗi thành viên 15 mẫu).

---

## SLIDE 9 — `QualityGatePlugin` & Kết Quả Đối Chứng `B0 → B1 → E1` *(Đạt)*
- **Hình chèn:** `reports/charts/dat_quality_gate_benchmark.png` & `reports/charts/dat_b1_e1_loss.png`
- **`QualityGatePlugin` (`PIL + NumPy`, thuần CPU — hiệu chỉnh trên 1.629 ảnh thật):**
  - **Clean False Reject Rate (`N=1.629`):** **`0,0%` (`0/1.629`)** · kích hoạt Adaptive cho `5,46%` ảnh nhẹ.
  - **Hard-Defect Detection (`N=600` lỗi nặng thuộc 6 nhóm vs `1.629` sạch):** **Precision = Recall = F1 = `100,0%`**.
  - **Độ trễ thuần CPU:** trung vị **`p50 = 28,24 ms/ảnh`** (`mean 30,53 ms`, đạt chuẩn `< 30 ms`).
- **Kết quả thực nghiệm đối chứng `B1` vs `E1` (Colab GPU, 296 steps / ~91 phút, cùng `Qwen2.5-VL-3B`, chỉ đổi Raw vs Cleaned):**
  - **Làm sạch dữ liệu (`B1 → E1`) tăng ĐỒNG LOẠT mọi độ đo:** ROUGE-L `26,98 → 28,04` (**+1,06**), BLEU-4 `14,99 → 16,79` (**+1,80**), CIDEr-D `0,823 → 0,943` (**+0,120**), BERTScore `88,07 → 88,30`, Entity F1 `46,24 → 48,98` (**+2,74**), giảm 12,3% lặp từ (`0,57% → 0,50%`) và nhanh hơn 7,6% (`51,0s → 47,1s`).
  - **Phát hiện Loss-Metric Divergence:** `val_loss` của `B1` (`0,8132`) trông thấp hơn `E1` (`0,8742`) chỉ vì tập Val thô có 3 mẫu lặp vô tận & Markdown thừa có entropy thấp giả tạo!

---

## SLIDE 10 — Phương Pháp Cốt Lõi `E2`: OCR & Context Grounded VLM + Decoding *(Bản)*
- **Prompt Grounding 3 tầng (`modules/ban/data_utils.py`):**
  - Kết hợp: **Ảnh hình minh họa** + **`ocr_text` đúng thứ tự đọc** từ `outputs/ocr_cache_all.json` (Sang) + **Metadata sách (`Title`, `Type`) & trích đoạn `text_in_image` (≤ 320 ký tự)** kèm luật chống suy diễn thời kỳ.
- **Huấn luyện QLoRA 4-bit trên Tesla T4 16GB (`train_vlm_qlora.py`):**
  - `Qwen2.5-VL-3B-Instruct`, `r=16, α=32`, Cosine LR warmup (6%), Gradient Checkpointing, **Assistant-Only Label Masking** (chỉ tính loss trên câu trả lời tiếng Việt), chọn **Best-Val Checkpoint** (`train_loss ≈ 0,61–0,68`).
- **Decoding Ablation công bằng trên cùng 60 ảnh *Hai Bà Trưng*:**

| Chiến lược giải mã (`E2`, `N=60`) | ROUGE-L | BLEU-4 | Ent. F1 | OCR Rec | Rep-4g ↓ | p50 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy` (không phạt lặp) | 32,07 | 23,04 | 66,68 | 70,89 | **14,19%** | 68,0 |
| **`Balanced` (`pen=1.15, ng=4`)** | 27,85 | 17,40 | 46,57 | 45,09 | **0,42% (-97%)** | **59,1 (-13%)** |

- **Phát hiện thuật toán quan trọng & Giải pháp `Prompt-Exempt Decoding` (`caption_plugin.py`):**
  - `Balanced` giảm **97% lặp từ**, nhưng `NoRepeatNGramLogitsProcessor(4)` mặc định của Hugging Face kiểm tra cả `input_ids` đầu vào → **vô tình chặn `E2` copy cụm 4-gram từ chính `ocr_text` trong prompt**!
  - **Đã cài đặt & kiểm thử (`16/16 PASS`):** custom `GeneratedOnlyNoRepeatNGramLogitsProcessor` + `GeneratedOnlyRepetitionPenaltyLogitsProcessor` (`--decoding-preset prompt_exempt`) chỉ phạt lặp trên `input_ids[:, prompt_len:]`, miễn trừ hoàn toàn token OCR trong prompt.

---

## SLIDE 11 — Cải Tiến `E3`: So Sánh 2 Backbone VLM & `HistoricalFactualityVerifier` *(Bản)*
- **Hình chèn:** `reports/charts/ban_training_loss.png`
- **So sánh 2 backbone native `transformers` QLoRA 4-bit (`N=236` ảnh Test):**
  - **`E2` (`Qwen2.5-VL-3B-Instruct`):** Dẫn đầu chất lượng ngôn ngữ chi tiết & bám chữ OCR (**ROUGE-L `27,00`**, **BLEU-4 `16,57`**, **CIDEr-D `0,895`**, **BERTScore `88,14`**, **OCR Recall `55,15%`** — riêng SGK `57,85%`).
  - **`E3` (`Qwen2-VL-2B-Instruct`):** Val loss hội tụ mượt từ `1,2238 → 1,0520` (296 steps, adapter chỉ `72 MB`), **suy luận nhanh gấp 2,05 lần** (`p50 28,0s` vs `57,4s`), tỷ lệ lặp thấp nhất (**`0,35%`**) và **Entity F1 `47,63%`** (riêng *Picture Book* `62,08%`).
- **Bộ lọc Ảo giác & Độ Tin Cậy (`HistoricalFactualityVerifier`):**
  - Kết hợp `exp(avg_logprob)` + `4-gram repetition guard` + `OCR/Year consistency` + **Anachronism Detector**.
  - Tỷ lệ `is_uncertain` giảm **6,6 lần** từ `84,3%` (`B0`) → **`12,7%`** (`E2`) và **bắt trúng `4/5` ca lỗi nặng nhất** của `E3` (pha chữ Trung Quốc trên bản đồ, áp phích chữ Nga Cyrillic).

---

## SLIDE 12 — Bảng Ablation 5 Nhánh Hoàn Chỉnh (`B0→B1→E1→E2→E3`) & Error Analysis *(Bản)*
- **Hình chèn:** `reports/charts/unified_team_ablation.png` & `reports/charts/ban_book_vs_sgk_breakdown.png`
- **Kết quả đầy đủ cả 4 Track trên toàn tập Test (`N=236`) và Tập Gold Xác Minh Tay (`N=60`: đủ 4 thành viên × 15 mẫu):**

| Thực nghiệm | ROUGE-L (236) | BLEU-4 (236) | METEOR (236) | CIDEr-D (236) | BERTScore (236) | METEOR (Gold-60) | Ent. F1 (Gold-60) | OCR Rec (Gold-60) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Qwen2.5-VL-3B | 14,12 | 4,11 | 17,43 | 0,256 | 84,02 | 19,11 | 28,33 | 53,77 |
| `B0` Qwen2-VL-2B (Tài) | 14,69 | 3,27 | 16,54 | 0,189 | 84,72 | 19,38 | 34,34 | 64,77 |
| `B1` Raw QLoRA (Đạt) | 26,98 | 14,99 | 35,20 | 0,823 | 88,07 | 33,95 | 44,83 | **74,16** |
| **`E1` Cleaned QLoRA (Đạt)** | **28,04** | **16,79** | 36,93 | **0,943** | **88,30** | **34,83** | **47,35** | 72,51 |
| **`E2` Grounded 3B (Bản)** | 27,00 | 16,57 | **37,00** | 0,895 | 88,14 | 33,59 | 45,88 | 64,67 |
| `E3` Grounded 2B (Bản) | 23,23 | 9,36 | 27,74 | 0,384 | 87,50 | 27,71 | 41,97 | 53,36 |
| **`E4-Selective` (OCR-Gated)** | 27,55 | 16,12 | 36,65 | 0,861 | — | 33,70 | 45,82 | 64,67 |

- **Cải tiến `E4-Selective` & Kiểm định Bootstrap (`B=1.000`, `reports/ablation_significance_and_selective.md`):**
  - Định tuyến theo cổng `has_text` của Sang (`142` ảnh thuần hình → `E1`, `94` ảnh có chữ → `E2`) giúp tăng có ý nghĩa thống kê ROUGE-L so với `E2` (`+0,54`, `p=0,038*`) và đạt đỉnh **Gemini Judge `2,60/5`** (Visual `2,84`, Factuality `2,86`).
  - Paired Bootstrap xác nhận các bước nhảy `B0→B1` (`p<0,001`), `B1→E1` (**`+1,06` R-L `p=0,004**`**, **`+1,73` MET `p<0,001**`**) và `B0→E4-Sel` (`+13,42` R-L, `+0,99` Judge, `p<0,001**`) đều có ý nghĩa thống kê cao.

---

## SLIDE 13 — Module OCR Chuyên Biệt Cho Sách Lịch Sử Việt Nam *(Sang)*
- **Thực tế từ toàn bộ `1.629` hình:** `31,7%` tổng số hình (`516/1.629`) và **`52,2%` hình SGK (`260/498`)** chứa chữ tiếng Việt cốt lõi (mốc năm, tên nhân vật, chú thích bản đồ/biểu đồ).
- **Kiến trúc 3 tầng `OCRSafetyPlugin`:**
  1. **Watermark Suppression:** Xóa watermark nền xám nhạt (`luma ≥ 224`) trên trang SGK mà giữ nguyên chữ màu/tối.
  2. **Hybrid OCR (`RapidOCR PP-OCRv6 det-only` + `VietOCR vgg_seq2seq` batch GPU):** Tách biệt khâu định vị vùng chữ nhẹ với khâu nhận diện chuẩn dấu tiếng Việt.
  3. **Recursive XY-Cut + Soft-Wrap Merge:** Tự tách thẻ/cột trên dòng thời gian & sơ đồ khái niệm mà không làm rối bảng số liệu biểu đồ.
- **Kho `outputs/ocr_cache_all.json`:** Chạy xong **`1.629/1.629` ảnh (`0` lỗi)** trong 9,42 phút (**p50 `274,0 ms`/ảnh** trên T4 GPU), cấp thẳng cho `E2`/`E3`.

---

## SLIDE 14 — Thực Nghiệm OCR (55 Hình Thật) & Adaptive Preprocessing *(Sang)*
- **Hình chèn:** `reports/charts/ocr_ablation_4way.png` & `reports/charts/ocr_robustness_blind.png`
- **Ablation 4 nhánh OCR trên 55 hình thật đủ 14/14 cuốn (Tesla T4 GPU):**

| Cấu hình OCR | Token F1 (VI) ↑ | CER ↓ | Word Acc ↑ | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (raw) | 67,08% | 0,3412 | 53,81% | 279,7 |
| Exp B: EasyOCR Improved (Adaptive) | 73,86% | 0,2408 | 60,59% | 671,5 |
| Exp C: RapidOCR PP-OCRv6 (Adaptive) | 49,23% | 0,2404 | 39,55% | 571,5 |
| **Exp D: RapidOCR + VietOCR (Adaptive + XY-Cut)** | **92,12%** | **0,1493 (-56,2%)** | **78,96%** | 613,1 |

- **Adaptive Preprocessing (`< 5 ms`) thắng Fixed trên `5/5` điều kiện chụp ảnh người khiếm thị:**
  - Triệt tiêu tụt điểm trên ảnh sạch (`-0,33%` so với `-2,20%` của Fixed) và rung tay (`-0,12%`), đồng thời **tăng mạnh ở ảnh nghiêng `+8°` (`+15,76%`) và ảnh khó kết hợp (`+15,91%`)**.

---

## SLIDE 15 — Giọng Đọc Trợ Năng 3 Mức Độ (`TTSPlugin`) & Phân Tích Lỗi OCR *(Sang)*
- **Hình chèn:** `reports/charts/history_ocr_by_category.png`
- **Đánh giá `TTSPlugin` trực tiếp trên `236` đầu ra thật của `E2` (`reports/sang_tts_e2_eval.md`):**
  - Làm sạch Markdown & AI preamble: **`236/236` (`100,0%`)** · Tuân thủ giới hạn từ 3 mức nghe: **`236/236` (`100,0%`)** (*concise* TB `24,1w`, *medium* TB `61,9w`, *detailed* TB `174,6w`).
  - Chuẩn hóa thuật ngữ lịch sử (`TCN` → *"trước Công nguyên"*, `TK XIX` → *"thế kỉ 19"*, số La Mã) + gắn câu cảnh báo an toàn cho đúng **`30/30`** ca `is_uncertain=True` từ `E2`.
  - CPU formatting `p50 = 2,88 ms` · In-memory **LRU Cache hit `p50 = 1,385 ms`** (`n=100`).
- **Error Analysis OCR theo 6 loại hình (`N=55`):**
  - Rất cao ở *Sơ đồ khái niệm* (**`98,57%` F1**), *Sơ đồ tổ chức* (**`98,33%`**), *Dòng thời gian* (**`96,22%`**), *Bìa sách* (**`91,98%`**, `CER 0,0226`).
  - Khó nhất: *Biểu đồ* (`83,07%`) và *Bản đồ lịch sử* (`80,23%` F1, `56,19%` WAcc) do tên sông uốn cong/xoay chéo.

---

## SLIDE 16 — Đánh Giá Chuyên Sâu: Historical Entity F1 & Gemini LLM-as-a-Judge *(Tài)*
- **Hình chèn:** `reports/charts/tai_judge_entity_comparison.png`
- **Đánh giá toàn bộ `236` ảnh Test (`Entity F1` / `Year F1` / `Hallucination Rate`) & `N=50` mẫu phân tầng chấm đồng bộ cả 6 mô hình bởi `gemini-3.5-flash-lite` (thang 1–5):**

| Thực nghiệm | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) | Factuality (1–5) | Clarity (1–5) | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Qwen2.5-VL-3B | 23,14% | 80,47% | 51,90% | 1,60 | 1,76 | 1,48 | **1,61** |
| `B0` Qwen2-VL-2B (Tài) | 47,78% | 79,70% | 22,42% | 1,58 | 1,78 | **2,22** | **1,86** |
| `B1` Raw QLoRA (Đạt) | 49,54% | **86,74%** | 23,53% | 2,54 | 2,76 | 2,02 | **2,44** |
| `E1` Cleaned QLoRA (Đạt) | **51,13%** | 86,52% | 19,18% | 2,70 | 2,78 | 2,16 | **2,55** |
| **`E2` Qwen2.5-VL-3B Grounded** | 48,68% | 83,97% | 21,38% | **2,82** | **2,86** | 2,02 | **2,57** |
| `E3` Qwen2-VL-2B Grounded | 51,07% | 85,17% | **14,41%** | 2,54 | 2,72 | 2,18 | **2,48** |
| **`E4-Selective` (OCR-Gated: E1+E2)** | — | — | 20,32% *(N=50)* | **2,84** | **2,86** | 2,10 | **2,60** |

- **Insight quan trọng:** Điểm Judge tăng đơn điệu rõ rệt theo đúng thang Ablation (**`1,61 → 2,44 → 2,55 → 2,57 → 2,60`**): `E1` thắng trên ảnh không chữ (`2,61`), `E2` thắng trên ảnh có chữ (`2,59`), nên `E4-Selective` kết hợp cổng OCR đạt đỉnh **`2,60/5`** (`+0,99` so với `B0`, `p < 0,001**`)! Điểm *Clarity* (2,02–2,18) khẳng định vai trò thiết yếu của `TTSPlugin`.

---

## SLIDE 17 — Tích Hợp FastAPI & Web Demo Trợ Năng WCAG AAA *(Tài)*
- **FastAPI Orchestrator (`modules/tai/app/main.py` + `registry.py`):**
  - Chuyển đổi linh hoạt `USE_REAL_PLUGINS=false|true` + chế độ cloud Gemini Vision API cho máy không có GPU; cơ chế **Short-Circuit QualityGate** cảnh báo chụp lại khi ảnh mờ/tối.
- **Giao diện Web Demo trợ năng (`modules/tai/app/static/`):**
  - Thiết kế 3 bước tối giản, chế độ Tương phản cao WCAG AAA (`C`), tương thích Screen Reader (`aria-live="polite"`), phím tắt đơn (`U`, `D`, `P`, `S`, `R`, `1/2/3`, `C`, `?`).
  - Tách riêng **Mô tả ảnh** và **Đọc mô tả**, chọn 3 mức độ nghe & tốc độ `0.8x–1.5x`, hiển thị minh bạch độ trễ từng tầng.

---

## SLIDE 18 — Hiệu Năng End-to-End & Demo Trực Tiếp *(Tài)*
- **Hình chèn:** `reports/charts/tai_e2e_latency.png`
- **Độ trễ thực tế (`modules/tai/benchmark_e2e.py`, live cloud demo, 3 lần chạy/chế độ sau warm-up):**

| Mức độ nghe | QualityGate p50 | OCR + VLM p50 | TTS p50 | Tổng E2E p50 | Tổng E2E p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ngắn gọn (≤ 38w)** | 5,68 ms | 2.177,1 ms | 4,39 ms | **2,19 s** | 5,73 s |
| **Trung bình (≤ 90w)** | 5,90 ms | 3.722,9 ms | 4,73 ms | **3,73 s** | 3,75 s |
| **Chi tiết (≤ 220w)** | 5,81 ms | 1.873,0 ms | 4,43 ms | **1,88 s** | 5,83 s |

- **Phân tích:** `QualityGate` (~5,8 ms) và `TTS` (~4,5 ms) chiếm `< 0,5%` tổng thời gian; **> 99% độ trễ nằm ở bước giải mã VLM**. Tổng thời gian phản hồi ~2–4 giây đảm bảo trải nghiệm mượt khi demo.

---

## SLIDE 19 — Hướng Phát Triển Có Cơ Sở Từ Thực Nghiệm *(Tài + Cả nhóm)*
1. **Tái suy luận GPU với `prompt_exempt` Decoding & OCR-Only Grounding:** Chạy lại lượt suy luận `E2` bằng custom `GeneratedOnly` LogitsProcessor đã cài đặt trong `caption_plugin.py` kết hợp chỉ đưa `ocr_text` (bỏ đoạn `text_in_image` nhiễu) để tối đa hóa cả OCR Recall lẫn ROUGE-L.
2. **Curved-Text OCR cho Bản đồ Lịch sử:** Bổ sung bộ nắn chữ uốn cong dọc tên sông/địa danh để kéo Word Accuracy bản đồ (`56,2%`) tiệm cận sơ đồ (`88–92%`).
3. **Tối ưu tốc độ thời gian thực:** Triển khai serving `vLLM` / `AWQ` + **Streaming TTS** phát câu đầu tiên trong `< 1,5 giây` cho mô hình local `E1`/`E2`/`E3`.
4. **Historical RAG & Voice VQA:** Kết nối cơ sở tri thức SGK Lịch sử Việt Nam để kiểm chứng chéo niên đại, mở rộng sang hỏi đáp tương tác bằng giọng nói và thử nghiệm thực địa cùng học sinh khiếm thị.

---

## SLIDE 20 — Tài Liệu Tham Khảo *(Tài)*
1. *Tài liệu tham khảo gốc (cột Notes):* `[Điền tên & URL paper gốc cột Notes của lớp]`
2. Gurari, D., Zhao, Y., Zhang, M., & Bhattacharya, N. (2020). *Captioning Images Taken by People Who Are Blind (VizWiz-Captions)*. ECCV 2020.
3. Bai, S., et al. (2025). *Qwen2.5-VL Technical Report* (arXiv:2502.13923) & Wang, P., et al. (2024). *Qwen2-VL*.
4. Hu, E., et al. (2022) & Dettmers, T., et al. (2023). *LoRA* (ICLR) & *QLoRA* (NeurIPS).
5. Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). *CIDEr: Consensus-based Image Description Evaluation*. CVPR 2015.
6. Zhang, T., et al. (2020). *BERTScore: Evaluating Text Generation with BERT*. ICLR 2020.
7. Bộ Giáo dục và Đào tạo (2022–2024). *SGK Lịch sử và Địa lí 6–9 (Kết nối tri thức)* & NXB Trẻ (*Lịch sử Việt Nam bằng tranh*).
8. **Mã nguồn & Dữ liệu nhóm:** `https://github.com/24122050S/NLP-Final-Exam-Talking-pictures-for-the-Blind`
