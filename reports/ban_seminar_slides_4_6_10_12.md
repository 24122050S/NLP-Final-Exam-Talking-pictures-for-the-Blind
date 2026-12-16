# Slide Seminar — Phần Của Bản (Track B: Slide 4–6 & Slide 10–12)

> **Bám sát phân công tại [TEAM_ROLES.md](../TEAM_ROLES.md):**
> - **Slide 4–6:** Tài liệu tham khảo gốc (cột *Notes*) & Các hướng tiếp cận liên quan (*Related Work*).
> - **Slide 10–12:** Phương pháp đề xuất (`E2`: OCR & Page-Context Grounded VLM, `E3`: Backbone Comparison & Factuality Filter), Bộ chấm chuẩn `evaluator.py` & Kế hoạch Error Analysis.

---

## SLIDE 4 — Các Hướng Tiếp Cận Liên Quan (Related Work)

### Tiêu đề slide
**Từ Captioning Ảnh Đời Sống Đến Mô Tả Sách & Học Liệu Cho Người Khiếm Thị**

### Bảng so sánh 3 hướng tiếp cận tiêu biểu
| Hướng tiếp cận | Đại diện tiêu biểu | Ưu điểm | Hạn chế khi áp dụng cho sách Lịch sử VN |
| :--- | :--- | :--- | :--- |
| **1. General / Blind Scene Captioning** | VizWiz-Captions (Gurari et al., ECCV 2020), `BLIP` / `ViT-GPT2` | Nhẹ, chuẩn hóa tốt cho câu ngắn 10–20 từ tiếng Anh | Không hỗ trợ văn bản dài tiếng Việt (~342 từ) và bỏ sót chữ trên sơ đồ/bản đồ |
| **2. OCR-Augmented Captioning** | TextCaps / Multi-Modal Captioning for Visually Impaired (2021) | Tích hợp token OCR giúp đọc chính xác nhãn/biển báo | Chưa xử lý dấu tiếng Việt phức tạp, watermark SGK và thứ tự đọc nhiều cột |
| **3. General-Purpose VLMs** | `Qwen2.5-VL`, `InternVL2.5`, `Vintern-1B` | Hiểu ngữ cảnh dài, hỗ trợ tiếng Việt tốt, tinh chỉnh nhẹ với QLoRA | Dễ **ảo giác lịch sử** (anachronism) và lặp vô tận khi thiếu neo OCR + kiểm định độ tin cậy |

### Ghi chú thuyết trình (~45 giây)
> *"Các nghiên cứu trước như VizWiz-Captions tập trung vào ảnh đời sống tiếng Anh với câu mô tả ngắn, còn hướng OCR-augmented captioning chưa giải quyết dấu tiếng Việt và bố cục sơ đồ nhiều cột. Trong khi đó, các VLM đa ngôn ngữ hiện đại sinh được đoạn văn tiếng Việt dài nhưng lại dễ ảo giác kiến thức lịch sử nếu không có cơ chế neo ngữ cảnh và lọc độ tin cậy."*

---

## SLIDE 5 — Đối Chiếu Với Tài Liệu Tham Khảo Gốc (Cột Notes)

### Tiêu đề slide
**Kế Thừa Từ Tài Liệu Tham Khảo & Điểm Mới Của Nhóm**

- **Tài liệu tham khảo khởi đầu:** `[Điền tên & URL paper cột Notes]` *(+ các công trình nền về VizWiz-Captions & OCR-Augmented Captioning cho người khiếm thị)*.
- **Những thay đổi có cơ sở của nhóm:**
  1. **Dữ liệu Tiếng Việt chuyên biệt:** Chuyển sang 14 cuốn *Lịch sử Việt Nam bằng tranh* & *SGK Lịch sử – Địa lí 6–9* (**1.629 hình minh họa**, caption trung bình **342 từ**), chia **Book-Level Split** chống rò rỉ dữ liệu.
  2. **Giải quyết lỗ hổng chất lượng dữ liệu:** Phát hiện & làm sạch 4 mẫu lặp vô tận (>1.000 từ), Markdown thừa, và xây cơ chế chống ảo giác lịch sử (VD: bìa *Hai Bà Trưng*).
  3. **Kiến trúc nối tầng OCR → Grounded VLM → Factuality Filter → Multi-Level TTS:** Biến OCR (Track C) thành nguồn neo trực tiếp cho VLM (Track B) thay vì chạy tách rời.

---

## SLIDE 6 — Kiến Trúc Tổng Thể Pipeline 4 Module Độc Lập

### Tiêu đề slide
**Pipeline Trợ Năng End-to-End Cho Sách Lịch Sử Việt Nam**

*(Chèn sơ đồ Mermaid từ `ROADMAP.md` Mục 1.2)*
- **Đầu vào:** Hình minh họa cắt từ sách (`figure_pageX_Y.png`) + Ngữ cảnh trang (`metadata`, `text_in_image`).
- **4 Plugin giao tiếp qua `shared/interfaces.py`:**
  1. `QualityGatePlugin` (Đạt) → Kiểm tra ảnh mờ/tối/độ phân giải.
  2. `OCRSafetyPlugin` (Sang) → `RapidOCR + VietOCR + Adaptive + XY-Cut` → `ocr_text`.
  3. **`CaptionPlugin` (Bản)** → **OCR & Page-Context Grounded VLM (`E2`/`E3`) + `HistoricalFactualityVerifier`**.
  4. `TTSPlugin` (Sang) → Làm sạch + chuẩn hóa thuật ngữ lịch sử + 3 mức nghe (`Edge-TTS`).

---

## SLIDE 10 — Phương Pháp Cốt Lõi `E2`: OCR & Page-Context Grounded VLM

### Tiêu đề slide
**Exp E2: Neo Ngữ Cảnh OCR + Trang Sách & Tinh Chỉnh Giải Mã (QLoRA 4-bit)**

- **Tại sao cần Grounding?**
  - `31,7%` tổng số hình (`516/1.629`) và `52,2%` hình SGK chứa chữ lịch sử cốt lõi (mốc năm, tên nhân vật, số liệu biểu đồ).
  - Nếu chỉ đưa ảnh (`image_only`), VLM thường đoán sai thời kỳ (VD: nhầm *Hai Bà Trưng* với *"kháng chiến chống Pháp"*).
- **Thiết kế `E2` (`modules/ban/train_vlm_qlora.py` & `data_utils.py`):**
  1. **Prompt Grounding 3 tầng:** Ảnh hình minh họa + `ocr_text` sạch từ `outputs/ocr_cache_all.json` (Sang) + Metadata sách (`Title`, `Type`) & trích đoạn `text_in_image` (≤ 320 ký tự).
  2. **Huấn luyện QLoRA 4-bit (vừa T4 16GB):** `r=16, alpha=32`, Cosine LR warmup, **Assistant-Only Label Masking** (chỉ tính Cross-Entropy trên token mô tả tiếng Việt), cắt ngưỡng ảnh động `max_pixels=512×28×28`.
  3. **Decoding Tuning (`infer_vlm.py`):** So sánh `Greedy` vs `Balanced` (`repetition_penalty=1.15`, `no_repeat_ngram_size=4`) vs `Beam (k=3)` để triệt tiêu lỗi lặp câu ở mô tả dài ~300 từ.

---

## SLIDE 11 — Cải Tiến `E3`: So Sánh Backbone & Bộ Lọc Ảo Giác Lịch Sử

### Tiêu đề slide
**Exp E3: So Sánh 2 Backbone VLM Việt & `HistoricalFactualityVerifier`**

- **So sánh 2 kiến trúc VLM native `transformers` phù hợp Colab/Kaggle T4 (16GB):**
  - **`Qwen2.5-VL-3B-Instruct` (`E2`, QLoRA 4-bit):** Thế hệ mới 3B tham số, mạnh về độ phân giải động cho bản đồ, biểu đồ, chữ nhỏ và mô tả dài tiếng Việt.
  - **`Qwen2-VL-2B-Instruct` (`E3`, QLoRA 4-bit):** Backbone nhỏ gọn hơn (~2B tham số) để đánh giá trực tiếp sự đánh đổi giữa **độ chính xác vs. tốc độ suy luận / VRAM** trên cùng dữ liệu & prompt Grounding *(thay cho `Vintern-1B-v3.5` vốn yêu cầu `trust_remote_code` cũ không tương thích `transformers v5`)*.
- **Bộ lọc Ảo giác & Độ Tin Cậy (`modules/ban/factuality_filter.py`):**
  - Kết hợp 4 tín hiệu để tính `confidence ∈ [0, 1]` và gắn cờ `is_uncertain`:
    1. **Token Confidence (`exp(avg_logprob)`)** từ đầu ra `generate()`.
    2. **4-gram Repetition Guard:** Phạt mạnh nếu mô hình rơi vào vòng lặp từ (`rep > 0.30`).
    3. **OCR Token Coverage & Year Consistency:** Kiểm tra mốc năm & từ khóa OCR có xuất hiện trung thực không.
    4. **Vietnamese Historical Anachronism Detector:** Phát hiện mâu thuẫn thời kỳ (VD: *"chống Pháp/Mỹ"* trên sách tiền thuộc địa, *"chữ Hán"* trên bìa Quốc ngữ) → kích hoạt câu nhắc an toàn ở `TTSPlugin`.
  - **Hiệu chỉnh ngưỡng tự động (`calibrate_threshold_on_val`):** Tối ưu F1 phát hiện caption lỗi trên tập `Val`.

---

## SLIDE 12 — Kế Hoạch Đánh Giá (`evaluator.py`) & Phân Tích Lỗi

### Tiêu đề slide
**Hệ Thống Chấm Chuẩn Toàn Nhóm (`evaluator.py`) & Kế Hoạch Error Analysis**

- **Bộ độ đo tự động trên cùng tập Test chia theo đầu sách (236 hình: *Hai Bà Trưng* + *SGK LS&ĐL 9*):**
  - **Độ đo bề mặt & cấu trúc:** `ROUGE-L` (trọng tâm văn bản dài), `BLEU-4`, `METEOR`, `CIDEr-D`.
  - **Độ đo ngữ nghĩa tiếng Việt:** `BERTScore` (`xlm-roberta-base`).
  - **Độ đo trung thực & an toàn:** `Historical Entity F1`, `OCR Token Recall`, `4-gram Repetition Rate`, `Uncertainty Rate`, `Latency p50`.
- **Phân tích đa chiều (Định lượng + Định tính):**
  - Tách bảng điểm theo **`Picture Book`** vs **`SGK`** vs **`Has-OCR-Text`** vs **`Gold Test Subset`** (hiệu đính tay).
  - **Error Analysis tự động (`reports/ban_error_analysis.md`):** Xuất top ví dụ cải thiện mạnh nhất (`Before B0/B1 → After E2/E3`) và top lỗi khó còn lại (bản đồ chữ cong, biểu đồ số nhỏ, trang nhiều khung truyện).
