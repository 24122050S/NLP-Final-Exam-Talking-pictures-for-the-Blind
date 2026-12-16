# Slide Seminar — Phần Của Bản (Track B: Slide 4–6 & Slide 10–12)

> **Bám sát phân công tại [TEAM_ROLES.md](../TEAM_ROLES.md) — ĐÃ CẬP NHẬT 100% SỐ LIỆU THẬT TỪ KAGGLE T4 GPU (`N=236` Test Split, `0` rò rỉ sách):**
> - **Slide 4–6:** Tài liệu tham khảo gốc (cột *Notes*) & Các hướng tiếp cận liên quan (*Related Work*).
> - **Slide 10–12:** Phương pháp đề xuất (`E2`: OCR & Page-Context Grounded `Qwen2.5-VL-3B`, `E3`: Backbone Comparison `Qwen2-VL-2B` & `HistoricalFactualityVerifier`), Kết quả định lượng thật (kèm GPU `BERTScore` & Decoding Ablation 60 mẫu) và Error Analysis Trước–Sau.

---

## SLIDE 4 — Các Hướng Tiếp Cận Liên Quan (Related Work)

### Tiêu đề slide
**Từ Captioning Ảnh Đời Sống Đến Mô Tả Sách & Học Liệu Cho Người Khiếm Thị**

### Bảng so sánh 3 hướng tiếp cận tiêu biểu
| Hướng tiếp cận | Đại diện tiêu biểu | Ưu điểm | Hạn chế khi áp dụng cho sách Lịch sử VN |
| :--- | :--- | :--- | :--- |
| **1. General / Blind Scene Captioning** | VizWiz-Captions (Gurari et al., ECCV 2020), `BLIP` / `ViT-GPT2` | Nhẹ, chuẩn hóa tốt cho câu ngắn 10–20 từ tiếng Anh | Không hỗ trợ văn bản dài tiếng Việt (~342 từ) và bỏ sót chữ trên sơ đồ/bản đồ |
| **2. OCR-Augmented Captioning** | TextCaps / Multi-Modal Captioning for Visually Impaired (2021) | Tích hợp token OCR giúp đọc chính xác nhãn/biển báo | Chưa xử lý dấu tiếng Việt phức tạp, watermark SGK và thứ tự đọc nhiều cột |
| **3. General-Purpose VLMs** | `Qwen2.5-VL-3B`, `Qwen2-VL-2B`, `InternVL2.5` | Hiểu ngữ cảnh dài, hỗ trợ tiếng Việt tốt, tinh chỉnh nhẹ với QLoRA 4-bit | Zero-shot bịa ảnh thành bản đồ (`84,3%` uncertain), dễ **ảo giác lịch sử** và lặp từ khi thiếu neo OCR + lọc độ tin cậy |

### Ghi chú thuyết trình (~45 giây)
> *"Các nghiên cứu trước như VizWiz-Captions tập trung vào ảnh đời sống tiếng Anh với câu mô tả ngắn, còn hướng OCR-augmented captioning chưa giải quyết dấu tiếng Việt và bố cục sơ đồ nhiều cột. Thử nghiệm Zero-shot B0 của nhóm cũng cho thấy VLM gốc dù đa ngôn ngữ nhưng mắc tới 84,3% ca không chắc chắn và thường xuyên bịa ảnh nông nghiệp thành bản đồ Việt Nam."*

---

## SLIDE 5 — Đối Chiếu Với Tài Liệu Tham Khảo Gốc (Cột Notes)

### Tiêu đề slide
**Kế Thừa Từ Tài Liệu Tham Khảo & 3 Điểm Mới Của Nhóm**

- **Tài liệu tham khảo nền:** VizWiz-Captions (Gurari et al., 2020), Multi-Modal OCR Image Captioning for the Visually Impaired (2021), Quality-Agnostic Image Captioning (2023) *(+ URL cột Notes của đề tài)*.
- **Những thay đổi có cơ sở của nhóm:**
  1. **Dữ liệu Tiếng Việt chuyên biệt (Điểm cộng PDF):** 14 cuốn *Lịch sử Việt Nam bằng tranh* & *SGK Lịch sử – Địa lí 6–9* (**1.629 hình minh họa**, caption trung bình **342 từ**), chia **Book-Level Split** (`1.183` train / `210` val / `236` test, `0` rò rỉ sách).
  2. **Kiểm định & làm sạch dữ liệu:** Lọc 4 mẫu lặp vô tận (>1.000 từ), xóa 100% Markdown/preamble thừa, khắc phục ảo giác lịch sử (VD: bìa *Hai Bà Trưng*).
  3. **Pipeline nối tầng OCR → Grounded QLoRA VLM → Factuality Filter → Multi-Level TTS:** Nối trực tiếp `outputs/ocr_cache_all.json` (Track C) vào VLM (Track B) thay vì chạy rời rạc.

---

## SLIDE 6 — Kiến Trúc Tổng Thể Pipeline 4 Module Độc Lập

### Tiêu đề slide
**Pipeline Trợ Năng End-to-End Cho Sách Lịch Sử Việt Nam**

*(Chèn sơ đồ Mermaid từ `ROADMAP.md` Mục 1.2)*
- **Đầu vào:** Hình minh họa cắt từ sách (`figure_pageX_Y.png`) + Ngữ cảnh trang (`metadata`, `text_in_image`).
- **4 Plugin giao tiếp qua `shared/interfaces.py`:**
  1. `QualityGatePlugin` (Đạt) → Kiểm tra ảnh mờ/tối/độ phân giải.
  2. `OCRSafetyPlugin` (Sang) → `RapidOCR + VietOCR + Adaptive + XY-Cut` → `ocr_text` (`92,12%` Token F1).
  3. **`CaptionPlugin` (Bản)** → **OCR & Page-Context Grounded VLM (`E2`/`E3`) + `HistoricalFactualityVerifier`**.
  4. `TTSPlugin` (Sang) → Làm sạch + chuẩn hóa thuật ngữ lịch sử + 3 mức nghe (`Edge-TTS`).

---

## SLIDE 10 — Phương Pháp Cốt Lõi `E2`: OCR & Page-Context Grounded VLM

### Tiêu đề slide
**Exp E2: Neo Ngữ Cảnh OCR + Trang Sách & Tinh Chỉnh Giải Mã (QLoRA 4-bit)**

- **Tại sao cần Grounding?**
  - `31,7%` tổng số hình (`516/1.629`) và `52,2%` hình SGK chứa chữ lịch sử cốt lõi (mốc năm, tên nhân vật, số liệu biểu đồ).
  - Không có Grounding (`B0`), `Qwen2.5-VL-3B` chỉ đạt **14,12 ROUGE-L**, **4,11 BLEU-4**, **27,66 Entity F1** và hay mở đầu bằng *"Xin lỗi vì đã gây hiểu lầm trước đó..."*.
- **Thiết kế `E2` (`modules/ban/train_vlm_qlora.py` & `data_utils.py`):**
  1. **Prompt Grounding 3 tầng:** Ảnh hình minh họa + `ocr_text` sạch từ `outputs/ocr_cache_all.json` (Sang) + Metadata sách (`Title`, `Type`) & trích đoạn `text_in_image` (≤ 320 ký tự).
  2. **Huấn luyện QLoRA 4-bit (vừa Kaggle/Colab T4 16GB):** `Qwen2.5-VL-3B-Instruct`, `r=16, alpha=32`, Cosine LR warmup, **Assistant-Only Label Masking**, chọn Best-Val Checkpoint (`train_loss` giảm về `0,61–0,68`).
  3. **Decoding Control (`Balanced` vs `Greedy` trên cùng 60 ảnh *Hai Bà Trưng*):**
     - `Greedy` không phạt lặp làm **tỷ lệ lặp 4-gram vọt lên `14,19%`** (nghe TTS bị lặp câu nặng!).
     - `Balanced` (`repetition_penalty=1.15`, `no_repeat_ngram_size=4`) **giảm `97,0%` lặp từ (`14,19% → 0,42%`)** và tăng tốc **13%** (`67,95s → 59,05s`).

---

## SLIDE 11 — Cải Tiến `E3`: So Sánh 2 Backbone VLM & `HistoricalFactualityVerifier`

### Tiêu đề slide
**Exp E3: So Sánh `Qwen2.5-VL-3B` vs `Qwen2-VL-2B` & Bộ Lọc Ảo Giác Lịch Sử**

- **So sánh 2 kiến trúc VLM native `transformers` (QLoRA 4-bit, `N=236` ảnh Test):**
  - **`Qwen2.5-VL-3B-Instruct` (`E2`):** Vượt trội về chất lượng mô tả chi tiết & bám chữ OCR (**ROUGE-L `27,00`**, **BLEU-4 `16,57`**, **CIDEr-D `0,895`**, **BERTScore `88,14`**, **OCR Recall `55,15%`** — riêng SGK `57,85%`).
  - **`Qwen2-VL-2B-Instruct` (`E3`):** Val loss hội tụ mượt từ `1,2238 → 1,0520` (296 steps, checkpoint chỉ `72 MB`), **suy luận nhanh gấp 2,05 lần** (`p50 28,0s` vs `57,4s`), tỷ lệ lặp thấp nhất (**`0,35%`**) và đạt **Entity F1 `47,63%`** (riêng *Picture Book* `62,08%`).
- **Bộ lọc Ảo giác & Độ Tin Cậy (`modules/ban/factuality_filter.py`):**
  - Kết hợp 4 tín hiệu: `exp(avg_logprob)`, `4-gram repetition guard`, `OCR/Year consistency`, và **Anachronism Detector** (bắt lỗi thật ở bìa *Hai Bà Trưng* `conf=0,3646 → is_uncertain=True`).
  - Tỷ lệ cảnh báo `is_uncertain` giảm mạnh từ **`84,3%` (`B0`) → `12,7%` (`E2`)** và **bắt trúng `4/5` ca lỗi nặng nhất** (code-switching tiếng Trung trên bản đồ, chữ Nga Cyrillic trên áp phích).

---

## SLIDE 12 — Kết Quả Tổng Hợp (`evaluator.py`) & Phân Tích Lỗi Trước–Sau

### Tiêu đề slide
**Bảng Kết Quả Ablation Thật (`N=236`, Tesla T4) & Phân Tích Lỗi Định Tính**

### Hình minh họa chèn vào slide
- **Bên trái:** `reports/charts/ban_ablation_metrics.png` *(hoặc `reports/charts/ban_training_loss.png`)*
- **Bên phải:** `reports/charts/ban_book_vs_sgk_breakdown.png`

### Bảng số liệu tổng hợp (`Test Split = 236` hình, *Hai Bà Trưng* + *SGK LS&ĐL 9*)
| Thực nghiệm | ROUGE-L ↑ | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ | BERTScore ↑ | Entity F1 ↑ | OCR Rec ↑ | Rep-4g ↓ | p50 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: Zero-Shot `Qwen2.5-VL-3B` | 14,12 | 4,11 | 17,43 | 0,256 | 84,02 | 27,66 | 47,90 | 0,47% | 22,4 |
| **`E2`: `Qwen2.5-VL-3B` Grounded** | **27,00** | **16,57** | **37,00** | **0,895** | **88,14** | 43,53 | **55,15** | 0,41% | 57,4 |
| `E3`: `Qwen2-VL-2B` Grounded | 23,23 | 9,36 | 27,74 | 0,384 | 87,50 | **47,63** | 42,51 | **0,35%** | **28,0** |

### Error Analysis nổi bật (`reports/ban_error_analysis.md`)
- **Sửa triệt để ảo giác ảnh của `B0`:** Trên ảnh cánh đồng lúa + máy gặt (`figure_page99_1`), `B0` bịa thành *"bản đồ Việt Nam có Hà Nội, HCMC"* (`RL 0,058`); sau QLoRA mô tả chính xác cánh đồng lúa chín & máy gặt (`RL 0,294`). Trên tranh *Hai Bà Trưng* (`figure_page28_0`), loại bỏ hoàn toàn nhận định sai *"phong cách Trung Quốc"*.
- **Điểm yếu còn lại & Hướng phát triển:** (1) `Qwen2-VL-2B` thỉnh thoảng pha ký tự Trung Quốc (`"cấp層"`, `"背景..."`) trên bản đồ nhiễu — đã được `FactualityFilter` chặn (`Uncertain=True`); (2) `no_repeat_ngram_size=4` đôi lúc cản lặp lại tên riêng nhiều từ (như *"Lịch sử Việt Nam bằng tranh"*) → đề xuất **Entity-Exempt Repetition Penalty**.
