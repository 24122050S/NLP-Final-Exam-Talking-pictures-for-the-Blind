# 🧩 Phân Công Độc Lập 4 Thành Viên (Zero-Dependency Plugin Architecture): Đạt — Bản — Sang — Tài

> [!IMPORTANT]
> **Nguyên tắc phối hợp bám sát `Dataset/` thật (1.629 hình minh họa sách/SGK Lịch sử Việt Nam) & [LM-code_requirements.pdf](LM-code_requirements.pdf):**
> 1. **Chốt cứng 2 tài nguyên dùng chung:**
>    - `data/manifest.jsonl`: Chia cố định `train/val/test` **theo đầu sách (Book-Level Split, `seed=42`)** trên toàn bộ **1.629 ảnh `figure_detail`**, tránh rò rỉ dữ liệu giữa các trang cùng cuốn sách.
>    - `shared/interfaces.py`: Giữ nguyên 4 dataclass (`QualityOutput`, `CaptionOutput`, `OCRSafetyOutput`, `SpeechOutput`) để tương thích ngược hoàn toàn với code nhánh `Sang`.
> 2. **Làm việc song song không xung đột:** Mỗi thành viên sở hữu 1 thư mục riêng (`modules/dat/`, `modules/ban/`, `modules/sang/`, `modules/tai/`) kèm script `self_test.py` độc lập.
> 3. **Ưu tiên số 1 cho điểm môn học:** Tập trung vào **dữ liệu sạch + thực nghiệm mô hình VLM/OCR/TTS + phân tích định lượng & định tính (Error Analysis)** để phục vụ **Seminar (≤ 20 slide)** và **Báo cáo ACL Short Paper (tiếng Anh, ≤ 4 trang)**.

---

## 1. Sơ Đồ Kiến Trúc & Phân Công Độc Lập

```mermaid
flowchart TD
    DATA["ĐÓNG BĂNG: data/manifest.jsonl (1.629 hình, chia theo đầu sách) + shared/interfaces.py"]

    DATA --> DAT["Đạt (25% - modules/dat/) : EDA & Data Cleaning + B1/E1 (LoRA) + QualityGatePlugin"]
    DATA --> BAN["Bản (25% - modules/ban/) : E2 (OCR & Context Grounded VLM) + E3 + CaptionPlugin + evaluator.py"]
    DATA --> SANG["Sang (25% - modules/sang/) : OCR (RapidOCR+VietOCR+XY-Cut) + Adaptive Preproc + TTSPlugin (3 mức độ)"]
    DATA --> TAI["Tài (25% - modules/tai/) : B0 (Zero-Shot VLM) + LLM-as-a-Judge & Entity Eval + FastAPI & Accessible Web Demo"]

    DAT --> MERGE["MERGE 0-CONFLICT: Chấm bảng Ablation (B0 -> B1 -> E1 -> E2 -> E3) & Bật USE_REAL_PLUGINS=true"]
    BAN --> MERGE
    SANG --> MERGE
    TAI --> MERGE
    MERGE --> REPORT["ERROR ANALYSIS + SEMINAR (<=20 slides) + ACL SHORT PAPER (<=4 pages EN) + GOOGLE DRIVE"]
```

---

## 2. Hợp Đồng Kỹ Thuật Dùng Chung (`shared/interfaces.py` & Output Format)

### 2.1. Giữ nguyên hợp đồng `shared/interfaces.py` (Tương thích ngược 100%)
```python
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class QualityOutput:                  # ĐẠT trả về
    is_usable: bool
    issues: List[str]                 # VD: ["low_resolution", "too_blurry", "low_contrast", "skewed"]
    blur_score: float
    brightness: float
    guidance_text: str                # Câu nhắc tiếng Việt khi ảnh không đạt chuẩn

@dataclass
class CaptionOutput:                  # BẢN trả về (hoặc Đạt/Tài ở B0/B1/E1)
    caption: str                      # Mô tả tiếng Việt cho hình minh họa lịch sử
    confidence: float                 # 0.0 -> 1.0
    is_uncertain: bool                # True nếu nghi ngờ ảo giác (dưới ngưỡng an toàn)
    latency_ms: float

@dataclass
class OCRSafetyOutput:                # SANG trả về (Plugin 1 — trọng tâm OCR + layout XY-Cut)
    ocr_text: str                     # Chữ đọc được trong hình minh họa/bản đồ/biểu đồ (đúng thứ tự đọc)
    spatial_hint: str                 # Gợi ý cấu trúc/bố cục hoặc "" nếu không dùng cho sách lịch sử
    confidence: float
    latency_ms: float

@dataclass
class SpeechOutput:                   # SANG trả về (Plugin 2 — Narration 3 mức độ + Edge-TTS)
    spoken_text: str                  # Câu đã làm sạch Markdown, chuẩn hóa thuật ngữ lịch sử (TCN, số La Mã)
    audio_base64: Optional[str]       # Audio MP3 dạng base64 từ Edge-TTS (có LRU cache)
    latency_ms: float
```

### 2.2. Chuẩn tệp dự đoán cho Bảng Ablation (`outputs/preds_<exp>_<ten>.json`)
Mỗi thực nghiệm (`B0`, `B1`, `E1`, `E2`, `E3`) xuất đúng cùng một format trên tập `test` của `data/manifest.jsonl`:
```json
[
  {
    "sample_id": "Hai_Ba_Trung__figure_page2_0",
    "book": "Hai Ba Trung",
    "doc_type": "Picture Book",
    "prediction": "Hình ảnh là biểu tượng tròn trên bìa cuốn Lịch sử Việt Nam bằng tranh - Tập 6: Hai Bà Trưng...",
    "confidence": 0.87,
    "is_uncertain": false,
    "latency_ms": 1120.4
  }
]
```

---

## 3. Phân Công Chi Tiết 4 Module (25% × 4)

### 👤 1. ĐẠT (`modules/dat/`) — Track A: Data Engineering, Quality Audit, `B1` & `E1`, `QualityGatePlugin` (25%)

- **Phụ thuộc ai?** Không phụ thuộc code của ai (đọc trực tiếp `Dataset/` để tạo `data/manifest.jsonl`).
- **3 sản phẩm bàn giao chính:**
  1. **EDA, Kiểm định chất lượng dữ liệu & `data/manifest.jsonl`:**
     - Quét toàn bộ 14 tệp `.jsonl` và 1.629 ảnh `*_Crop/figure_pageX_Y.png`, chuẩn hóa đường dẫn ảnh tuyệt đối/tương đối khớp 100%.
     - Thống kê phân bố độ dài caption, phân loại `Picture Book` vs `SGK`, thống kê và phát hiện các lỗi chất lượng dữ liệu thực tế: **4 mẫu lặp vô tận (> 1.000 từ)**, lỗi Markdown/preamble, lỗi OCR trong `text_in_image` và ví dụ ảo giác lịch sử (như bìa *Hai Bà Trưng*).
     - Chia `train/val/test` **theo đầu sách** (`seed=42`, mỗi tập có đủ cả `Picture Book` và `SGK`) thành `data/manifest.jsonl`, đồng thời phối hợp nhóm tạo `data/gold_test_subset.jsonl` (~50–80 hình đã hiệu đính tay lỗi sai lịch sử).
  2. **Model Track A (`B1` & `E1` — QLoRA Vietnamese VLM):**
     - **`B1` (Standard Baseline Fine-Tuning):** Fine-tune QLoRA 4-bit (`Qwen2.5-VL-3B-Instruct` hoặc `Qwen2-VL-2B-Instruct`) trên dữ liệu `figure_detail` gốc (chỉ đưa ảnh vào). Xuất `outputs/preds_b1_dat.json`.
     - **`E1` (+ Data Cleaning & Format Normalization):** Fine-tune cùng cấu hình trên dữ liệu đã lọc mẫu degenerate (> 1.000 từ), bỏ Markdown/preamble AI và chuẩn hóa tiếng Việt. Xuất `outputs/preds_e1_dat.json` + biểu đồ Train/Val Loss.
  3. **Plugin `QualityGatePlugin` (`modules/dat/quality_gate_plugin.py`):**
     - Hàm `check_quality(image_bytes: bytes) -> QualityOutput`: kiểm tra độ phân giải tối thiểu, độ mờ (Laplacian Variance), độ tương phản/độ sáng và độ nghiêng cho ảnh minh họa/ảnh chụp trang sách; hỗ trợ trả tín hiệu để bật **Adaptive Preprocessing** khi ảnh bị mờ/tối/nghiêng.
- **Lệnh kiểm thử:** `python modules/dat/self_test.py` → Pass kiểm tra `manifest.jsonl` (1.629/1.629 ảnh hợp lệ, 0 rò rỉ sách giữa train/val/test), `QualityGatePlugin` (< 30ms/ảnh) và đủ 2 file `preds_b1_dat.json`, `preds_e1_dat.json`.
- **Phụ trách Seminar & Báo cáo ACL:** Mục *Dataset & Data Quality Analysis*, *Preprocessing*, *Baseline `B1`*, *Cleaned `E1`*, và *Input Quality Gate*.

---

### 👤 2. BẢN (`modules/ban/`) — Track B: OCR & Context Grounded VLM (`E2`, `E3`), `CaptionPlugin`, `evaluator.py` (25%)

- **Phụ thuộc ai?** Chỉ đọc `data/manifest.jsonl` và (ở `E2`) đọc trường `ocr_text` đã trích xuất sẵn của Sang (hoặc `text_in_image` làm ngữ cảnh trang) — không cần chờ checkpoint của Đạt.
- **3 sản phẩm bàn giao chính:**
  1. **Model Track B (`E2` & `E3` — Cải tiến lõi chống ảo giác lịch sử):**
     - **`E2` (OCR-Aware & Page-Context Grounded VLM + Decoding Tuning):** Đưa `ocr_text` (từ pipeline `RapidOCR+VietOCR+XY-Cut` của Sang) + `metadata` (tên sách, loại tài liệu) + trích đoạn `text_in_image` của trang vào prompt huấn luyện & suy luận QLoRA; kết hợp tinh chỉnh decoding (`repetition_penalty`, `no_repeat_ngram_size`, `max_new_tokens`) để diệt lỗi lặp vô tận và giảm ảo giác tên nhân vật/mốc năm. Xuất `outputs/preds_e2_ban.json`.
     - **`E3` (Backbone Comparison & Hallucination-Aware Verification):** So sánh **backbone thứ 2** (`Qwen2-VL-2B-Instruct` vs `Qwen2.5-VL-3B-Instruct` cùng QLoRA 4-bit native `transformers`) kết hợp **Confidence / Factuality Filter** (`HistoricalFactualityVerifier` dựa trên `avg_logprob` + kiểm tra mâu thuẫn năm/thực thể với OCR để gắn cờ `is_uncertain=True`). Xuất `outputs/preds_e3_ban.json`.
  2. **Plugin `CaptionPlugin` (`modules/ban/caption_plugin.py`):**
     - Hàm `predict_caption(image_bytes: bytes, mode: str = "medium", ocr_context: str = "", page_context: str = "") -> CaptionOutput` (giữ giá trị mặc định để tương thích gọi chỉ với `image_bytes, mode`).
     - Tối ưu suy luận (`FP16`/`BF16` hoặc 4-bit quantization) + Confidence Filter chống ảo giác.
  3. **Bộ chấm chuẩn tự động (`modules/ban/evaluator.py`):**
     - Chấm đồng loạt `ROUGE-L`, `BLEU-4`, `METEOR`, `CIDEr`, **`BERTScore` (multilingual/PhoBERT)** trên toàn bộ tập `Test`, tách breakdown theo `Picture Book` vs `SGK` và chấm riêng trên `gold_test_subset.jsonl`.
     - Tổng hợp tất cả `outputs/preds_*.json` của 4 người → xuất **Bảng Ablation Study chuẩn LaTeX/Markdown** + **Error Analysis Trước–Sau**.
- **Lệnh kiểm thử:** `python modules/ban/self_test.py` → Pass kiểm tra `CaptionPlugin` chạy ổn định không OOM, đúng `CaptionOutput`, chạy thành công `evaluator.py` và có đủ `preds_e2_ban.json`, `preds_e3_ban.json`.
- **Phụ trách Seminar & Báo cáo ACL:** Mục *Related Work (đối chiếu paper gốc)*, *Proposed Method (`E2`, `E3`)*, *Quantitative Ablation Table*, *Qualitative Error Analysis*, và *Mục 8: Summarization of the proposed method*.

---

### 👤 3. SANG (`modules/sang/`) — Track C: Vietnamese Document OCR (`RapidOCR+VietOCR+XY-Cut`) & Assistive Historical TTS (25%)

- **Trạng thái hiện tại (nhánh `origin/Sang`):** Đã hoàn thiện phần lớn `OCRSafetyPlugin`, `TTSPlugin`, ablation 4-way OCR, XY-Cut + Watermark Suppression, và biểu đồ `reports/charts/`.
- **3 hạng mục hoàn thiện & nâng cấp cho khớp `Dataset/` và chuẩn ACL:**
  1. **Mở rộng đánh giá OCR trên `Dataset/` thật (`50–100+` hình thay vì `10` hình):**
     - Mở rộng tập đánh giá OCR trên nhiều dạng hình đa dạng hơn của `Dataset/` (dòng thời gian, sơ đồ tư duy, biểu đồ cột/tròn, bản đồ lịch sử, trang bìa) để số liệu `CER`, `Word Accuracy`, `Token F1` có ý nghĩa thống kê cao.
     - Xuất file `outputs/ocr_cache_all.json` (chạy OCR trên 1.629 hình của `manifest.jsonl`) để **Bản** ghép thẳng vào thí nghiệm `E2` (OCR-Aware Grounding) — biến module OCR của Sang thành yếu tố trực tiếp giúp cải thiện VLM!
  2. **Khắc phục điểm yếu Robustness bằng Adaptive Preprocessing:**
     - Báo cáo `sang_ocr_robustness.md` hiện cho thấy tiền xử lý cố định làm giảm Word Accuracy ở 4/5 điều kiện (Clean, Low-Light, Motion Blur, Tilt) và chỉ tăng mạnh ở Hard Combined (`+8.05%`).
     - Nâng cấp sang **Adaptive Preprocessing** (chỉ kích hoạt CLAHE/Deskew/Sharpen khi phát hiện ảnh thực sự thiếu sáng/nghiêng/mờ) và chạy lại bảng so sánh chứng minh **không tụt điểm trên ảnh sạch nhưng vẫn tăng mạnh trên ảnh khó**.
     - *(Thu gọn phạm vi)*: Chuyển benchmark `YOLOv8n` trên `COCO128` (vật cản giao thông) ra khỏi luồng chính của bài toán sách lịch sử (chỉ giữ lưu trữ tham khảo / không đưa làm mục chính trong ACL 4 trang).
  3. **Hoàn thiện `TTSPlugin` (`modules/sang/tts_plugin.py`):**
     - Giữ vững 3 chế độ nghe cho người khiếm thị (*concise ≤ 38w*, *medium ≤ 90w*, *detailed ≤ 220w*), làm sạch 100% Markdown/preamble, chuẩn hóa thuật ngữ lịch sử (`TCN`, `TK XIX`, số La Mã) và `Edge-TTS` + LRU Cache (`< 1 ms` cache hit).
     - Chạy benchmark định lượng trên mẫu đầu ra thật của VLM (`E2`) sau khi merge.
- **Lệnh kiểm thử:** `python modules/sang/self_test.py` → Pass kiểm tra OCR (< 500ms GPU), XY-Cut + Watermark Suppression, Adaptive Preprocessing không gây regression trên ảnh sạch, TTS 3 mức độ + audio MP3 hợp lệ.
- **Phụ trách Seminar & Báo cáo ACL:** Mục *OCR & Reading-Order (XY-Cut + Watermark Suppression)*, *Adaptive Preprocessing*, *Assistive Historical Narration & TTS*, và xuất toàn bộ biểu đồ chuẩn ACL (`reports/charts/`).

---

### 👤 4. TÀI (`modules/tai/`) — Track D: Zero-Shot `B0`, LLM-as-a-Judge & Entity Eval, Lightweight Accessible Web Demo (25%)

- **Phụ thuộc ai?** Dùng `data/manifest.jsonl` cho `B0`/Eval và dùng **4 Mock Plugins** đúng chuẩn `shared/interfaces.py` để phát triển FastAPI + Web Demo song song, đến lúc merge chỉ đổi `USE_REAL_PLUGINS=true`.
- **3 sản phẩm bàn giao chính:**
  1. **Thực nghiệm `Baseline 0` (`B0` — Zero-Shot Pretrained VLM):**
     - Chạy Zero-shot model pretrained (`Qwen2.5-VL-3B-Instruct` và/hoặc `Qwen2-VL-2B-Instruct`) trên toàn bộ tập `Test` của `data/manifest.jsonl` (chỉ đưa ảnh `figure` + prompt chuẩn). Xuất `outputs/preds_b0_tai.json` làm điểm mốc đầu tiên của bảng Ablation.
  2. **Bộ đánh giá Chuyên sâu (`modules/tai/judge_eval.py` — LLM-as-a-Judge & Historical Entity Accuracy):**
     - Đáp ứng trực tiếp Mục I.4 & III.2.5 của [LM-code_requirements.pdf](LM-code_requirements.pdf):
       - **Historical Entity F1:** Trích xuất các thực thể quan trọng (năm lịch sử, tên nhân vật/triều đại, địa danh) để đo độ trung thực kiến thức lịch sử giữa `B0`, `B1`, `E1`, `E2`, `E3`.
       - **LLM-as-a-Judge Pipeline:** Xây rubric thang 1–5 có cấu trúc rõ ràng cho 3 tiêu chí (*Visual Faithfulness*, *Historical Factuality*, *Blind Listening Clarity*) chạy trên tập mẫu Test cố định (50–100 hình), xuất bảng điểm + trích dẫn giải thích phục vụ **Error Analysis** và **Appendix** báo cáo.
  3. **FastAPI Orchestrator & Web Demo Trợ Năng Gọn Nhẹ (`modules/tai/app/`):**
     - Viết `registry.py` (`USE_REAL_PLUGINS=false|true`) kết nối đủ 4 Plugin (`QualityGate` → `OCR` → `CaptionVLM` → `TTS`).
     - Xây **Web Demo gọn nhẹ** (Gradio hoặc HTML/JS tối giản nối FastAPI — *không cần làm PWA React phức tạp*): cho phép upload ảnh hình minh họa SGK, chọn mức nghe (*Ngắn / Trung bình / Chi tiết*) & tốc độ đọc (`0.8x–1.5x`), hỗ trợ phím tắt + `aria-live="assertive"` cho Screen Reader, phát âm thanh trực tiếp và đo **End-to-End Latency**.
- **Lệnh kiểm thử:** `python modules/tai/self_test.py` → Pass kiểm tra API Mock/Real, có file `outputs/preds_b0_tai.json`, chạy thành công `judge_eval.py` trên mẫu thử và đo được End-to-End Latency.
- **Phụ trách Seminar & Báo cáo ACL:** Mục *Introduction & Problem Framing*, *Zero-Shot `B0`*, *LLM-as-a-Judge & Entity Factuality Analysis*, *System Architecture / Latency*, *Video Demo*, và đóng gói **Google Drive (Mục 9 báo cáo)**.

---

## 4. Phân Chia Soạn Seminar (≤ 20 Slide) & Báo Cáo ACL Short Paper (≤ 4 Trang Tiếng Anh)

| Sản phẩm nộp | Đạt (25%) | Bản (25%) | Sang (25%) | Tài (25%) |
| :--- | :--- | :--- | :--- | :--- |
| **Slide Seminar (≤ 20 slide)** | Slide 7–9: Phân tích `Dataset/`, lỗi chất lượng dữ liệu, chia tập theo đầu sách, `B1`/`E1` | Slide 4–6 & 10–12: Paper gốc (cột Notes), Related Work, Method `E2`/`E3`, kế hoạch Ablation & Error Analysis | Slide 13–15: OCR (`RapidOCR+VietOCR+XY-Cut`), TTS 3 mức độ & kết quả thực nghiệm sơ bộ | Slide 1–3 & 16–20: Giới thiệu, Mô tả bài toán (I/O + ví dụ thật), Đánh giá LLM-as-a-Judge, Hướng phát triển & Tài liệu tham khảo |
| **ACL Short Paper (≤ 4 trang EN)** | Sec. 5 (Dataset, Cleaning, Book Split) + phân tích `B1`/`E1` | Sec. 3 (Related Work), Sec. 4 (Grounded VLM), Sec. 6 (Ablation + Error Analysis), Sec. 8 (Proposed Method Summary) | Sec. 4 (OCR+XY-Cut & TTS) + Sec. 6 (OCR/TTS Results & Figures) | Abstract, Sec. 1 (Intro), Sec. 2 (Problem), Sec. 6 (LLM-Judge/Entity & Latency), Sec. 7 (Conclusion), Sec. 9 (Google Drive link) |

---

## 5. Checklist Merge & Chốt Sản Phẩm Cuối Kỳ

1. **Bước 1 — Đóng băng dữ liệu:** Đạt push `data/manifest.jsonl` (1.629/1.629 ảnh hợp lệ, chia theo đầu sách) và Sang xuất `outputs/ocr_cache_all.json` để Bản dùng cho `E2`.
2. **Bước 2 — Merge 4 nhánh vào `main` (0 conflict):** Mỗi thành viên chạy pass `python modules/<ten>/self_test.py` trước khi merge.
3. **Bước 3 — Chấm đồng loạt & Error Analysis:**
   - Bản chạy `python modules/ban/evaluator.py --all-preds outputs/preds_*.json` → ra bảng Ablation tự động (`ROUGE-L`, `BLEU-4`, `METEOR`, `CIDEr`, `BERTScore`).
   - Tài chạy `python modules/tai/judge_eval.py --all-preds outputs/preds_*.json` → ra bảng `Historical Entity F1` & `LLM-as-a-Judge`.
   - Cả nhóm chọn 4–6 ví dụ định tính (*Before vs After*) đưa vào báo cáo ACL.
4. **Bước 4 — Đóng gói nộp bài (Mục III PDF):**
   - Kiểm tra báo cáo đúng template **ACL Short Paper**, tiếng Anh, **≤ 4 trang nội dung chính** (không sửa font/margin), xuất PDF.
   - Nén mã nguồn, `data/manifest.jsonl`, dữ liệu/checkpoint và notebook Colab → upload Google Drive và gắn link vào **Mục 9** của báo cáo.
