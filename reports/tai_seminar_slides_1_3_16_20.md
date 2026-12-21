# Seminar Slides — Phần Phụ Trách Của Tài (Slide 1–3 & Slide 16–20)

> Bám sát phân công trong `TEAM_ROLES.md` Mục 4 (Seminar ≤ 20 slide, đủ 9 mục bắt buộc).

---

## Slide 1: Trang Bìa — Talking Pictures for the Blind
- **Tên đề tài:** *Talking Pictures for the Blind: OCR-Aware & Context-Grounded Dense Captioning cho Sách Tranh & SGK Lịch Sử Việt Nam*
- **Môn học:** Xử lý Ngôn ngữ Tự nhiên / Mô hình Ngôn ngữ (NLP/LM)
- **Nhóm thực hiện (4 thành viên — 25% × 4):** Đạt · Bản · Sang · **Tài**
- **Thông điệp cốt lõi:** Biến các hình minh họa lịch sử phức tạp (tranh vẽ, bản đồ, biểu đồ, dòng thời gian) thành mô tả tiếng Việt trung thực lịch sử & giọng đọc trợ năng 3 mức độ cho học sinh khiếm thị.

---

## Slide 2: Động Lực & Bối Cảnh Thực Tiễn
- **Vấn đề thực tế tại Việt Nam:**
  - Học sinh khiếm thị có thể đọc chữ nổi Braille hoặc dùng Screen Reader cho văn bản thuần, **nhưng bị "mù thông tin" trước 1.629 hình minh họa** trong bộ *Lịch sử Việt Nam bằng tranh* và *SGK Lịch sử & Địa lí 6–9 (Kết nối tri thức)*.
  - Các mô hình Image Captioning truyền thống (như BLIP) chỉ sinh câu tiếng Anh ngắn 10–15 từ, không xử lý được chữ tiếng Việt trong bản đồ/dòng thời gian và dễ **ảo giác kiến thức lịch sử** (VD: nhầm bìa *Hai Bà Trưng* thành *kháng chiến chống Pháp*).
- **Mục tiêu kép của đồ án:**
  1. Xây dựng quy trình khoa học chuẩn ACL: Kiểm định dữ liệu → Ablation Study (`B0 → B1 → E1 → E2 → E3`) → Error Analysis.
  2. Xây dựng hệ thống trợ năng End-to-End 4 Plugin (`QualityGate → OCR/XY-Cut → Grounded VLM → Multi-Level TTS`).

---

## Slide 3: Phát Biểu Bài Toán (I/O, Phạm Vi & Kiến Trúc 4 Plugin)
- **Đầu vào (Input):** Ảnh hình minh họa `figure_image` trích từ sách tranh / SGK Lịch sử Việt Nam (+ tùy chọn ngữ cảnh trang `page_context`, chế độ nghe `concise/medium/detailed`, tốc độ đọc `0.8x–1.5x`).
- **Đầu ra (Output):**
  - Văn bản mô tả tiếng Việt trung thực thị giác & lịch sử (đã làm sạch Markdown, chuẩn hóa `TCN`, số La Mã).
  - Cờ cảnh báo độ tin cậy (`is_uncertain`) + âm thanh giọng đọc tiếng Việt (`Edge-TTS`) + cảnh báo chụp lại nếu ảnh mờ/tối.
- **Kiến trúc 4 Plugin Độc Lập (`shared/interfaces.py`):**
  `QualityGate (Đạt)` → `OCR + XY-Cut (Sang)` → `Grounded VLM (Bản)` → `Multi-Level TTS (Sang)` → `FastAPI & Accessible Web Demo (Tài)`.

---

## Slide 16: Baseline 0 (`B0`) & Đánh Giá Chuyên Sâu (`Entity F1` + `LLM-as-a-Judge`)
- **Kết quả thực nghiệm thật** trên toàn bộ **236 ảnh Test** (`Entity F1` / `Hallucination Rate`) và **50 mẫu phân tầng** (`25 Picture Book + 25 SGK`, chấm bằng `gemini-2.5-flash` thang 1–5):

| Thực nghiệm | Entity F1 ↑ | Year F1 ↑ | Halluc Rate ↓ | Visual (1–5) | Factuality (1–5) | Clarity (1–5) | Judge Avg ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Qwen2.5-VL-3B (Zero-Shot) | 22.66% | 80.54% | 51.90% | 1.52 | 1.70 | 1.42 | **1.55** |
| `B0` Qwen2-VL-2B (**Tài**, Zero-Shot) | 47.73% | 79.65% | 22.42% | 1.60 | 1.72 | 2.20 | **1.84** |
| `E2` Qwen2.5-VL-3B Grounded (Bản) | 48.64% | 83.97% | 21.38% | **2.62** | **2.62** | 1.86 | **2.37** |
| `E3` Qwen2-VL-2B Grounded (Bản) | **51.03%** | **85.17%** | **14.41%** | 2.44 | 2.50 | 2.02 | **2.32** |

- **Phát hiện định tính quan trọng (từ nhận xét của Gemini Judge):**
  - Grounding OCR + Ngữ cảnh trang (`E2`/`E3`) tăng mạnh *Visual & Historical Factuality* (`+0.9` điểm) và giảm **Hallucination Rate** từ `51.9%` xuống còn **`14.4%`**.
  - Điểm *Blind Listening Clarity* của VLM thô vẫn thấp (`1.86–2.02/5`) do còn tiêu đề/gạch đầu dòng hoặc cụt câu → **chứng minh vai trò bắt buộc của tầng làm sạch & chuẩn hóa TTS (`E4`)**.
- *(Chèn biểu đồ `reports/charts/tai_judge_entity_comparison.png`).*

---

## Slide 17: Kiến Trúc Tích Hợp FastAPI & Web Demo Trợ Năng (WCAG AAA)
- **Orchestrator (`modules/tai/app/registry.py` + `main.py`):**
  - Chuyển đổi linh hoạt `USE_REAL_PLUGINS=false|true` (và hỗ trợ Gemini Vision API qua `.env` để demo ảnh thật mượt mà trên máy không có GPU), tách bạch 4 plugin theo `shared/interfaces.py`.
  - Cơ chế **Short-Circuit QualityGate**: nếu ảnh quá mờ/tối/độ phân giải thấp → bỏ qua OCR/VLM, cảnh báo chụp lại bằng giọng nói (kèm nút *Vẫn tiếp tục với ảnh này*).
- **Web Demo Trợ Năng Gọn Nhẹ (`modules/tai/app/static/`):**
  - Giao diện 3 bước rõ ràng, tương thích Screen Reader (`aria-live="polite"`), chế độ Tương phản cao (`C`), phím tắt đơn (`U`, `D`, `P`, `S`, `R`, `1/2/3`, `C`, `?`).
  - Tách riêng nút **Mô tả ảnh** và **Đọc mô tả**, hỗ trợ 3 mức nghe (*Ngắn gọn ≤38w / Trung bình ≤90w / Chi tiết ≤220w*) + thanh tốc độ `0.8x–1.5x` + hiển thị độ trễ từng bước.

---

## Slide 18: Thống Kê Độ Trễ End-to-End & Trải Nghiệm Thực Tế
- **Công cụ đo tự động (`modules/tai/benchmark_e2e.py`):** Đo `p50`, `p95` theo từng tầng (`QualityGate`, `OCR`, `VLM`, `TTS`) trên Web Demo (`gemini-2.5-flash` thực tế):

| Mức độ nghe | QualityGate p50 | OCR + VLM p50 | TTS p50 | Tổng E2E p50 | Tổng E2E p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ngắn gọn (≤ 38w)** | 5.68 ms | 2,177.1 ms | 4.39 ms | **2.19 s** | 5.73 s |
| **Trung bình (≤ 90w)** | 5.90 ms | 3,722.9 ms | 4.73 ms | **3.73 s** | 3.75 s |
| **Chi tiết (≤ 220w)** | 5.81 ms | 1,873.0 ms | 4.43 ms | **1.88 s** | 5.83 s |

- **Nhận xét hiệu năng:**
  - `QualityGate` (~5.8 ms) và `TTS` (~4.5 ms) gần như tức thời (< 0.5% tổng thời gian); **> 99% độ trễ nằm ở bước suy luận VLM**.
  - Với Web Demo dùng Gemini Vision API, tổng thời gian phản hồi chỉ **~2–4 giây** — phù hợp trải nghiệm thực tế cho học sinh khiếm thị.
- *(Chèn biểu đồ `reports/charts/tai_e2e_latency.png` & clip Video Demo 60–90 giây).*

---

## Slide 19: Hướng Phát Triển (Future Work)
1. **Giảm độ trễ suy luận thời gian thực:** Áp dụng vLLM / AWQ / TensorRT-LLM và **Streaming TTS** (phát câu đầu tiên trong `< 1.5s` trong khi VLM đang sinh tiếp).
2. **Mở rộng kho tri thức lịch sử (Historical RAG):** Kết nối cơ sở dữ liệu SGK & từ điển nhân vật lịch sử Việt Nam để tự động kiểm chứng chéo niên đại và địa danh.
3. **Tương tác hỏi đáp bằng giọng nói (Voice VQA):** Cho phép học sinh khiếm thị hỏi tiếp chi tiết trên bản đồ/biểu đồ (*"Sông Bạch Đằng nằm ở phía nào trên bản đồ?"*).
4. **Thử nghiệm thực địa với học sinh khiếm thị:** Đánh giá khả năng tiếp thu kiến thức lịch sử tại các trường chuyên biệt (VD: Trường Phổ thông Đặc biệt Nguyễn Đình Chiểu).

---

## Slide 20: Tài Liệu Tham Khảo (References)
1. *Paper gốc từ cột Notes:* `[ĐIỀN TÊN & URL PAPER GỐC TỪ CỘT NOTES]`
2. Bai et al. (2025). *Qwen2.5-VL Technical Report*. arXiv:2502.13923.
3. Doan et al. (2024). *Vintern-1B: An Efficient Multimodal Large Language Model for Vietnamese*. 5CD-AI.
4. Gurari et al. (2020). *Captioning Images Taken by People Who Are Blind (VizWiz-Captions)*. ECCV 2020.
5. Hu et al. (2022) & Dettmers et al. (2023). *LoRA & QLoRA: Efficient Finetuning of Quantized LLMs*. ICLR / NeurIPS.
6. Zhang et al. (2020). *BERTScore: Evaluating Text Generation with BERT*. ICLR 2020.
7. Bộ Giáo dục và Đào tạo (2022–2024). *SGK Lịch sử và Địa lí 6–9 (Kết nối tri thức)* & Bộ *Lịch sử Việt Nam bằng tranh*.
