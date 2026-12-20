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

## Slide 16: Baseline 0 (`B0`) & Bộ Đánh Giá Chuyên Sâu (Entity F1 + LLM-as-a-Judge)
- **Điểm mốc `B0` (Zero-Shot Pretrained VLM — Tài):**
  - Đưa trực tiếp ảnh `figure` vào VLM pretrained (`Vintern-1B-v3.5` / `Qwen2.5-VL-3B-Instruct`, không fine-tune, không OCR/context).
  - Kết quả thực tế cho thấy `B0` thường mô tả chung chung, lẫn định dạng gạch đầu dòng/tiếng Trung và có `Entity F1` thấp (~27.7%), làm rõ giá trị của `E1/E2`.
- **Tại sao cần thêm Entity F1 & LLM-as-a-Judge bên cạnh ROUGE/BLEU/BERTScore?**
  - Độ đo N-gram bỏ sót lỗi sai kiến thức lịch sử nghiêm trọng (sai 1 mốc năm hoặc sai tên triều đại nhưng BLEU vẫn cao).
  - **`Historical Entity F1` & `Hallucination Rate` (`modules/tai/judge_eval.py`):** Trích xuất năm/`TCN`/thế kỉ, nhân vật/triều đại, địa danh lịch sử để đo trực tiếp độ trung thực lịch sử.
  - **`LLM-as-a-Judge` (Thang 1–5, mẫu phân tầng `N=60`, `seed=42`):** Chấm 3 tiêu chí *(1) Visual Faithfulness*, *(2) Historical Factuality*, *(3) Blind Listening Clarity*.

---

## Slide 17: Kiến Trúc Tích Hợp FastAPI & Web Demo Trợ Năng (WCAG AAA)
- **Orchestrator (`modules/tai/app/registry.py` + `main.py`):**
  - Chuyển đổi linh hoạt `USE_REAL_PLUGINS=false|true`, tách bạch 4 plugin theo `shared/interfaces.py`.
  - Cơ chế **Short-Circuit QualityGate**: nếu ảnh quá mờ/tối/độ phân giải thấp → bỏ qua OCR/VLM, đọc thẳng hướng dẫn chụp lại bằng giọng nói.
- **Web Demo Trợ Năng Gọn Nhẹ (`modules/tai/app/static/`):**
  - Tương thích Screen Reader (`aria-live="assertive"`), chế độ Tương phản cao (`Alt+C`), điều khiển hoàn toàn bằng bàn phím (`Alt+U`, `Alt+Enter`, `Alt+P`, `Alt+R`, `Alt+1/2/3`).
  - Hỗ trợ 3 mức nghe (*Ngắn gọn ≤38w / Trung bình ≤90w / Chi tiết ≤220w*) + thanh tốc độ `0.8x–1.5x` + hiển thị trực tiếp độ trễ từng bước.

---

## Slide 18: Thống Kê Độ Trễ End-to-End & Trải Nghiệm Thực Tế
- **Công cụ đo tự động (`modules/tai/benchmark_e2e.py`):** Đo `p50`, `p95`, `mean` theo từng tầng (`QualityGate`, `OCR + XY-Cut`, `Grounded VLM`, `TTS`) và tổng `E2E Latency`.
- **Nhận xét hiệu năng:**
  - `QualityGate` và `TTS` (với LRU Cache `< 1 ms`) gần như tức thời; nút cổ chai chính nằm ở bước sinh chuỗi dài của VLM (~250–350 từ).
  - Chế độ `concise` (≤ 38 từ) rút ngắn đáng kể thời gian phản hồi cho người dùng cần nắm ý nhanh trước khi nghe `detailed`.
- *(Chèn biểu đồ `reports/charts/tai_e2e_latency.png` & clip Video Demo 60 giây).*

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
