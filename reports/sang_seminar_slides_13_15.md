# Slide Seminar — Phần Của Sang (Track C: Slide 13–15)

> **Bám sát phân công tại [TEAM_ROLES.md](../TEAM_ROLES.md#L166):**
> - **Slide 13:** Pipeline OCR cho sách/SGK Lịch sử Việt Nam (`RapidOCR + VietOCR + Recursive XY-Cut + Watermark Suppression`) & Quy mô trích xuất toàn bộ `1.629` ảnh (`outputs/ocr_cache_all.json`).
> - **Slide 14:** Cải tiến **Adaptive Preprocessing** khắc phục suy giảm ảnh sạch/mờ + Kết quả định lượng trên **55 hình thật (14/14 đầu sách)**.
> - **Slide 15:** Tổng hợp giọng nói trợ năng 3 mức độ (`TTSPlugin` + chuẩn hóa thuật ngữ lịch sử + `Edge-TTS` LRU Cache) & Phân tích lỗi (Error Analysis).

---

## SLIDE 13 — Trích Xuất Văn Bản Trong Hình Lịch Sử (`RapidOCR + VietOCR + XY-Cut`)

### Tiêu đề slide
**Module OCR Chuyên Biệt Cho Sách & SGK Lịch Sử Việt Nam**

### Nội dung hiển thị trên slide (2 cột)
- **Cột trái — Bài toán thực tế từ `Dataset/` (1.629 ảnh / 14 cuốn):**
  - **31,7% toàn bộ ảnh (`516/1.629`)** và **52,2% ảnh SGK (`260/498`)** chứa chữ tiếng Việt quan trọng (mốc năm, tên nhân vật, số liệu biểu đồ, chú thích bản đồ).
  - Nếu thiếu OCR chính xác, VLM dễ ảo giác lịch sử (VD: bìa *Hai Bà Trưng* bị mô tả nhầm thành *"kháng chiến chống Pháp"*).
  - **3 thách thức đặc thù:** dấu tiếng Việt dày đặc, bố cục nhiều cột/thẻ sơ đồ, và watermark nền mờ (*"KẾT NỐI TRI THỨC VỚI CUỘC SỐNG"*, hoa văn trống đồng).

- **Cột phải — Kiến trúc đề xuất (`OCRSafetyPlugin`):**
  1. **Watermark Suppression:** Lọc nền xám nhạt (`luma ≥ 224`, độ bão hòa thấp) trên trang sáng mà giữ nguyên chữ màu/tối.
  2. **Hybrid OCR (`RapidOCR PP-OCRv6 Det` + `VietOCR vgg_seq2seq`):** Tận dụng detector nhẹ của RapidOCR (chế độ `det-only`) kết hợp nhận diện dấu tiếng Việt chuyên sâu của VietOCR (batch GPU).
  3. **Recursive XY-Cut + Soft-Wrap Merging:** Tự phân tách thẻ/cột sơ đồ trước khi đọc từng khối, đồng thời giữ nguyên cấu trúc bảng số liệu.
  - **Kết quả xuất kho OCR toàn tập (`outputs/ocr_cache_all.json`):** `1.629/1.629` ảnh (`0` lỗi), tốc độ trung vị **`274,0 ms/ảnh`** (trung bình `345,7 ms` trên T4 GPU) → cấp trực tiếp cho Track B (`E2`).

### Ví dụ minh họa nổi bật (hộp callout dưới slide)
- **Bìa *Hai Bà Trưng* (`figure_page2_0.png`):** OCR đọc chính xác 100%: *"LỊCH SỬ VIỆT NAM BẰNG TRANH — TẬP 6: HAI BÀ TRƯNG"* → loại bỏ tận gốc ảo giác *"kháng chiến chống Pháp"*.

### Ghi chú thuyết trình (~50 giây)
> *"Qua quét toàn bộ 1.629 hình của 14 cuốn sách, hơn một nửa số hình trong SGK (52,2%) có chữ tiếng Việt mang thông tin cốt lõi như mốc năm và tên triều đại. Để tránh việc VLM bịa thông tin như trường hợp bìa Hai Bà Trưng, nhóm kết hợp RapidOCR phát hiện vùng chữ, VietOCR nhận diện chuẩn dấu tiếng Việt, khử watermark nền và dùng thuật toán Recursive XY-Cut để đọc đúng thứ tự từng khung sơ đồ. Toàn bộ 1.629 ảnh đã được trích xuất sẵn thành `ocr_cache_all.json` với tốc độ trung vị 274 ms/ảnh trên T4 GPU để ghép vào thí nghiệm E2."*

---

## SLIDE 14 — Thực Nghiệm Định Lượng: 55 Hình Lịch Sử Thật & Adaptive Preprocessing

### Tiêu đề slide
**Kết Quả OCR (55 Hình / 14 Cuốn) & Cải Tiến Adaptive Preprocessing**

### Hình minh họa chèn vào slide
- **Bên trái:** `reports/charts/ocr_ablation_4way.png` *(hoặc `reports/charts/history_ocr_by_category.png`)*
- **Bên phải:** `reports/charts/ocr_robustness_blind.png` *(bảng 3 cột Raw vs Fixed vs Adaptive)*

### Bảng số liệu tóm tắt (đặt gọn phía dưới)
**1. Ablation 4 nhánh trên 55 hình Lịch sử thật (14/14 đầu sách, Tesla T4 GPU):**
| Cấu hình OCR | Token F1 (Dấu VI) ↑ | CER ↓ | Word Acc ↑ | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Exp A: EasyOCR Baseline (raw) | 67,08% | 0,3412 | 53,81% | 279,7 |
| Exp B: EasyOCR Improved (Adaptive+tuned) | 73,86% | 0,2408 | 60,59% | 671,5 |
| Exp C: RapidOCR PP-OCRv6 (Adaptive) | 49,23% | 0,2404 | 39,55% | 571,5 |
| **Exp D: RapidOCR + VietOCR (Adaptive + XY-Cut)** | **92,12%** | **0,1493** | **78,96%** | **613,1** |

**2. Khắc phục điểm yếu Robustness trên 55 hình Lịch sử (Raw vs Fixed vs Adaptive):**
- **Vấn đề trước đây (`Fixed`):** Bật CLAHE + Sharpen + Deskew cố định làm tụt Word Acc trên ảnh sạch (`-2,20%`) và ảnh thiếu sáng (`-2,47%`).
- **Giải pháp (`Adaptive`, `< 5 ms`):** Chỉ kích hoạt CLAHE khi ảnh thực sự tối/tương phản thấp (`p99 - p01 < 110`), chỉ Deskew khi nghiêng `≥ 4,5°`, và tắt Sharpen khi phát hiện rung tay (`Sobel Gx/Gy > 1,85`).
- **Kết quả thắng `5/5` điều kiện so với `Fixed`:** Giảm suy giảm ảnh sạch còn `-0,33%` và motion blur còn `-0,12%`, đồng thời **tăng vượt trội** ở ảnh nghiêng `+8°` (**`+15,76%`**) và ảnh khó kết hợp (**`+15,91%`**).

### Ghi chú thuyết trình (~60 giây)
> *"Trên tập 55 hình lịch sử đã kiểm định thủ công từ đủ 14 cuốn sách, mô hình lai RapidOCR + VietOCR + XY-Cut tăng Token F1 tiếng Việt từ 67,08% lên 92,12% và giảm hơn một nửa tỷ lệ lỗi ký tự CER xuống 0,1493. Đặc biệt, khi mô phỏng điều kiện người khiếm thị chụp ảnh trang sách bị tối, rung tay hoặc nghiêng máy, tiền xử lý cố định làm giảm độ chính xác trên ảnh sạch tới 2,2%. Nâng cấp Adaptive Preprocessing giúp giữ nguyên chất lượng ảnh sạch và tăng thêm tới +15,91% Word Accuracy ở điều kiện khó nhất."*

---

## SLIDE 15 — Thuyết Minh Trợ Năng 3 Mức Độ (`TTSPlugin`) & Phân Tích Lỗi

### Tiêu đề slide
**Giọng Đọc Trợ Năng Đa Mức Độ & Phân Tích Lỗi OCR Theo Loại Hình**

### Nội dung hiển thị trên slide (2 cột)
- **Cột trái — `TTSPlugin` (Đánh giá trên 70 caption thật từ 14 cuốn):**
  - **Làm sạch 100% (`70/70`)** ký tự Markdown (`**`, `*`, heading) và lời mở đầu thừa của AI (*"Dưới đây là..."*).
  - **Chuẩn hóa thuật ngữ Lịch sử Việt Nam cho TTS:**
    - `TCN` → *"trước Công nguyên"*, `TK XIX` → *"thế kỉ 19"*, `thế kỉ XI–XIII` → *"thế kỉ 11 đến 13"*, `7–1776` → *"tháng 7 năm 1776"*.
  - **3 chế độ nghe cho người khiếm thị (đạt `100%` giới hạn từ):**
    - *Ngắn (`concise ≤ 38w`):* TB **20,4 từ**
    - *Trung bình (`medium ≤ 90w`):* TB **55,6 từ**
    - *Chi tiết (`detailed ≤ 220w`):* TB **166,4 từ**
  - **Tổng hợp `Edge-TTS` (`vi-VN-HoaiMyNeural`) + LRU Cache** (in-memory hit: **p50 `1,39 ms`**, TB `1,52 ms`, `n=100`) + fallback `gTTS`.
  - **Đánh giá trên `236` dự đoán thật của `E2`** (`94` mẫu ghép OCR, `reports/sang_tts_e2_eval.md`): đạt **`100%` (236/236)** sạch & đúng giới hạn từ (TB **24,1 / 61,9 / 174,6 từ**), chèn cảnh báo độ tin cậy **`30/30` (100%)** mẫu `is_uncertain=True`.

- **Cột phải — Phân tách theo loại hình (Exp D, `N=55`) & Error Analysis:**
  - *(Chèn biểu đồ `reports/charts/history_ocr_by_category.png`)*
  - **Rất mạnh ở hình cấu trúc rõ:**
    - Sơ đồ khái niệm: **98,57% F1** | Sơ đồ tổ chức: **98,33% F1**
    - Dòng thời gian: **96,22% F1** | Bìa sách: **91,98% F1** (`CER 0,0226`)
  - **Điểm cần cải thiện (Error Analysis):**
    - Biểu đồ (`83,07% F1`): nhãn trục số nhỏ dễ thiếu dấu phẩy thập phân.
    - Bản đồ lịch sử (`80,23% F1`, `56,19% WAcc`): tên sông uốn cong/xoay chéo & chú thích phân tán làm sai thứ tự đọc và đôi lúc gây lặp token trên seq2seq.
  - **Trạng thái tích hợp:** Đã ghép `outputs/ocr_cache_all.json` vào VLM `E2` (Bản) và hoàn tất đánh giá `TTSPlugin` trên toàn bộ `236` đầu ra thực tế của `E2`.

### Ghi chú thuyết trình (~50 giây)
> *"Ở đầu ra âm thanh, TTSPlugin làm sạch 100% Markdown trên 70 caption thật, chuyển đổi tự động số La Mã và ký hiệu như TCN hay TK XIX sang cách đọc tự nhiên, đồng thời cho phép người khiếm thị chọn 3 mức độ ngắn, trung bình và chi tiết. Phân tích lỗi theo từng loại hình cũng chỉ ra rất rõ: hệ thống đạt trên 96–98% F1 với sơ đồ và dòng thời gian, còn thách thức chính nằm ở bản đồ lịch sử có chữ uốn cong dọc theo dòng sông — đây cũng là hướng tối ưu tiếp theo khi kết hợp với VLM E2."*
