# Slide Seminar — Phần Của Đạt (Track A: Slide 7–9)

> **Bám sát phân công tại [TEAM_ROLES.md](../TEAM_ROLES.md):**
> - **Slide 7:** Phân tích bộ dữ liệu `Dataset/` (14 cuốn, 1.417 trang, 1.629 hình) & Chiến lược chia tập **Book-Level Split (0 rò rỉ sách)**.
> - **Slide 8:** Kiểm định chất lượng dữ liệu thực tế (4 mẫu lặp vô tận, Markdown/preamble, ảo giác lịch sử), quy trình làm sạch `E1` & tập kiểm định tay `gold_test_subset.jsonl` (60 mẫu).
> - **Slide 9:** `QualityGatePlugin` (0,0% FRR trên 1.629 ảnh thật, p50 `28,24 ms` thuần CPU) & Kết quả đối chứng thật **`B1` vs `E1`** (hoàn tất trên Google Colab GPU, 236 mẫu Test + 60 mẫu Gold Test + GPU `BERTScore`).

---

## SLIDE 7 — Phân Tích Bộ Dữ Liệu & Chia Tập Theo Đầu Sách (Book-Level Split)

### Tiêu đề slide
**Bộ Dữ Liệu Sách & SGK Lịch Sử Việt Nam (14 Cuốn · 1.629 Hình)**

### Nội dung hiển thị (2 cột)
- **Cột trái — Thống kê thực tế (`data/manifest.jsonl`):**
  - **14 đầu sách** (**1.417 trang** JSONL):
    - **10 cuốn** *Lịch sử Việt Nam bằng tranh* (`Picture Book`): **1.131 hình** (`22,6%` có chữ OCR).
    - **4 cuốn** *SGK Lịch sử & Địa lí 6–9* (`SGK`): **498 hình** (`52,2%` có chữ OCR).
  - **Tổng: `1.629` hình minh họa** (`516` ảnh có chữ OCR — **`31,68%`** khớp `outputs/ocr_cache_all.json`).
  - **Caption rất dài:** trung bình **`341,9` từ**, trung vị **`344` từ** (không phải caption ngắn 10–15 từ) → bài toán **Vietnamese Dense Captioning**.
  - **Độ phân giải:** trung vị **`867 × 755 px`** (`55` ảnh `< 200 px`, `32` ảnh `< 100 px`).

- **Cột phải — Chiến lược chia tập không rò rỉ dữ liệu:**
  - **Tuyệt đối KHÔNG chia ngẫu nhiên theo ảnh** (tránh ảnh cùng cuốn sách nằm lẫn ở `train` và `test`).
  - **Book-Level Split (`0` rò rỉ sách):**
    - **`train` (10 cuốn — `1.183` ảnh, `72,62%`):** 8 Picture Book + SGK 6, 8.
    - **`val` (2 cuốn — `210` ảnh, `12,89%`):** *Lý Thường Kiệt* + SGK 7.
    - **`test` (2 cuốn — `236` ảnh, `14,49%`):** *Hai Bà Trưng* (96) + SGK 9 (140).

### Hình minh họa chèn vào slide
- `reports/charts/dat_dataset_split_and_books.png`

### Ghi chú thuyết trình (~45 giây)
> *"Toàn bộ 1.629 hình minh họa cắt từ 14 cuốn sách được nhóm kiểm định và đóng băng thành `data/manifest.jsonl`. Điểm đặc thù là mô tả gốc dài trung bình 342 từ — tức bài toán Vietnamese Dense Captioning — và hơn một nửa ảnh SGK chứa chữ quan trọng. Nhóm chia tập nghiêm ngặt theo đầu sách để đảm bảo không có rò rỉ dữ liệu giữa train, val và test."*

---

## SLIDE 8 — Kiểm Định Chất Lượng Dữ Liệu & Quy Trình Làm Sạch (`E1`)

### Tiêu đề slide
**4 Nhóm Lỗi Nhãn Gốc Phát Hiện Thực Tế & Tập Kiểm Định Tay (60 Mẫu)**

### Hình minh họa chèn vào slide
- `reports/charts/dat_caption_length_and_defects.png`

### Bảng tóm tắt lỗi & cách xử lý (`modules/dat/build_manifest.py`)
| Loại lỗi thực tế | Tần suất phát hiện | Tác động xấu nếu không xử lý | Cách xử lý (`E1`) |
| :--- | :---: | :--- | :--- |
| **1. Lặp vô tận (Degenerate)** | **4 mẫu** `figure_detail` (dài **3.304 → 6.416 từ**, lặp 4-gram tới `0,98`) + 1 `caption_short`, 3 `caption_detail` | Kéo dài huấn luyện, gây lặp câu nặng khi đọc TTS | Loại bỏ khỏi tập train/val `E1`; rút gọn khi làm sạch (`max rep-4g: 0,98 → 0,38`) |
| **2. Nhiễu Markdown** (`**`, `*`, `#`, bullet) | **1.507 / 1.629 (`92,51%`)** | Screen reader / TTS đọc lẫn ký hiệu rác | Chuẩn hóa Unicode NFC + bóc sạch Markdown |
| **3. Lời mở đầu AI** (*"Dưới đây là..."*) | **1.086 / 1.629 (`66,67%`)** | Gây dài dòng, giảm độ tự nhiên khi nghe | Cắt bỏ toàn bộ preamble tự động |
| **4. Ảo giác lịch sử / sai thời kỳ** | **22 mẫu** gắn cờ (sách tiền thuộc địa) — VD: bìa *Hai Bà Trưng* ghi nhầm *"kháng chiến chống Pháp"* | Truyền kiến thức lịch sử sai cho học sinh khiếm thị | Gắn cờ audit + xây **`data/gold_test_subset.jsonl`** (**60 mẫu**: 30 PB + 30 SGK, chia 4 người hiệu đính tay) |

### Ghi chú thuyết trình (~50 giây)
> *"Khi kiểm định sâu nhãn gốc, nhóm phát hiện 92,5% mẫu dính ký tự Markdown, 66,7% có lời mở đầu kiểu AI, 4 mẫu bị lặp vô tận lên tới 6.416 từ và 22 cảnh báo ảo giác lịch sử trên sách tiền thuộc địa như trường hợp bìa Hai Bà Trưng. Đây là cơ sở trực tiếp để thiết kế thực nghiệm E1 làm sạch dữ liệu và bộ 60 mẫu Gold Test Subset hiệu đính tay."*

---

## SLIDE 9 — `QualityGatePlugin` & Thiết Kế Đối Chứng `B1` vs `E1`

### Tiêu đề slide
**Cổng Kiểm Soát Ảnh Đầu Vào (`QualityGatePlugin`) & Thí Nghiệm `B1 → E1`**

### Nội dung hiển thị (2 cột)
- **Cột trái — `QualityGatePlugin` (`PIL + NumPy`, thuần CPU):**
  - Hiệu chỉnh ngưỡng trực tiếp trên **1.629 ảnh thật** (tránh chặn nhầm ảnh sách nét trắng/icon nhỏ):
    - **Clean False Reject Rate (`N=1.629`):** **`0,0%` (`0/1.629`)** · gắn cờ Adaptive **`5,46%`**.
    - **Hard-Degraded Gate (`N=600` lỗi nặng vs `1.629` sạch):** **F1 = `100,0%`**, bắt đủ `100%` ở cả 6 nhóm lỗi (*low-res, quá tối, cháy sáng, mờ nặng, che ống kính, byte lỗi*).
    - **Tốc độ CPU:** trung vị **`p50 = 28,24 ms/ảnh`** (< SLA `30 ms`).
    - *Ghi chú phân tích:* Với điều kiện giảm tương phản nặng kèm mờ (`×0,28`, `r=2,2`), phương sai Laplacian giảm theo bình phương nên `98%` bị chặn an toàn — gợi mở hướng chuẩn hóa sắc nét theo độ tương phản.
  - Hình chèn: `reports/charts/dat_quality_gate_benchmark.png`

- **Cột phải — Thực nghiệm đối chứng `B1` vs `E1` (cùng siêu tham số `E2`, hoàn tất ~91 phút/mô hình):**
  - Backbone: `Qwen2.5-VL-3B-Instruct`, QLoRA 4-bit (`r=16, α=32, lr=2e-4, epochs=2, image_only, decoding=balanced`).
  - Biểu đồ loss: `reports/charts/dat_b1_e1_loss.png` *(lưu ý khoa học: `val_loss` thô của `B1` thấp hơn `0,8132 vs 0,8742` vì tập val thô dính 3 mẫu lặp + boilerplate dễ đoán, nhưng khi chấm Test thì `E1` thắng mọi chỉ số!)*.

| Exp | ROUGE-L | BLEU-4 | CIDEr-D | BERTScore | Ent. F1 | OCR Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Zero-Shot *(Tài/Bản)* | 14,12 | 4,11 | 0,256 | 84,02 | 27,66 | 47,90 |
| **`B1` Raw QLoRA *(Đạt)*** | 26,98 | 14,99 | 0,823 | 88,07 | 46,24 | 61,76 |
| **`E1` Cleaned QLoRA *(Đạt)*** | **28,04** | **16,79** | **0,943** | **88,30** | **48,98** | **63,13** |
| `E2` Grounded *(Bản)* | 27,00 | 16,57 | 0,895 | 88,14 | 43,53 | 55,15 |
| `E3` Qwen2-VL-2B *(Bản)* | 23,23 | 9,36 | 0,384 | 87,50 | 47,63 | 42,51 |

### Ghi chú thuyết trình (~55 giây)
> *"Trước khi ảnh đi vào OCR và VLM, QualityGatePlugin lọc ảnh lỗi ngay trên CPU với trung vị 28,2 ms, đạt 0% chặn nhầm trên 1.629 ảnh thật và 100% F1 trên 600 mẫu lỗi nặng. Trên bảng Ablation 5 bậc, chỉ riêng bước fine-tune QLoRA (B0→B1) đã tăng gấp 3,2 lần CIDEr-D (0,256→0,823) và +18,6 điểm Entity F1. Đặc biệt, khi làm sạch dữ liệu giữ nguyên toàn bộ siêu tham số (B1→E1), mô hình tăng đồng loạt trên mọi thước đo: ROUGE-L 28,04, BLEU-4 16,79, CIDEr-D 0,943, BERTScore 88,30 và Entity F1 48,98 (tăng +10,9 điểm trên Picture Book!), đồng thời giảm lặp 4-gram và giảm 7,6% độ trễ suy luận."*
