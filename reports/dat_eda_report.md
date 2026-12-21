# Track A (Đạt) — EDA & Data Quality Audit Report

> Báo cáo kiểm định toàn bộ **14 cuốn sách (1.417 trang, 1.629 hình minh họa `figure_detail`)** và đóng băng `data/manifest.jsonl` theo **Book-Level Split (0 rò rỉ sách)**, khớp 100% với `outputs/ocr_cache_all.json` (Sang) và `B0/E2/E3` (Bản).

## 1. Tổng Quan Bộ Dữ Liệu (`Dataset/`)

| Thuộc tính | Giá trị thực tế |
| :--- | :--- |
| Tổng số đầu sách | **14 cuốn** (10 *Picture Book* + 4 *SGK*) |
| Tổng số trang JSONL | **1417 trang** (`caption_short`: 1417, `caption_detail`: 1417, `text_in_image`: 1339) |
| Tổng số ảnh crop (`figure_detail`) | **1629 ảnh** (*Picture Book*: 1131, *SGK*: 498) |
| Ảnh có chữ OCR (Track C cache) | **516 ảnh (31.68%)** |
| Độ dài `text_in_image` (ngữ cảnh trang) | Trung bình **160.67 từ**, trung vị **92.0 từ** |
| Độ phân giải ảnh (W × H) | Trung vị **867 × 755 px** (min side < 200 px: **55** ảnh; < 100 px: **32** ảnh) |

## 2. Phân Chia Tập `Train / Val / Test` Theo Đầu Sách (Book-Level Split)

| Split | Số cuốn | Picture Book | SGK | Tổng số ảnh | Tỷ lệ | Has OCR | Degenerate | Đầu sách |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `train` | 10 | 920 | 263 | **1183** | 72.62% | 349 | 1 | Co Lau Van Thang Vuong, Lich Su va Dia Li 6, Lich Su va Dia Li 8, Nhuy Kieu Tuong Quan Ba Trieu, Nuoc Dai Viet, Nuoc Van Xuan, Thang Long Buoi Dau, Vua Le Dai Hanh, Xay Dang Nha Ly, Y Lan Nguyen Phi |
| `val` | 2 | 115 | 95 | **210** | 12.89% | 73 | 3 | Lich Su va Dia Li 7, Ly Thuong Kiet |
| `test` | 2 | 96 | 140 | **236** | 14.49% | 94 | 0 | Hai Ba Trung, Lich Su va Dia Li 9 |

## 3. Thống Kê Chi Tiết Theo Từng Đầu Sách (14 Cuốn)

| Cuốn sách | Loại | Split | Trang | Hình | Has OCR | TB từ (Raw) | Trung vị (Raw) | Lặp/Degen | Markdown | Preamble | Anachronism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Co Lau Van Thang Vuong | Picture Book | `train` | 107 | 118 | 24 | 344.8 | 354.0 | 0 | 114 | 86 | 3 |
| Hai Ba Trung | Picture Book | `test` | 95 | 96 | 27 | 378.7 | 384.0 | 0 | 95 | 88 | 2 |
| Lich Su va Dia Li 6 | SGK | `train` | 87 | 170 | 97 | 265.8 | 254.0 | 0 | 125 | 39 | 0 |
| Lich Su va Dia Li 7 | SGK | `val` | 87 | 95 | 49 | 414.3 | 310.0 | 3 | 78 | 41 | 0 |
| Lich Su va Dia Li 8 | SGK | `train` | 84 | 93 | 47 | 321.6 | 320.0 | 0 | 90 | 36 | 0 |
| Lich Su va Dia Li 9 | SGK | `test` | 108 | 140 | 67 | 335.9 | 365.0 | 0 | 128 | 86 | 0 |
| Ly Thuong Kiet | Picture Book | `val` | 115 | 115 | 24 | 359.5 | 379.0 | 0 | 109 | 90 | 1 |
| Nhuy Kieu Tuong Quan Ba Trieu | Picture Book | `train` | 87 | 89 | 9 | 354.6 | 359.0 | 0 | 88 | 82 | 3 |
| Nuoc Dai Viet | Picture Book | `train` | 107 | 118 | 32 | 344.7 | 335.5 | 0 | 115 | 92 | 1 |
| Nuoc Van Xuan | Picture Book | `train` | 88 | 89 | 18 | 337.6 | 338.0 | 0 | 87 | 66 | 1 |
| Thang Long Buoi Dau | Picture Book | `train` | 115 | 133 | 40 | 319.0 | 330.0 | 0 | 121 | 91 | 5 |
| Vua Le Dai Hanh | Picture Book | `train` | 107 | 126 | 27 | 342.1 | 345.5 | 0 | 120 | 102 | 1 |
| Xay Dang Nha Ly | Picture Book | `train` | 115 | 121 | 26 | 381.1 | 343.0 | 1 | 115 | 82 | 2 |
| Y Lan Nguyen Phi | Picture Book | `train` | 115 | 126 | 29 | 342.5 | 343.5 | 0 | 122 | 105 | 3 |

## 4. Độ Dài Caption & Tỷ Lệ Lặp Trước / Sau Làm Sạch

| Chỉ số | Min | P25 | Median | Mean | P75 | P95 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw words | 55.0 | 286.0 | **344.0** | **341.9** | 393.0 | 453.6 | **6416.0** |
| Cleaned words | 32.0 | 266.0 | **326.0** | **311.57** | 372.0 | 419.6 | **450.0** |
| 4-gram rep (Raw) | 0.0 | 0.02 | 0.04 | 0.05 | 0.06 | 0.12 | 0.98 |
| 4-gram rep (Cleaned) | 0.0 | 0.02 | 0.04 | 0.04 | 0.06 | 0.11 | 0.38 |

## 5. Kiểm Định Các Lỗi Chất Lượng Dữ Liệu Thực Tế

- **Degenerate Repetition / Quá dài (>850 từ hoặc lặp 4-gram > 0.42):** **4** mẫu `figure_detail` (cùng `1` `caption_short` và `3` `caption_detail` cấp trang vượt 850 từ).
- **Nhiễu định dạng Markdown (`**`, `*`, `#`, bullet):** **1507 / 1629 (92.51%)** mẫu.
- **Lời mở đầu thừa kiểu AI (`Dưới đây là...`, `Chắc chắn rồi...`):** **1086 / 1629 (66.67%)** mẫu.
- **Cảnh báo ảo giác lịch sử / sai chữ viết (rule-based trên sách tiền thuộc địa):** **22** mẫu.
- **Lỗi tên riêng / chính tả OCR điển hình:** {"Hải Bà Trưng (misspelled)": 0, "Tô Đinh (missing tone)": 0, "Báo Trẻ (wrong publisher)": 0}.

### 5.1. Danh sách toàn bộ mẫu Degenerate (`figure_detail`)

| Sample ID | Book | Split | Raw Words | Clean Words | Rep-4g Raw | Lý do |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Xay_Dang_Nha_Ly__figure_page24_0` | Xay Dang Nha Ly | `train` | 6416 | 163 | 0.9553 | `excessive_length_6416w` |
| `Lich_Su_va_Dia_Li_7__figure_page20_0` | Lich Su va Dia Li 7 | `val` | 4217 | 221 | 0.9301 | `excessive_length_4217w` |
| `Lich_Su_va_Dia_Li_7__figure_page63_0` | Lich Su va Dia Li 7 | `val` | 3574 | 129 | 0.9473 | `excessive_length_3574w` |
| `Lich_Su_va_Dia_Li_7__figure_page64_0` | Lich Su va Dia Li 7 | `val` | 3304 | 32 | 0.9758 | `excessive_length_3304w` |

### 5.2. Ví dụ điển hình về ảo giác lịch sử trong nhãn gốc (`Hai_Ba_Trung__figure_page2_0`)

- **OCR thực tế từ Track C:** `LỊCH SỬ. VIỆT NAM. BẰNG TRANH. TẬP 6: HAI BÀ TRƯNG`
- **Cờ cảnh báo tự động:** `['modern_anachronism:kháng chiến chống pháp']`
- **Trích đoạn nhãn gốc (`caption_raw`):** > Hình ảnh là một biểu tượng tròn, có màu trắng chủ đạo, với các họa tiết trang trí phức tạp xung quanh. Trung tâm của biểu tượng là dòng chữ màu đen lớn, in đậm, với nội dung:  **LICH SU** **VIET NAM** **BĂNG TRANH** **TẬP 6: HAI BÀ TRƯNG**  Họa tiết xung quanh biểu tượng là một vòng tròn lớn được bao bọc bởi một dải trang trí hình xoắn ốc, với các hình ảnh nhỏ, có vẻ như là các con vật, tượng trưng cho các triều đại ...

## 6. Biểu Đồ Đã Xuất

- `reports/charts/dat_dataset_split_and_books.png` — Phân bố 14 đầu sách theo `Train/Val/Test` & độ phủ OCR.
- `reports/charts/dat_caption_length_and_defects.png` — Phân bố độ dài caption (Raw vs Cleaned) & tỷ lệ lỗi theo loại sách.
