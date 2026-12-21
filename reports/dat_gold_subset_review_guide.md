# Hướng Dẫn Hiệu Đính Tay `data/gold_test_subset.jsonl` (60 Mẫu Test Phân Tầng)

> **Phân bổ:** **60 mẫu** rút từ tập `Test` (236 ảnh): **30 Picture Book** (*Hai Bà Trưng*) + **30 SGK** (*Lịch sử & Địa lí 9*), trong đó có **31 ảnh có chữ OCR** và **2 mẫu bị cờ cảnh báo ảo giác lịch sử**.
> Mỗi thành viên phụ trách **15 mẫu (~15 phút)**. Chỉ cần sửa trực tiếp trường `caption_gold` nếu phát hiện sai lịch sử / sai tên riêng / sai số liệu OCR, sau đó đổi `review_status` thành `"verified"`.

## Quy Trình Kiểm Tra Nhanh (3 Câu Hỏi)
1. **Đúng chữ trên ảnh?** Đối chiếu cột `ocr_text` & mở file ảnh kiểm tra tên sách, nhân vật, năm, số liệu biểu đồ.
2. **Có ảo giác lịch sử?** Xóa/sửa các câu bịa thời kỳ (VD: *kháng chiến chống Pháp* trên bìa *Hai Bà Trưng*, nhầm chữ Quốc ngữ thành chữ Hán).
3. **Sạch định dạng nghe TTS?** Không để sót `**`, `#`, lời mở đầu AI, hoặc câu lặp vô tận.

## Thành viên: **Dat** (15 mẫu)

| # | Priority | Sample ID | Loại | Has OCR | Cờ / OCR trích yếu | Đường dẫn ảnh |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `high` | `Hai_Ba_Trung__figure_page2_0` | Picture Book | Yes | **FLAG:** `modern_anachronism:kháng chiến chống pháp` · OCR: LỊCH SỬ. VIỆT NAM. BẰNG TRANH. TẬP 6: HAI BÀ TRƯNG | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page2_0.png` |
| 2 | `high` | `Hai_Ba_Trung__figure_page25_0` | Picture Book | Yes | OCR: Collining | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page25_0.png` |
| 3 | `high` | `Hai_Ba_Trung__figure_page49_0` | Picture Book | Yes | OCR: Một cánh quân dưới sự chỉ huy của Ả Lã, Nàng Đê vốn nổi dậy  | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page49_0.png` |
| 4 | `high` | `Hai_Ba_Trung__figure_page81_0` | Picture Book | Yes | OCR: Dọc đường quân Hán phải đào sông khoét núi làm đường tiến qu | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page81_0.png` |
| 5 | `high` | `Lich_Su_va_Dia_Li_9__figure_page101_1` | SGK | Yes | OCR: Til | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page101_1.png` |
| 6 | `high` | `Lich_Su_va_Dia_Li_9__figure_page35_0` | SGK | Yes | OCR: Bài 9 | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page35_0.png` |
| 7 | `high` | `Lich_Su_va_Dia_Li_9__figure_page65_0` | SGK | Yes | OCR: HÀ GIANG. S Chợ Rã. Chiêm Hoá Chợ Đồng. OCAO BẰNG. Ngân Sơn. | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page65_0.png` |
| 8 | `high` | `Lich_Su_va_Dia_Li_9__figure_page91_0` | SGK | Yes | OCR: Bài 19 | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page91_0.png` |
| 9 | `normal` | `Hai_Ba_Trung__figure_page19_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page19_0.png` |
| 10 | `normal` | `Hai_Ba_Trung__figure_page51_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page51_0.png` |
| 11 | `normal` | `Hai_Ba_Trung__figure_page6_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page6_0.png` |
| 12 | `normal` | `Hai_Ba_Trung__figure_page93_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page93_0.png` |
| 13 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page25_1` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page25_1.png` |
| 14 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page49_1` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page49_1.png` |
| 15 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page71_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page71_0.png` |

## Thành viên: **Ban** (15 mẫu)

| # | Priority | Sample ID | Loại | Has OCR | Cờ / OCR trích yếu | Đường dẫn ảnh |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `high` | `Hai_Ba_Trung__figure_page92_1` | Picture Book | Yes | **FLAG:** `script_hallucination:viết bằng chữ hán` · OCR: 1 | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page92_1.png` |
| 2 | `high` | `Hai_Ba_Trung__figure_page30_0` | Picture Book | Yes | OCR: int | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page30_0.png` |
| 3 | `high` | `Hai_Ba_Trung__figure_page52_0` | Picture Book | Yes | OCR: Bất chọt có tiếng trống đồng vang rền từ bốn phía thành Luy  | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page52_0.png` |
| 4 | `high` | `Hai_Ba_Trung__figure_page88_1` | Picture Book | Yes | OCR: R | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page88_1.png` |
| 5 | `high` | `Lich_Su_va_Dia_Li_9__figure_page106_0` | SGK | Yes | OCR: CL | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page106_0.png` |
| 6 | `high` | `Lich_Su_va_Dia_Li_9__figure_page42_0` | SGK | Yes | OCR: UNANOSE | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page42_0.png` |
| 7 | `high` | `Lich_Su_va_Dia_Li_9__figure_page70_2` | SGK | Yes | OCR: PHÂN KHU BẮC. ĐỘI ĐỘC LẬP. BẢN KÉO. ĐỒI HIM LAM. D1. MƯỜNG T | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page70_2.png` |
| 8 | `high` | `Lich_Su_va_Dia_Li_9__figure_page97_0` | SGK | Yes | OCR: x. CEREMONY FOR THE ADMISSION. JOF THE KINGOO TOF CAMBONASEA | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page97_0.png` |
| 9 | `normal` | `Hai_Ba_Trung__figure_page28_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page28_0.png` |
| 10 | `normal` | `Hai_Ba_Trung__figure_page57_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page57_0.png` |
| 11 | `normal` | `Hai_Ba_Trung__figure_page72_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page72_0.png` |
| 12 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page106_2` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page106_2.png` |
| 13 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page2_1` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page2_1.png` |
| 14 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page57_1` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page57_1.png` |
| 15 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page80_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page80_0.png` |

## Thành viên: **Sang** (15 mẫu)

| # | Priority | Sample ID | Loại | Has OCR | Cờ / OCR trích yếu | Đường dẫn ảnh |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `high` | `Hai_Ba_Trung__figure_page16_0` | Picture Book | Yes | OCR: Mê Linh vốn là đất cũ của các vua Hùng (nay thuộc Hà Nội) có | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page16_0.png` |
| 2 | `high` | `Hai_Ba_Trung__figure_page34_0` | Picture Book | Yes | OCR: NGUY. Ngoài vùng đất Mê Linh, lời hiệu triệu khởi nghĩa của  | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page34_0.png` |
| 3 | `high` | `Hai_Ba_Trung__figure_page70_0` | Picture Book | Yes | OCR: HINH | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page70_0.png` |
| 4 | `high` | `Hai_Ba_Trung__figure_page92_0` | Picture Book | Yes | OCR: 1114. HA | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page92_0.png` |
| 5 | `high` | `Lich_Su_va_Dia_Li_9__figure_page19_0` | SGK | Yes | OCR: KHÔNG THANH CÔNG CUNG THÀNH NHÂN | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page19_0.png` |
| 6 | `high` | `Lich_Su_va_Dia_Li_9__figure_page46_1` | SGK | Yes | OCR: KIN | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page46_1.png` |
| 7 | `high` | `Lich_Su_va_Dia_Li_9__figure_page78_0` | SGK | Yes | OCR: XUAN THANG LỢI. a | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page78_0.png` |
| 8 | `high` | `Lich_Su_va_Dia_Li_9__figure_page9_0` | SGK | Yes | OCR: Famer Pure In Omia | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page9_0.png` |
| 9 | `normal` | `Hai_Ba_Trung__figure_page36_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page36_0.png` |
| 10 | `normal` | `Hai_Ba_Trung__figure_page60_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page60_0.png` |
| 11 | `normal` | `Hai_Ba_Trung__figure_page78_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page78_0.png` |
| 12 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page10_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page10_0.png` |
| 13 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page33_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page33_0.png` |
| 14 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page63_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page63_0.png` |
| 15 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page93_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page93_0.png` |

## Thành viên: **Tai** (15 mẫu)

| # | Priority | Sample ID | Loại | Has OCR | Cờ / OCR trích yếu | Đường dẫn ảnh |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `high` | `Hai_Ba_Trung__figure_page22_0` | Picture Book | Yes | OCR: Trong một lần cùng cha sang thăm đáp lễ quan Lạc tướng Mê Li | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page22_0.png` |
| 2 | `high` | `Hai_Ba_Trung__figure_page38_0` | Picture Book | Yes | OCR: R | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page38_0.png` |
| 3 | `high` | `Hai_Ba_Trung__figure_page7_0` | Picture Book | Yes | OCR: GIAO CHỈ Sông Hóng. PHONG KHÊ. Song Đả MÊ LỊNH LONG BIÊN. LU | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page7_0.png` |
| 4 | `high` | `Hai_Ba_Trung__figure_page97_0` | Picture Book | Yes | OCR: 15 1424 | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page97_0.png` |
| 5 | `high` | `Lich_Su_va_Dia_Li_9__figure_page1_0` | SGK | Yes | OCR: Bài 1 | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page1_0.png` |
| 6 | `high` | `Lich_Su_va_Dia_Li_9__figure_page55_0` | SGK | Yes | OCR: Bài 13 | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page55_0.png` |
| 7 | `high` | `Lich_Su_va_Dia_Li_9__figure_page86_0` | SGK | Yes | OCR: VIỆT NAM | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page86_0.png` |
| 8 | `normal` | `Hai_Ba_Trung__figure_page12_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page12_0.png` |
| 9 | `normal` | `Hai_Ba_Trung__figure_page44_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page44_0.png` |
| 10 | `normal` | `Hai_Ba_Trung__figure_page66_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page66_0.png` |
| 11 | `normal` | `Hai_Ba_Trung__figure_page85_0` | Picture Book | No | *(chỉ hình ảnh)* | `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page85_0.png` |
| 12 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page17_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page17_0.png` |
| 13 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page39_0` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page39_0.png` |
| 14 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page6_1` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page6_1.png` |
| 15 | `normal` | `Lich_Su_va_Dia_Li_9__figure_page99_2` | SGK | No | *(chỉ hình ảnh)* | `Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page99_2.png` |
