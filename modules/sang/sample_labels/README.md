# Bộ 30 Ảnh Nhãn Thực Tế (Track C — Sang)

Theo kế hoạch ở `TEAM_ROLES.md`, Sang cần thu thập và chấm định lượng (`CER`, `Word Accuracy`, `Latency`) trên **30 ảnh chụp thực tế**.

## 1. Gợi ý chia 30 ảnh cho đẹp số liệu báo cáo
- **15 ảnh nhãn / vỉ / hộp thuốc:** Paracetamol, Vitamin C, thuốc nhỏ mắt, siro ho... (có cả ảnh thẳng rõ và ảnh hơi nghiêng / ánh sáng trong phòng).
- **8 ảnh chai nước / thực phẩm đóng hộp:** Tên sản phẩm, dung tích (`500ml`), hạn sử dụng (`HSD`).
- **4 ảnh biển báo / bảng chỉ dẫn / nút thang máy:** Ví dụ *"Lối ra"*, *"Cấm hút thuốc"*, *"Nhà vệ sinh"*.
- **3 ảnh tiền giấy / hóa đơn / thẻ:** Kiểm tra đọc số mệnh giá hoặc tổng tiền.

## 2. Quy trình 3 bước cực nhanh
1. Chụp 30 ảnh bằng điện thoại rồi copy tất cả vào thư mục:
   `modules/sang/sample_labels/images/`
   *(Không commit ảnh nặng lên Git sau này nếu kích thước lớn — chỉ giữ kích thước vừa phải hoặc lưu trên Google Drive để chạy Colab).*
2. Chạy script tự động tạo khung JSON cho tất cả ảnh vừa chép:
   ```bash
   python modules/sang/prepare_labels.py
   ```
3. Mở `modules/sang/sample_labels/ground_truth.json` (xóa 2 dòng ví dụ ban đầu nếu không dùng) và điền chữ đúng vào trường `"ground_truth"` cho từng ảnh.
4. Lên Google Colab chạy Cell 7 để xuất báo cáo CSV & JSON vào `reports/`:
   ```bash
   python modules/sang/eval_ocr_tts.py --gt-json modules/sang/sample_labels/ground_truth.json --img-dir modules/sang/sample_labels/images
   ```
