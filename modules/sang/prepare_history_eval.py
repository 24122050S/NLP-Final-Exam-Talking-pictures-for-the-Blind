"""Extract a real-world 55-figure Vietnamese History benchmark pack from `Dataset/` or the ZIP archive.

Creates `modules/sang/history_eval_samples/` containing:
- 55 visually-verified real Vietnamese History figures spanning all 14 books in `Dataset/`
  across 5 categories: timelines (17), concept/org diagrams (10), charts (6),
  historical maps (7), and book covers/emblems (11) — plus legacy 4 categories mapped cleanly.
- 55+ real History `figure_detail` captions across all 14 books to evaluate
  Markdown/preamble cleaning, historical term normalization, 3-tier word budgets, and Edge-TTS.

Usage:
    python modules/sang/prepare_history_eval.py
    python modules/sang/prepare_history_eval.py --dataset-dir Dataset
    python modules/sang/prepare_history_eval.py --zip-path "Dataset- History-*.zip"
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "history_eval_samples"
IMAGES_DIR = OUT_DIR / "images"
MANIFEST_PATH = OUT_DIR / "history_ground_truth.json"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"

# 55 visually-verified real Vietnamese History figures spanning all 14 books in Dataset/
CURATED_OCR_FIGURES: List[Dict[str, str]] = [
    # --- Original 10 curated figures (preserved 100% for backward comparability) ---
    {
        "id": "hist_01",
        "out_name": "hist_01_timeline_tcn.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page8_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": "Chúa Giê-su ra đời Trước Công nguyên Công nguyên 2000 1000 1 1000 2000",
    },
    {
        "id": "hist_02",
        "out_name": "hist_02_dai_hoi_nhan_dan.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page40_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "org_chart",
        "ground_truth": "ĐẠI HỘI NHÂN DÂN Bầu ra Hội đồng 500 người Toà án 6 000 thẩm phán Hội đồng 10 tư lệnh",
    },
    {
        "id": "hist_03",
        "out_name": "hist_03_cai_cach_ton_giao.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page14_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "NỘI DUNG CẢI CÁCH TÔN GIÁO Phê phán những hành vi không chuẩn mực của Giáo hoàng "
            "Chỉ trích mạnh mẽ những giáo lí giả dối của Giáo hội "
            "Đòi bãi bỏ những hủ tục lễ nghi phiền toái "
            "Ủng hộ việc làm giàu của giai cấp tư sản"
        ),
    },
    {
        "id": "hist_04",
        "out_name": "hist_04_trung_quoc_an_do.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page16_2.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Triều Nguyên 1271 1368 618 907 960 1279 1644 1911 Triều Đường Triều Tống Triều Minh Triều Thanh "
            "Trung Quốc Ấn Độ Vương triều Gúp-ta Thế kỉ VII XII bị chia xẻ và ngoại tộc xâm nhập "
            "Vương triều Đê-li Vương triều Mô-gôn 320 500 606 648 1206 1526 Giữa TK XIX Vương triều Hác-sa"
        ),
    },
    {
        "id": "hist_05",
        "out_name": "hist_05_my_doc_lap.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page4_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "12 1773 7 1776 10 1781 Nhân dân cảng Bô-xtơn tấn công ba tàu chở chè của Anh "
            "Hợp chúng quốc Mỹ được thành lập Chiến thắng I-oóc-tao Chiến tranh kết thúc "
            "Chiến tranh bùng nổ Chiến thắng Xa-ra-tô-ga bước ngoặt của cuộc chiến tranh "
            "Kí Hiệp ước Véc-xai Anh công nhận nền độc lập của 13 thuộc địa 4 1775 10 1777 1783"
        ),
    },
    {
        "id": "hist_06",
        "out_name": "hist_06_ww1_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page47_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "1914 Giai đoạn thứ nhất 1916 Giai đoạn thứ hai 11 1918 "
            "Đức tuyên chiến với Nga sau đó là Pháp Diễn ra chủ yếu ở châu Âu "
            "Mỹ tham chiến cùng phe Hiệp ước Nga rút khỏi chiến tranh "
            "Đức đầu hàng Chiến tranh kết thúc"
        ),
    },
    {
        "id": "hist_07",
        "out_name": "hist_07_chart_1876_1914_a.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page40_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "chart",
        "ground_truth": "Triệu km2 Triệu người 15 60 55,5 12 50 10,6 40 9 30 6 20 3 10 0,9 6,0 0 1876 1914 Năm Diện tích Dân số",
    },
    {
        "id": "hist_08",
        "out_name": "hist_08_chart_1876_1914_b.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page39_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "chart",
        "ground_truth": "Triệu km2 Triệu người 40 400 393,5 33,5 30 300 251,9 22,5 20 200 10 100 0 1876 1914 Năm Diện tích Dân số",
    },
    {
        "id": "hist_09",
        "out_name": "hist_09_chart_gdp.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page95_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "GDP tỉ USD 2 000 1 810 1 500 1 140 1 000 576 500 330 0 1991 2000 2010 2021 Năm",
    },
    {
        "id": "hist_10",
        "out_name": "hist_10_ly_thuong_kiet_map.png",
        "zip_path": "Dataset/Ly Thuong Kiet/Ly Thuong Kiet_Crop/figure_page48_0.png",
        "jsonl_path": "Dataset/Ly Thuong Kiet/LSVNBT_T.18.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "TỐNG HOÀNH SƠN UNG CHÂU QUẢNG NGUYÊN LƯU KỶ THÁI BÌNH MÔN HOÀNG KIM MẢN "
            "TƯ MINH VĨNH BÌNH THIÊN LONG KHÂM CHÂU THÂN CẢNH PHÚC CỔ VẠN LIÊM CHÂU "
            "ĐẠI VIỆT QUAN LANG VI THỦ AN TÔ MẬU VĨNH AN LÝ THƯỜNG KIỆT THIÊN ĐỨC "
            "THĂNG LONG SÔNG HỒNG BIỂN ĐÔNG CHÚ THÍCH Quân Lý Thường Kiệt tấn công "
            "Quân Tôn Đản tấn công Thành quân Tống Trạm quân Tống Tướng Lý Sông Đường biên giới ngày nay"
        ),
    },
    # --- Expanded 45 visually-verified figures across all 14 books (total = 55) ---
    {
        "id": "hist_11",
        "out_name": "hist_11_hy_lap_la_ma.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page37_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Thời kì thành bang Thời kì Hy Lạp hoá Hy Lạp bị La Mã thôn tính VIII TCN IV TCN 30 TCN "
            "HY LẠP X TCN V TCN CN V LA MÃ 753 TCN 510 TCN 27 TCN 476 "
            "Thời kì vương chính Thời kì cộng hoà Thời kì đế chế Đế chế Tây La Mã bị tiêu diệt"
        ),
    },
    {
        "id": "hist_12",
        "out_name": "hist_12_quoc_gia_so_ki.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page43_2.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Thời tiền sử Từ VII TCN Hình thành các quốc gia sơ kì "
            "Từ VII Hình thành các vương quốc phong kiến X TCN V TCN CN V"
        ),
    },
    {
        "id": "hist_13",
        "out_name": "hist_13_an_do_co_dai.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page27_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Khởi đầu nền văn minh sông Ấn 600 TCN Mở đầu Vương quốc Ma-ga-đa "
            "185 TCN Vương triều Mô-ri-a bị lật đổ Ấn Độ bị chia rẽ "
            "2500 TCN 2000 TCN 1500 TCN 1000 TCN 500 TCN CN "
            "Khởi đầu nền văn minh sông Hằng 321 TCN Thành lập Vương triều Mô-ri-a"
        ),
    },
    {
        "id": "hist_14",
        "out_name": "hist_14_kim_loai_co_dai.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page17_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Người Tây Á và Ai Cập đã biết dùng đồng đỏ "
            "Cư dân nhiều nơi đã biết dùng đồng thau "
            "Con người biết chế tạo các công cụ bằng sắt "
            "Khoảng 3500 năm TCN Khoảng 2000 năm TCN Khoảng cuối thiên niên kỉ II đầu thiên niên kỉ I TCN"
        ),
    },
    {
        "id": "hist_15",
        "out_name": "hist_15_ai_cap_luong_ha.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page22_3.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Tảo vương quốc Cổ vương quốc Trung vương quốc Tân vương quốc Hậu kì vương quốc "
            "Giữa thế kỉ I TCN Bị La Mã xâm lược XXXII TCN XXVII TCN XXI TCN XVIII TCN XVI TCN XI TCN "
            "AI CẬP CỔ ĐẠI 3500 TCN 3000 TCN 2500 TCN 2000 TCN 1500 TCN 1000 TCN 500 TCN LƯỠNG HÀ "
            "3000 TCN Nhà nước thành bang của người Xu-me hình thành "
            "1792 TCN Bắt đầu thời kì trị vì của vua Ha-mu-ra-bi 539 TCN Ba Tư xâm lược"
        ),
    },
    {
        "id": "hist_16",
        "out_name": "hist_16_khoi_nghia_lam_son.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page70_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "timeline",
        "ground_truth": (
            "1407 Quân Minh đặt ách thống trị 1416 Hội thề Lũng Nhai 10 1427 Chiến thắng Chi Lăng Xương Giang "
            "Lê Lợi xưng Bình Định vương 1418 Chiến thắng Tốt Động Chúc Động 11 1426 "
            "Vương triều Lê sơ thành lập 4 1428"
        ),
    },
    {
        "id": "hist_17",
        "out_name": "hist_17_vuong_quoc_dna.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page27_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "timeline",
        "ground_truth": (
            "VII Giai đoạn hình thành và phát triển của các vương quốc phong kiến "
            "XVI Bắt đầu quá trình suy vong của các vương quốc phong kiến V X XV XIX"
        ),
    },
    {
        "id": "hist_18",
        "out_name": "hist_18_cach_mang_phap.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page7_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Quần chúng tấn công chiếm pháo đài nhà tù Ba-xti "
            "Quốc hội thông qua Tuyên ngôn Nhân quyền và Dân quyền "
            "10 8 1792 2 6 1793 Tư sản phản cách mạng đảo chính cách mạng thoái trào và kết thúc "
            "14 7 1789 26 8 1789 Giai đoạn 2 Lật đổ chế độ phong kiến thành lập nền cộng hoà đầu tiên "
            "27 7 1794 Giai đoạn 3 Nền chuyên chính dân chủ cách mạng Gia-cô-banh Giai đoạn 1"
        ),
    },
    {
        "id": "hist_19",
        "out_name": "hist_19_phong_trao_tay_son.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page29_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Dựng cờ khởi nghĩa Đánh tan quân Xiêm Triều Lê sụp đổ Nguyễn Huệ lên ngôi hoàng đế "
            "1777 1786 1789 1771 1785 1788 "
            "Lật đổ chính quyền chúa Nguyễn Lật đổ chính quyền chúa Trịnh Đại phá quân Thanh"
        ),
    },
    {
        "id": "hist_20",
        "out_name": "hist_20_khoa_hoc_tk18_19.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page50_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "Đầu thế kỉ XVIII Giữa thế kỉ XVIII Giữa thế kỉ XIX "
            "Thuyết vạn vật hấp dẫn của I Niu-tơn Vật lí "
            "Định luật bảo toàn và chuyển hoá năng lượng của M Lô-mô-nô-xốp Vật lí và Hoá học "
            "Thuyết tiến hoá của S Đác-uyn Sinh học"
        ),
    },
    {
        "id": "hist_21",
        "out_name": "hist_21_asean_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page54_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Tổ chức còn non trẻ hợp tác giữa các thành viên còn lỏng lẻo chưa có vị thế trên trường quốc tế "
            "Quan hệ giữa các nước Đông Dương và ASEAN dần được cải thiện tạo điều kiện cho việc mở rộng ASEAN giai đoạn sau "
            "8 1967 2 1976 1984 7 1991 Thành lập ASEAN Tuyên bố Ba-li về sự hoà hợp ASEAN "
            "Bru-nây gia nhập ASEAN Tuyên bố Hội nghị Ngoại trưởng ASEAN về vấn đề Cam-pu-chia"
        ),
    },
    {
        "id": "hist_22",
        "out_name": "hist_22_dien_bien_phu_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page70_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Đợt 1 từ ngày 13 3 đến ngày 17 3 1954 Đợt 2 từ ngày 30 3 đến 26 4 1954 Đợt 3 từ ngày 1 5 đến ngày 7 5 1954 "
            "Tiêu diệt cứ điểm Him Lam và toàn bộ phân khu Bắc "
            "Tiến công các cứ điểm phía đông phân khu Trung tâm "
            "Tiến công và kiểm soát sân bay Mường Thanh hạn chế việc tiếp viện của quân Pháp "
            "Tiến đánh các cứ điểm của phân khu Trung tâm và phân khu Nam "
            "17 giờ 30 phút ngày 7 5 Tướng Đờ Ca-xtơ-ri cùng toàn bộ Bộ Tham mưu của Pháp phải đầu hàng"
        ),
    },
    {
        "id": "hist_23",
        "out_name": "hist_23_ly_tran_ho_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page44_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "timeline",
        "ground_truth": (
            "1009 Nhà Lý thành lập 1258 Kháng chiến lần thứ nhất chống quân Mông Cổ "
            "1287 1288 Kháng chiến lần thứ ba chống quân Nguyên "
            "Kháng chiến chống Tống 1075 1077 Nhà Trần thành lập 1226 "
            "Kháng chiến lần thứ hai chống quân Nguyên 1285 Nhà Hồ thành lập 1400"
        ),
    },
    {
        "id": "hist_24",
        "out_name": "hist_24_nha_nuoc_van_lang.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page54_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "org_chart",
        "ground_truth": (
            "Trung ương Hùng Vương Lạc hầu Bộ Lạc tướng Bộ Lạc tướng "
            "Chiềng chạ Bồ chính Chiềng chạ Bồ chính Chiềng chạ Bồ chính"
        ),
    },
    {
        "id": "hist_25",
        "out_name": "hist_25_lanh_chua_nong_no.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page3_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "Quý tộc thị tộc người Giéc-man Chiếm nhiều ruộng đất của chủ nô La Mã Được phong tước vị "
            "Lãnh chúa phong kiến Được giữ lại ruộng đất Quý tộc La Mã quy thuận chính quyền mới "
            "Lãnh chúa chi phối mọi mặt đời sống nông nô Nông nô nhận ruộng và nộp tô thuế cho lãnh chúa "
            "Nô lệ Được giải phóng Nông nô Mất ruộng đất Nông dân tự do"
        ),
    },
    {
        "id": "hist_26",
        "out_name": "hist_26_bo_may_le_so.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page76_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "org_chart",
        "ground_truth": (
            "HOÀNG ĐẾ Các cơ quan trung ương Trung ương "
            "Đạo Thừa tuyên Đô ti Thừa ti Hiến ti Phủ Huyện châu Xã sách động Địa phương"
        ),
    },
    {
        "id": "hist_27",
        "out_name": "hist_27_khoi_nghia_bac_thuoc.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page63_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "HAI BÀ TRƯNG Năm 40 43 Đánh đuổi chính quyền đô hộ nhà Hán lên ngôi vua dựng quyền tự chủ "
            "BÀ TRIỆU Năm 248 Khởi nghĩa từ Cửu Chân lan ra Giao Chỉ khiến toàn thể Châu Giao đều chấn động "
            "LÝ BÍ TRIỆU QUANG PHỤC Năm 542 602 Giành chính quyền xưng hoàng đế đặt tên nước là Vạn Xuân "
            "MAI THÚC LOAN Năm 713 722 Chiếm phủ thành An Nam được 32 châu quanh vùng và nhân dân Chăm-pa Chân Lạp hưởng ứng "
            "PHÙNG HƯNG Cuối thế kỉ VIII Chiếm phủ Tống Bình giành quyền tự chủ trong vài năm được tôn xưng là Bố Cái Đại Vương"
        ),
    },
    {
        "id": "hist_28",
        "out_name": "hist_28_nuoc_van_xuan_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page67_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Đầu năm 542 khởi nghĩa bùng nổ lật đổ chính quyền đô hộ làm chủ Giao Châu "
            "Đầu năm 544 Lý Bí tự xưng là Lý Nam Đế lập nước Vạn Xuân đóng đô ở vùng cửa sông Tô Lịch Hà Nội "
            "thành lập triều đình dựng điện Vạn Thọ và chùa Khai Quốc "
            "Năm 545 quân Lương xâm lược nước Vạn Xuân Triệu Quang Phục thay Lý Bí tiếp tục lãnh đạo cuộc kháng chiến "
            "xây dựng căn cứ tại đầm Dạ Trạch Hưng Yên Kháng chiến thắng lợi Triệu Quang Phục lên làm vua gọi là Triệu Việt Vương "
            "Năm 602 nhà Tuỳ đưa quân xâm lược nước Vạn Xuân chấm dứt"
        ),
    },
    {
        "id": "hist_29",
        "out_name": "hist_29_tiep_thu_chon_loc.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page72_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "Học một số phát minh kĩ thuật như làm giấy chế tạo đồ thuỷ tinh "
            "Tiếp thu một số lễ tết như tết Nguyên đán Trung thu nhưng đã có sự vận dụng cho phù hợp với văn hoá của người Việt "
            "Tiếp thu có chọn lọc "
            "Tiếp thu chữ Hán một số quy tắc lễ nghĩa cách đặt tên họ giống người Hán chịu ảnh hưởng của tư tưởng gia trưởng phụ quyền "
            "nhưng vẫn giữ gìn truyền thống tôn trọng người già và phụ nữ "
            "Tiếp thu Đạo giáo có sự hoà nhập với tín ngưỡng dân gian "
            "Đón nhận một số dòng Phật giáo Xuất hiện nhiều vị cao tăng nổi tiếng đã sang kinh đô nhà Đường để giảng kinh cho vua Đường"
        ),
    },
    {
        "id": "hist_30",
        "out_name": "hist_30_cai_cach_khuc_hao.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page74_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "CẢI CÁCH KHÚC HẠO Chủ trương Chính sự cốt chuộng khoan dung giản dị nhân dân đều được yên vui "
            "Định lại mức thuế cho công bằng Lập sổ hộ khẩu khai rõ quê quán để quản lí cho thống nhất "
            "Tha bỏ lực dịch cho dân bớt khổ Xây dựng chính quyền tự chủ độc lập với phong kiến phương Bắc"
        ),
    },
    {
        "id": "hist_31",
        "out_name": "hist_31_duong_loi_khang_chien.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page62_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "Nội dung cơ bản của đường lối kháng chiến chống thực dân Pháp "
            "Toàn dân Cuộc kháng chiến do toàn dân tiến hành không phân biệt giai cấp tôn giáo đảng phái "
            "Toàn diện Cuộc kháng chiến diễn ra trên tất cả các mặt trận như quân sự chính trị kinh tế "
            "Trường kì Cuộc kháng chiến phải tiến hành lâu dài do so sánh lực lượng lúc đầu giữa ta và địch chênh lệch "
            "Tự lực cánh sinh Vận mệnh của dân tộc phải do chính nhân dân Việt Nam quyết định sự giúp đỡ bên ngoài chỉ là điều kiện hỗ trợ"
        ),
    },
    {
        "id": "hist_32",
        "out_name": "hist_32_tru_cot_asean.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page98_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "TRỤ CỘT CỦA CỘNG ĐỒNG ASEAN "
            "CỘNG ĐỒNG CHÍNH TRỊ AN NINH APSC Tạo dựng môi trường hoà bình và an ninh ở khu vực nâng hợp tác chính trị an ninh ASEAN lên tầm cao mới "
            "CỘNG ĐỒNG KINH TẾ AEC Tạo ra một thị trường duy nhất có sức cạnh tranh cao phát triển đồng đều và hội nhập đầy đủ vào nền kinh tế toàn cầu "
            "CỘNG ĐỒNG VĂN HOÁ XÃ HỘI ASCC Nâng cao chất lượng cuộc sống thúc đẩy bình đẳng công bằng phát triển bền vững tăng cường ý thức cộng đồng và bản sắc chung"
        ),
    },
    {
        "id": "hist_33",
        "out_name": "hist_33_dang_cap_vac_na.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page29_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "Bra-man Tăng lữ Quý tộc Ksa-tri-a Vương công Vũ sĩ "
            "Vai-si-a Người bình dân nông dân thợ thủ công thương nhân "
            "Su-đra Những người có địa vị thấp kém Hình 3 Sơ đồ chế độ đẳng cấp Vác-na"
        ),
    },
    {
        "id": "hist_34",
        "out_name": "hist_34_chart_gdp_vn.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page100_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "GDP nghìn tỉ đồng 10 000 8 479,7 8 000 6 000 5 191,3 4 000 2 739,8 2 000 914,0 441,7 228,9 0 1995 2000 2005 2010 2015 2021 Năm",
    },
    {
        "id": "hist_35",
        "out_name": "hist_35_chart_gdp_nhat.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page95_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "GDP tỉ USD 6 000 5 760 5 000 4 970 5 010 4 000 3 580 3 000 2 000 1 000 0 1991 2000 2010 2021 Năm",
    },
    {
        "id": "hist_36",
        "out_name": "hist_36_chart_gdp_tq.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page96_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "GDP tỉ USD 20 000 17 820 15 000 10 000 6 090 5 000 1 210 383 0 1991 2000 2010 2021 Năm",
    },
    {
        "id": "hist_37",
        "out_name": "hist_37_chart_pct_1950_1991.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page44_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "% 30 27,2 25 24,2 22,3 21,1 21,1 20 15 10 5 0 1950 1960 1970 1980 1991 Năm",
    },
    {
        "id": "hist_38",
        "out_name": "hist_38_map_tot_dong.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page73_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "NINH KIỀU CHÚC ĐỘNG CAO BỘ Trung Hoà S Đáy Đại Yên S Yên Duyệt TỐT ĐỘNG Quảng Bị "
            "Quân Minh tiến công Doanh trại quân ta Doanh trại quân Minh Quân ta mai phục "
            "Quân ta tiến công Quân ta giành thắng lợi Quân Minh rút chạy Đầm lầy hồ"
        ),
    },
    {
        "id": "hist_39",
        "out_name": "hist_39_map_dien_bien_phu.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page70_2.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "PHÂN KHU BẮC đi Lai Châu ĐỒI ĐỘC LẬP đi Tuần Giáo BẢN KÉO ĐỒI HIM LAM E1 D1 MƯỜNG THANH C1 D3 "
            "PHÂN KHU A3 A1 A2 TRUNG TÂM BẢN ME sông Nậm Rốm BẢN TEN Sở chỉ huy của địch Căn cứ điểm của địch "
            "Sân bay của địch Quân ta tiến công đợt 1 Quân ta tiến công đợt 2 Quân ta tiến công đợt 3 "
            "Vòng vây của quân ta sau tiến công đợt 1 Vòng vây của quân ta sau tiến công đợt 2 Đường giao thông "
            "PHÂN KHU NAM BẢN HỒNG CÚM đi Lào BẢN XÔM"
        ),
    },
    {
        "id": "hist_40",
        "out_name": "hist_40_map_ngu_dai_dai_co_viet.png",
        "zip_path": "Dataset/Co Lau Van Thang Vuong/Co Lau Van Thang Vuong_Crop/figure_page57_0.png",
        "jsonl_path": "Dataset/Co Lau Van Thang Vuong/LSVNBT_T.12.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "TÂY HẠ BẮC HÁN Hoàng Hà Hoàng Hà Lạc Dương Tràng An Khai Phong "
            "HẬU LƯƠNG HẬU ĐƯỜNG Dương Châu HẬU TẤN THỤC HẬU HÁN HẬU CHU Hàng Châu "
            "Trường Giang NGÔ SỞ NAM VIỆT ĐƯỜNG ĐẠI LÝ Sông Hồng Tây Giang Sông Đà "
            "ĐẠI NAM HÁN CỔ VIỆT Hoa Lư THÁI BÌNH DƯƠNG"
        ),
    },
    {
        "id": "hist_41",
        "out_name": "hist_41_map_quoc_tu_giam.png",
        "zip_path": "Dataset/Nuoc Dai Viet/Nuoc Dai Viet_Crop/figure_page83_0.png",
        "jsonl_path": "Dataset/Nuoc Dai Viet/LSVNBT_T.16.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "QUỐC TỬ GIÁM Thế kỷ 17 Tam xá mỗi dãy 25 gian mỗi gian 2 người Tam xá "
            "Giảng đường Nhà Minh Luân Giảng đường Kho khắc ván in Cửa tả Cửa Thái Học Cửa Hữu Cửa Hành mã "
            "Kho Tế khí Nhà bếp Tây Vu Đông Vu Điện Canh phục Cửa Đại Thành Nhà bia Giếng Thiện Quang Nhà bia"
        ),
    },
    {
        "id": "hist_42",
        "out_name": "hist_42_map_chi_lang.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page74_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "Quân Minh tiến công Quân ta nhử quân Minh vào trận địa Quân ta chặn đánh Quân ta mai phục "
            "Quân Minh bị tiêu diệt Thành quân Minh bị bao vây Thành quân Minh bị tiêu diệt "
            "Nơi quân ta giành thắng lợi Cửa ải Biên giới quốc gia ngày nay "
            "PHA LŨY KHÂU ÔN S Kì Cùng ẢI LƯU CHI LĂNG S Thương CẦN TRẠM PHỐ CÁT S Lục Nam "
            "XƯƠNG GIANG S Cầu THỊ CẦU CHÍ LINH"
        ),
    },
    {
        "id": "hist_43",
        "out_name": "hist_43_cover_hai_ba_trung.png",
        "zip_path": "Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Hai Ba Trung/LSVNBT_T.06.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 6 HAI BÀ TRƯNG",
    },
    {
        "id": "hist_44",
        "out_name": "hist_44_cover_co_lau.png",
        "zip_path": "Dataset/Co Lau Van Thang Vuong/Co Lau Van Thang Vuong_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Co Lau Van Thang Vuong/LSVNBT_T.12.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 12 CỜ LAU VẠN THẮNG VƯƠNG",
    },
    {
        "id": "hist_45",
        "out_name": "hist_45_cover_ly_thuong_kiet.png",
        "zip_path": "Dataset/Ly Thuong Kiet/Ly Thuong Kiet_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Ly Thuong Kiet/LSVNBT_T.18.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 18 LÝ THƯỜNG KIỆT",
    },
    {
        "id": "hist_46",
        "out_name": "hist_46_cover_ba_trieu.png",
        "zip_path": "Dataset/Nhuy Kieu Tuong Quan Ba Trieu/Nhuy Kieu Tuong Quan Ba Trieu_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Nhuy Kieu Tuong Quan Ba Trieu/LSVNBT_T.07.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 7 NHỤY KIỀU TƯỚNG QUÂN BÀ TRIỆU",
    },
    {
        "id": "hist_47",
        "out_name": "hist_47_cover_nuoc_dai_viet.png",
        "zip_path": "Dataset/Nuoc Dai Viet/Nuoc Dai Viet_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Nuoc Dai Viet/LSVNBT_T.16.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 16 NƯỚC ĐẠI VIỆT",
    },
    {
        "id": "hist_48",
        "out_name": "hist_48_cover_nuoc_van_xuan.png",
        "zip_path": "Dataset/Nuoc Van Xuan/Nuoc Van Xuan_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Nuoc Van Xuan/LSVNBT_T.08.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 8 NƯỚC VẠN XUÂN",
    },
    {
        "id": "hist_49",
        "out_name": "hist_49_cover_thang_long.png",
        "zip_path": "Dataset/Thang Long Buoi Dau/Thang Long Buoi Dau_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Thang Long Buoi Dau/LSVNBT_T.14.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 14 THĂNG LONG BUỔI ĐẦU",
    },
    {
        "id": "hist_50",
        "out_name": "hist_50_cover_le_dai_hanh.png",
        "zip_path": "Dataset/Vua Le Dai Hanh/Vua Le Dai Hanh_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Vua Le Dai Hanh/LSVNBT_T.13.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 13 VUA LÊ ĐẠI HÀNH",
    },
    {
        "id": "hist_51",
        "out_name": "hist_51_cover_xay_dap_nha_ly.png",
        "zip_path": "Dataset/Xay Dang Nha Ly/Xay Dang Nha Ly_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Xay Dang Nha Ly/LSVNBT_T.15.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 15 XÂY ĐẮP NHÀ LÝ",
    },
    {
        "id": "hist_52",
        "out_name": "hist_52_cover_y_lan.png",
        "zip_path": "Dataset/Y Lan Nguyen Phi/Y Lan Nguyen Phi_Crop/figure_page2_0.png",
        "jsonl_path": "Dataset/Y Lan Nguyen Phi/LSVNBT_T.17.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM BẰNG TRANH TẬP 17 Ỷ LAN NGUYÊN PHI",
    },
    {
        "id": "hist_53",
        "out_name": "hist_53_map_hai_ba_trung.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page64_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "DÃY TAM ĐẢO ĐÊ NƯƠNG Thái Nguyên GIAO CHỈ Khu vực Bắc Bộ sông Lô sông Thương "
            "XUÂN NƯƠNG THIỀU HOA Phú Thọ MÊ LINH Mê Linh Hà Nội sông Cà Lồ CỔ LOA Đông Anh Hà Nội "
            "THÁNH THIÊN Bắc Giang sông Hồng HÁT MÔN Phúc Thọ Hà Nội 3 40 sông Hồng VĨNH HUY Bắc Ninh "
            "sông Đuống NGUYỄN TAM TRINH Hà Nội Hướng rút chạy của Tô Định 4 40 LUY LÂU Thuận Thành Bắc Ninh "
            "Hướng tiến quân của quân Hai Bà Trưng HÁT MÔN Nơi Hai Bà Trưng phát động khởi nghĩa "
            "MAN THIỆN Hà Nội sông Hát 3 40 Thời gian xảy ra sự kiện MÊ LINH Nơi đóng đô của Trưng Vương "
            "ÔNG CAI Hà Nội NÀNG QUỐC Hà Nội LÊ CHÂN An Biên Hải Phòng "
            "LUY LÂU Bản doanh của Thái thú Tô Định bị đánh chiếm ÔNG CAI Hà Nội Nơi các đội nghĩa quân nổi dậy GIAO CHỈ Tên quận"
        ),
    },
    {
        "id": "hist_54",
        "out_name": "hist_54_indonesia_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page61_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Tháng 10 1873 Nhân dân A-chê anh dũng chiến đấu chống 3 000 quân Hà Lan đổ bộ lên vùng này "
            "1878 1907 Khởi nghĩa nổ ra ở Ba Tắc "
            "Đầu thế kỉ XX Phong trào đấu tranh của công nhân phát triển với sự ra đời của Hiệp hội công nhân đường sắt 1905 "
            "Hiệp hội công nhân xe lửa 1908 Đảng Cộng sản In-đô-nê-xi-a 1920 "
            "1 2 3 4 5 6 1873 1909 Khởi nghĩa nổ ra ở Tây Xu-ma-tơ-ra "
            "1884 1886 Khởi nghĩa nổ ra ở Ca-li-man-tan Năm 1890 Nổ ra cuộc khởi nghĩa do Sa-min lãnh đạo"
        ),
    },
    {
        "id": "hist_55",
        "out_name": "hist_55_cover_sgk_ls.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page3_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "book_cover",
        "ground_truth": "LỊCH SỬ VIỆT NAM TẬP II Lịch sử thế giới cổ đại",
    },
]


def _find_default_zip() -> Optional[Path]:
    zips = sorted(PROJECT_ROOT.glob("Dataset-*.zip"))
    return zips[0] if zips else None


def _read_text_from_source(rel_path: str, dataset_dir: Optional[Path], zf: Optional[zipfile.ZipFile]) -> str:
    if dataset_dir is not None:
        # rel_path starts with "Dataset/..."
        sub = rel_path.split("/", 1)[1] if rel_path.startswith("Dataset/") else rel_path
        p = dataset_dir / sub
        if p.exists():
            return p.read_text(encoding="utf-8")
    if zf is not None:
        return zf.read(rel_path).decode("utf-8")
    raise FileNotFoundError(f"Cannot read {rel_path}")


def _read_bytes_from_source(rel_path: str, dataset_dir: Optional[Path], zf: Optional[zipfile.ZipFile]) -> bytes:
    if dataset_dir is not None:
        sub = rel_path.split("/", 1)[1] if rel_path.startswith("Dataset/") else rel_path
        p = dataset_dir / sub
        if p.exists():
            return p.read_bytes()
    if zf is not None:
        return zf.read(rel_path)
    raise FileNotFoundError(f"Cannot read {rel_path}")


def _lookup_caption_for_figure(
    jsonl_text: str,
    figure_fname: str,
) -> Tuple[str, str, str]:
    """Return (record_id, figure_caption, caption_short) matching a figure filename."""
    for line in jsonl_text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for item in obj.get("figure_detail") or []:
            p = str(item.get("path") or "").replace("\\", "/")
            if Path(p).name == figure_fname:
                return (
                    str(obj.get("id", "")),
                    str(item.get("caption") or "").strip(),
                    str(obj.get("caption_short") or "").strip(),
                )
    return "", "", ""


def _collect_extra_captions(
    dataset_dir: Optional[Path],
    zf: Optional[zipfile.ZipFile],
    existing_ids: set,
    target_total: int = 20,
) -> List[Dict[str, str]]:
    """Collect diverse real History figure_detail captions across all 14 books for TTS benchmarking."""
    extra: List[Dict[str, str]] = []
    jsonl_entries: List[Tuple[str, str]] = []

    if dataset_dir is not None and dataset_dir.exists():
        for jf in sorted(dataset_dir.rglob("*.jsonl")):
            book = jf.parent.name
            jsonl_entries.append((book, jf.read_text(encoding="utf-8")))
    elif zf is not None:
        for name in sorted(n for n in zf.namelist() if n.endswith(".jsonl")):
            book = name.split("/")[1]
            jsonl_entries.append((book, zf.read(name).decode("utf-8")))

    for book, raw_txt in jsonl_entries:
        per_book = 0
        for line in raw_txt.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rec_id = str(obj.get("id", ""))
            if rec_id in existing_ids:
                continue
            figs = obj.get("figure_detail") or []
            if not figs:
                continue
            cap = str(figs[0].get("caption") or "").strip()
            if len(cap.split()) >= 60 and ("**" in cap or "\n" in cap):
                extra.append(
                    {
                        "id": f"tts_hist_{len(extra) + 1:02d}",
                        "book": book,
                        "record_id": rec_id,
                        "figure_caption": cap,
                        "caption_short": str(obj.get("caption_short") or "").strip(),
                    }
                )
                existing_ids.add(rec_id)
                per_book += 1
                if per_book >= 2 or len(extra) >= target_total:
                    break
        if len(extra) >= target_total:
            break
    return extra


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract 55-figure History OCR+TTS benchmark pack")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--zip-path", type=Path, default=None, help="Fallback path to Dataset-*.zip")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.exists() else None
    zip_path = args.zip_path or (_find_default_zip() if dataset_dir is None else None)

    if dataset_dir is None and (zip_path is None or not zip_path.exists()):
        print("[ERROR] Could not find extracted Dataset/ directory or Dataset-*.zip in workspace root.")
        return 1

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ocr_samples: List[Dict[str, Any]] = []
    used_record_ids = set()
    jsonl_cache: Dict[str, str] = {}

    zf = zipfile.ZipFile(zip_path) if (dataset_dir is None and zip_path is not None) else None
    source_name = "Dataset/" if dataset_dir is not None else (zip_path.name if zip_path else "Dataset/")

    try:
        for spec in CURATED_OCR_FIGURES:
            img_bytes = _read_bytes_from_source(spec["zip_path"], dataset_dir, zf)
            out_img = IMAGES_DIR / spec["out_name"]
            out_img.write_bytes(img_bytes)

            jpath = spec["jsonl_path"]
            if jpath not in jsonl_cache:
                jsonl_cache[jpath] = _read_text_from_source(jpath, dataset_dir, zf)

            fig_fname = Path(spec["zip_path"]).name
            rec_id, fig_cap, short_cap = _lookup_caption_for_figure(jsonl_cache[jpath], fig_fname)
            if rec_id:
                used_record_ids.add(rec_id)

            book = spec["zip_path"].split("/")[1]
            ocr_samples.append(
                {
                    "id": spec["id"],
                    "image": spec["out_name"],
                    "source_zip_path": spec["zip_path"],
                    "book": book,
                    "doc_type": "SGK" if "lich su va dia li" in book.lower() else "Picture Book",
                    "category": spec["category"],
                    "lang": "vi",
                    "ground_truth": spec["ground_truth"],
                    "record_id": rec_id,
                    "figure_caption": fig_cap,
                    "caption_short": short_cap,
                }
            )

        extra_tts = _collect_extra_captions(dataset_dir, zf, used_record_ids, target_total=15)
    finally:
        if zf is not None:
            zf.close()

    tts_captions: List[Dict[str, str]] = [
        {
            "id": s["id"],
            "book": s["book"],
            "record_id": s["record_id"],
            "figure_caption": s["figure_caption"],
            "caption_short": s["caption_short"],
        }
        for s in ocr_samples
        if s["figure_caption"]
    ] + extra_tts

    cats: Dict[str, int] = {}
    books = set()
    for s in ocr_samples:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
        books.add(s["book"])

    manifest = {
        "source_archive": source_name,
        "num_ocr_samples": len(ocr_samples),
        "num_tts_samples": len(tts_captions),
        "num_books_covered": len(books),
        "category_counts": cats,
        "ocr_samples": ocr_samples,
        "tts_samples": tts_captions,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in IMAGES_DIR.glob("*.png")) / (1024.0 * 1024.0)
    print(
        f"[DONE] Extracted {len(ocr_samples)} real History OCR images across {len(books)} books "
        f"({total_mb:.2f} MB total) -> {IMAGES_DIR}"
    )
    print(f"[DONE] Category counts: {cats}")
    print(f"[DONE] Collected {len(tts_captions)} real History captions -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
