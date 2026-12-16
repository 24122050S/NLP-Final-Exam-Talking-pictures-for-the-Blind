# 🗺️ Roadmap Chi Tiết: Talking Pictures for the Blind (Vietnamese Historical Illustrated Books & Textbooks)

> [!IMPORTANT]
> **Mục tiêu kép của đồ án (bám sát [LM-code_requirements.pdf](LM-code_requirements.pdf)):**
> 1. **Đạt điểm tối đa môn học (LM/NLP):** Thực hiện trọn vẹn quy trình **Xác định bài toán → Kiểm định & làm sạch dữ liệu tiếng Việt → Cài đặt Baseline & Cải tiến (Ablation Study) → Đánh giá định lượng & định tính (Error Analysis) → Seminar (≤ 20 slide) & Báo cáo ACL Short Paper (tiếng Anh, ≤ 4 trang)**.
> 2. **Giải quyết bài toán thực tiễn cho người khiếm thị Việt Nam:** Chuyển đổi các hình minh họa phức tạp trong sách tranh & SGK Lịch sử Việt Nam (tranh minh họa, bản đồ, biểu đồ, dòng thời gian, sơ đồ) thành **mô tả chính xác, ít ảo giác lịch sử và giọng đọc tiếng Việt đa mức độ** (*ngắn gọn / trung bình / chi tiết*).

> [!NOTE]
> **Tài liệu tham khảo gốc (cột Notes):** `[ĐIỀN TÊN & URL PAPER GỐC TỪ CỘT NOTES TẠI ĐÂY]`
> Theo quy định đồ án, tài liệu trong cột *Notes* là **tài liệu tham khảo khởi đầu**, không phải đặc tả bắt buộc. Nhóm kế thừa ý tưởng bài toán *Talking Pictures for the Blind*, đồng thời **chuyển trọng tâm sang dữ liệu sách/SGK Lịch sử Việt Nam** (hưởng điểm cộng dữ liệu tiếng Việt & liên quan Việt Nam) và đề xuất pipeline **OCR-Aware & Context-Grounded Vietnamese Dense Captioning + Assistive TTS**.

---

## 1. Mô Tả Bài Toán & Kiến Trúc Hệ Thống

### 1.1. Phát biểu & Phạm vi bài toán
- **Bài toán:** Cho một **hình minh họa trích từ sách tranh hoặc SGK Lịch sử Việt Nam** (`figure_image`, có thể kèm văn bản/ngữ cảnh của trang chứa hình và ảnh chụp/scan bị mờ nhẹ), hệ thống cần:
  1. Kiểm tra chất lượng ảnh đầu vào (độ phân giải, độ mờ, độ tương phản) và trích xuất chính xác văn bản tiếng Việt bên trong hình theo đúng thứ tự đọc (dòng thời gian, sơ đồ nhiều cột, chú thích bản đồ/biểu đồ).
  2. Sinh **mô tả tiếng Việt trung thực về cả thị giác lẫn kiến thức lịch sử** (tránh ảo giác tên nhân vật, mốc thời gian, sự kiện).
  3. Định dạng câu mô tả thân thiện với người khiếm thị theo 3 mức độ (*concise / medium / detailed*), chuẩn hóa thuật ngữ lịch sử (`TCN`, thế kỉ, số La Mã) và tổng hợp giọng nói tiếng Việt tự nhiên.
- **Ngoài phạm vi (Out of Scope cho báo cáo ACL 4 trang):**
  - Không làm bài toán điều hướng vật cản giao thông đường phố (`YOLOv8n` trên `COCO128` giữ lại như thử nghiệm phụ tham khảo, không đưa vào pipeline lõi của sách lịch sử).
  - Không đầu tư quá nặng vào tính năng app thương mại (PWA phức tạp, Haptic, Voice Commands đa tầng); chỉ xây **Web Demo trợ năng gọn nhẹ** (hỗ trợ bàn phím + Screen Reader ARIA + phát audio trực tiếp) để dồn thời gian cho thực nghiệm ML và phân tích lỗi.

### 1.2. Kiến trúc Pipeline 4 Module Độc Lập
Các module giao tiếp thông qua hợp đồng giữ nguyên tính tương thích ngược tại `shared/interfaces.py`:

```mermaid
flowchart LR
    IMG["Ảnh hình minh họa SGK / Sách tranh (+ Ngữ cảnh trang)"] --> QG["[Đạt] QualityGate Plugin (Kiểm tra mờ/tối/độ phân giải & Tiền xử lý)"]
    QG -- "Ảnh không đạt" --> WARN["Cảnh báo giọng nói (Hướng dẫn chụp/scan lại)"]
    QG -- "Ảnh đạt chuẩn" --> OCR["[Sang] OCRSafety Plugin (RapidOCR + VietOCR + XY-Cut + Xóa Watermark)"]
    QG --> VLM["[Bản] CaptionEngine Plugin (Context/OCR-Grounded VLM + Confidence Filter)"]
    OCR -- "ocr_text (đúng thứ tự đọc)" --> VLM
    VLM -- "caption + is_uncertain" --> TTS["[Sang] TTS Plugin (Làm sạch + 3 mức độ nghe + Chuẩn hóa Lịch sử + Edge-TTS)"]
    OCR --> TTS
    TTS --> UI["[Tài] Accessible Web Demo (FastAPI + UI trợ năng nhẹ)"]
    WARN --> UI
```

### 1.3. Thang Thực Nghiệm Khoa Học (Ablation Study)
Toàn bộ thí nghiệm được chấm trên **cùng một tập `Test` cố định chia theo đầu sách** trong `data/manifest.jsonl` (tránh rò rỉ dữ liệu giữa các trang cùng cuốn sách):

```mermaid
flowchart TD
    B0["B0 [Tài]: Zero-Shot Pretrained VLM (Chỉ ảnh figure)"] --> B1["B1 [Đạt]: Standard QLoRA Fine-Tuning (Dữ liệu figure_detail gốc)"]
    B1 --> E1["E1 [Đạt]: + Data Cleaning & Format Normalization (Lọc lặp vô tận, bỏ Markdown/Preamble)"]
    E1 --> E2["E2 [Bản]: + OCR-Aware & Page-Context Grounding (Ghép OCR của Sang + Metadata/Context trang + Decoding Tuning)"]
    E2 --> E3["E3 [Bản]: + Backbone Comparison / Hallucination-Aware Confidence Filter"]
    E3 --> E4["E4 [Cả nhóm]: Full Assistive Pipeline (QualityGate + OCR/XY-Cut + Grounded VLM + Multi-Level Edge-TTS)"]
```

---

## 2. Phân Tích Dữ Liệu Thật (`Dataset/`) & Chiến Lược Tiền Xử Lý

### 2.1. Thống kê thực tế bộ dữ liệu giảng viên cung cấp
Qua kiểm định toàn bộ thư mục `Dataset/` (14 tệp `.jsonl` và thư mục ảnh `*_Crop/`):

| Thuộc tính | Giá trị thực tế | Ghi chú cho thiết kế hệ thống |
| :--- | :--- | :--- |
| **Tổng số đầu sách** | **14 cuốn** (2 bộ) | 10 cuốn *Lịch sử Việt Nam bằng tranh* (`Picture Book`, 1.051 trang) + 4 cuốn *SGK Lịch sử và Địa lí 6–9* (*Kết nối tri thức*, `SGK`, 366 trang) |
| **Tổng số trang JSONL** | **1.417 trang** | Có `caption_short` (1.417), `caption_detail` (1.417), `text_in_image` (1.339), `metadata` (1.417) |
| **Tổng số ảnh thật (`.png`)** | **1.629 ảnh crop** | Khớp **100% (1.629/1.629)** với mảng `figure_detail` (`*_Crop/figure_pageX_Y.png`). **Không có ảnh nguyên trang (`page_XXXX.png`).** |
| **Độ dài `figure_detail.caption`** | Trung bình **341,9 từ** (trung vị **344 từ**) | Khoảng 55 – 6.416 từ → Bài toán **Vietnamese Dense Image Captioning**, không phải caption ngắn 10–15 từ |
| **Độ dài `text_in_image` (ngữ cảnh trang)** | Trung bình **160,7 từ** (trung vị **92 từ**) | Cung cấp tên nhân vật, mốc năm, tiêu đề bài học để chống ảo giác lịch sử |

### 2.2. Các vấn đề chất lượng dữ liệu đã phát hiện (Nội dung ăn điểm Mục I.2 PDF)
1. **Lỗi lặp vô tận (Degenerate Repetition):** Có **4 mẫu `figure_detail`** (và một số `caption_short`/`caption_detail`) dài bất thường **> 1.000 từ** (lên tới 6.416 – 8.182 từ) do mô hình sinh dữ liệu ban đầu bị kẹt vòng lặp.
2. **Nhiễu định dạng AI & Markdown:** Nhiều caption chứa `**in đậm**`, gạch đầu dòng, hoặc lời mở đầu thừa (*"Dưới đây là mô tả..."*) gây khó nghe khi đọc TTS.
3. **Lỗi OCR & Ảo giác kiến thức lịch sử trong nhãn gốc:** Một số mẫu sinh tự động có sai sót nghiêm trọng — ví dụ trong `Hai Ba Trung/LSVNBT_T.06.jsonl`, bìa *Hai Bà Trưng* bị mô tả nhầm là *"cuộc kháng chiến chống Pháp"*, chữ Quốc ngữ bị nhầm thành *"chữ Hán"*, tên riêng bị lỗi dấu (*"Hải Bà Trưng"*, *"Tô Đinh"*, *"Báo Trẻ"*).

### 2.3. Quy tắc chia tập & Làm sạch (`data/manifest.jsonl`)
- **Chia theo đầu sách (Book-Level Split, `seed=42`) — tuyệt đối KHÔNG chia ngẫu nhiên theo ảnh:** Đảm bảo không có 2 hình cùng một cuốn sách nằm lẫn ở `train` và `test`, phân tầng đủ cả 2 loại `Picture Book` và `SGK`:
  - **Train (~70–75%):** ~10 cuốn (~1.150–1.200 hình)
  - **Val (~10–15%):** 2 cuốn (1 *Picture Book* + 1 *SGK*, ~200 hình)
  - **Test (~15%):** 2 cuốn (1 *Picture Book* + 1 *SGK*, ~200–250 hình)
- **Tập Test Hiệu Đính Tay (Gold Test Subset — ~50–80 hình):** Nhóm tự kiểm tra và sửa tay lỗi ảo giác lịch sử/lỗi tên riêng trên một tập con của `Test` để báo cáo kết quả chuẩn xác bên cạnh toàn tập `Test` (điểm cộng lớn về tính chặt chẽ khoa học).
- **Quy tắc làm sạch (`E1`):** Loại bỏ/cắt mẫu degenerate (> 800–1.000 từ hoặc tỷ lệ lặp n-gram cao), xóa Markdown & lời mở đầu AI, chuẩn hóa Unicode NFC tiếng Việt.

---

## 3. Lựa Chọn Mô Hình & Độ Đo Đánh Giá (Chuẩn ACL Short Paper)

### 3.1. Mô hình VLM (Dense Vietnamese Captioning — thay thế `BLIP-base`)
> Vì đầu ra là đoạn mô tả **tiếng Việt dài ~250–350 từ** về tranh/biểu đồ/bản đồ lịch sử, `BLIP-base` (tiếng Anh, câu ngắn) không phù hợp. Nhóm sử dụng các VLM đa ngôn ngữ hỗ trợ tốt tiếng Việt và chạy vừa GPU Colab/Kaggle (`T4 16GB` / `L4 24GB` / `A100`):

| Vai trò | Mô hình đề xuất | Kỹ thuật huấn luyện & suy luận |
| :--- | :--- | :--- |
| **Core VLM (`B0`, `B1`, `E1`, `E2`)** | **`Qwen2.5-VL-3B-Instruct`** (`Qwen/Qwen2.5-VL-3B-Instruct`) | Hỗ trợ độ phân giải động (Dynamic Resolution) tốt cho chữ nhỏ trên bản đồ/biểu đồ và văn bản dài tiếng Việt; native `transformers`, fine-tune **QLoRA 4-bit (`r=16`)** vừa T4 16GB |
| **Compact Comparison VLM (`E3`)** | **`Qwen2-VL-2B-Instruct`** (`Qwen/Qwen2-VL-2B-Instruct`) | Backbone nhẹ hơn (~2B tham số), native `transformers` (ổn định hơn `Vintern-1B` vốn phụ thuộc `trust_remote_code` cũ); dùng so sánh đánh đổi **Accuracy vs. Latency/VRAM** dưới cùng cấu hình QLoRA 4-bit |
| **OCR Engine (Track C — Sang)** | **`RapidOCR (PP-OCRv6)` + `VietOCR (vgg_seq2seq)`** + **Recursive XY-Cut** + **Watermark Suppression** | Đã chứng minh giảm CER trên ảnh SGK Lịch sử từ `0.4523` (EasyOCR) xuống **`0.1951`** (`Word Acc 70.09%`, `Token F1 87.99%`) |
| **Speech Engine (Track C — Sang)** | **Assistive Narration Formatter (3 mức độ)** + **`Edge-TTS`** (`vi-VN-HoaiMyNeural` / `NamMinhNeural`) + LRU Cache | Làm sạch 100% Markdown/preamble, chuẩn hóa thuật ngữ lịch sử (`TCN`, số La Mã), cache hit `< 1 ms` |

### 3.2. Bộ Độ Đo Đánh Giá (Mục I.4 & I.5 PDF)
1. **Độ đo NLP tự động (Captioning — Dense Vietnamese):**
   - **N-gram overlap:** `ROUGE-L` (quan trọng cho văn bản dài), `BLEU-4`, `METEOR`, `CIDEr`.
   - **Ngữ nghĩa (Semantic):** **`BERTScore`** (dùng backbone đa ngôn ngữ `xlm-roberta-base` / `bert-base-multilingual-cased` hoặc `PhoBERT` — khắc phục nhược điểm chỉ khớp từ mặt chữ của BLEU).
2. **Đánh giá trung thực lịch sử & trợ năng (LLM-as-a-Judge / Entity Metric):**
   - **Historical Entity Recall/F1:** Tỷ lệ khớp thực thể quan trọng (mốc năm, nhân vật, địa danh trích từ `text_in_image` / `ocr_text`).
   - **LLM-as-a-Judge** (mô tả rõ rubric 1–5 và prompt trong Appendix báo cáo): chấm 3 tiêu chí *(1) Visual Faithfulness (đúng hình)*, *(2) Historical Factuality (không bịa kiến thức lịch sử)*, *(3) Blind Listening Clarity (dễ nghe, có cấu trúc rõ ràng)*.
3. **Độ đo OCR & Hệ thống:**
   - **OCR:** `CER ↓`, `Word Accuracy ↑`, `Token F1 (VI Diacritics) ↑`, `Latency (ms)` — mở rộng đánh giá từ 10 ảnh lên **50–100+ hình có chữ** trong `Dataset/` + kiểm tra **Adaptive Preprocessing** cho ảnh chụp sách bị mờ/nghiêng.
   - **TTS & End-to-End:** `Markdown Clean Rate`, `Word Budget Compliance`, `End-to-End Latency (ms)`, `VRAM (GB)`.
4. **Phân tích định tính (Bắt buộc cho báo cáo ACL):**
   - Phân tách kết quả theo **loại hình** (`Picture Book` vs `SGK`: tranh vẽ, bản đồ, biểu đồ, dòng thời gian).
   - **Error Analysis:** Phân loại lỗi cụ thể (ảo giác lịch sử, đọc sai thứ tự cột, lặp từ, bỏ sót chú thích bản đồ) kèm cặp ví dụ *Before (`B0`/`B1`) vs After (`E2`)*.

---

## 4. Tóm Tắt Phân Công 4 Thành Viên Độc Lập (25% Mỗi Người)

> Xem chi tiết chữ ký hàm, lịch việc từng tuần và checklist DoD tại [TEAM_ROLES.md](TEAM_ROLES.md).

| Thành viên | Thư mục sở hữu | Thực nghiệm ML & Dữ liệu | Sản phẩm / Bàn giao |
| :--- | :---: | :--- | :--- |
| **Đạt** | `modules/dat/` | EDA toàn bộ 1.629 ảnh + Kiểm định lỗi nhãn + Chốt `data/manifest.jsonl` (chia theo đầu sách) + Train **`B1`** (Raw LoRA) & **`E1`** (Cleaned LoRA) | `QualityGatePlugin` (kiểm tra ảnh hình/chụp sách + adaptive flag) + `outputs/preds_b1_dat.json`, `preds_e1_dat.json` |
| **Bản** | `modules/ban/` | Train **`E2`** (OCR-Aware & Page-Context Grounded VLM + Decoding Tuning) & **`E3`** (Backbone Comparison / Confidence Filter) + Bộ chấm `evaluator.py` + Error Analysis | `CaptionPlugin` (FP16/4-bit + Confidence Filter + Grounding) + `outputs/preds_e2_ban.json`, `preds_e3_ban.json` |
| **Sang** | `modules/sang/` | Mở rộng OCR Ablation lên 50–100+ hình `Dataset/` + Cải tiến **Adaptive Preprocessing** cho ảnh mờ/nghiêng + Benchmark **TTS** 3 mức độ | `OCRSafetyPlugin` (RapidOCR+VietOCR+XY-Cut+Watermark) + `TTSPlugin` (Narration 3 mức độ + Edge-TTS) + Biểu đồ báo cáo |
| **Tài** | `modules/tai/` | Chạy **`B0`** (Zero-shot VLM) + Xây script **LLM-as-a-Judge & Historical Entity Metric** + Đo End-to-End Latency | `FastAPI Orchestrator` + **Web Demo trợ năng gọn nhẹ** (ARIA/Keyboard/Audio) + `outputs/preds_b0_tai.json` + Video Demo |

---

## 5. Lộ Trình Thực Hiện Theo Mốc Seminar & Báo Cáo Cuối Kỳ

### Giai đoạn 0 (Ngày 1–2): Chốt Paper Gốc, Dữ Liệu & Hợp Đồng
- Chốt chính xác **tài liệu tham khảo gốc từ cột Notes** để làm cơ sở so sánh cho Related Work và mục 8 báo cáo.
- **Đạt** xuất bản `data/manifest.jsonl` (1.629 hình, chia theo đầu sách, gắn cờ `collection`, `has_text`, `is_degenerate`, đường dẫn ảnh hợp lệ 100%).
- Giữ nguyên hợp đồng `shared/interfaces.py` (tương thích ngược với code nhánh `Sang`).

### Giai đoạn 1 (Chuẩn bị Seminar — ≤ 20 Slide)
- Hoàn thiện đủ **9 mục bắt buộc của Seminar** (theo Mục II PDF):
  1. Giới thiệu & động lực (người khiếm thị tiếp cận sách tranh/SGK Lịch sử Việt Nam).
  2. Mô tả bài toán (phát biểu, phạm vi, I/O, ví dụ thật từ `Dataset/`, sơ đồ pipeline).
  3. Các hướng tiếp cận liên quan & phân tích paper gốc trong cột *Notes*.
  4. Phân tích bộ dữ liệu `Dataset/` (14 cuốn, 1.629 hình, độ dài caption ~342 từ, **chỉ ra các lỗi hallucination & degenerate repetition thật**).
  5. Phương pháp đề xuất (`B0 → B1 → E1 → E2 → E3`, vai trò OCR+XY-Cut & Context Grounding).
  6. Kế hoạch thực nghiệm & đánh giá (`ROUGE-L`, `BLEU-4`, `CIDEr`, `BERTScore`, `CER/WAcc`, `LLM-as-a-Judge`).
  7. Kế hoạch phân tích định lượng & định tính (theo loại hình `Picture Book` vs `SGK`, Error Analysis).
  8. Hướng phát triển.
  9. Tài liệu tham khảo.
- *(Ghi chú PDF: Lúc seminar chưa bắt buộc có kết quả train cuối cùng, nhưng nhóm đã có sẵn kết quả thật phần EDA `Dataset/` + OCR/TTS của Sang để trình bày cực kỳ thuyết phục!)*

### Giai đoạn 2 (Thực nghiệm Song Song 4 Track)
- **Đạt:** Hoàn thiện `manifest.jsonl` + tập Gold Test hiệu đính tay (~50–80 hình) + `QualityGatePlugin` + train xong `B1`, `E1`.
- **Bản:** Hoàn thiện `evaluator.py` + train xong `E2` (OCR + Context Grounded), `E3` (So sánh backbone / Confidence Filter) + `CaptionPlugin`.
- **Sang:** Mở rộng OCR eval lên 50–100+ hình thật từ `Dataset/`, nâng cấp Adaptive Preprocessing khắc phục sụt giảm trên ảnh sạch/mờ, chốt `OCRSafetyPlugin` & `TTSPlugin` + biểu đồ chuẩn ACL.
- **Tài:** Chạy `B0` (Zero-shot), xây bộ chấm `LLM-as-a-Judge` / Entity Accuracy, dựng FastAPI + Web Demo trợ năng gọn nhẹ.

### Giai đoạn 3 (Merge, Chấm Tổng Hợp & Error Analysis)
- Merge 4 nhánh vào `main` (0 conflict — mỗi người pass `self_test.py`).
- **Bản + Tài** chạy `evaluator.py` chấm đồng loạt `B0, B1, E1, E2, E3` trên cùng tập Test + Gold Test Subset → xuất **Bảng Ablation Study duy nhất**.
- Cả nhóm làm **Error Analysis định tính** (chọn 4–6 ví dụ tiêu biểu: bản đồ, biểu đồ, tranh minh họa, dòng thời gian) để chứng minh tác động của Data Cleaning (`E1`) và OCR+Context Grounding (`E2`).

### Giai đoạn 4 (Báo Cáo ACL Short Paper & Đóng Gói Google Drive)
- **Định dạng bắt buộc (Mục III PDF):**
  - Template **ACL – Short Paper** (`https://github.com/acl-org/acl-style-files`), giữ nguyên font/size/margin chuẩn.
  - Viết bằng **Tiếng Anh**, phần nội dung chính **tối đa 4 trang** (không tính *References* và *Appendix*), xuất **PDF**.
  - Đủ **9 mục**: *Abstract → 1. Introduction → 2. Problem Description → 3. Related Work → 4. Method → 5. Experimental Setup → 6. Results and Analysis (định lượng + định tính + giải thích nguyên nhân) → 7. Conclusion and Future Work → 8. Summarization of the proposed method → 9. Data, source code and notebook (nén upload Google Drive + gắn link)*.
  - Đưa prompt chi tiết (VLM grounding prompt, LLM-as-a-Judge rubric), bảng kết quả chi tiết từng cuốn sách và ví dụ dài vào **Appendix**.

---

## 6. Cấu Trúc Thư Mục & Quy Trình Git

```text
CKI/
├── Dataset/                     # Bộ dữ liệu gốc 14 cuốn (KHÔNG commit — đã có trong .gitignore)
├── data/
│   ├── manifest.jsonl           # ĐÓNG BĂNG: 1.629 hình, chia train/val/test theo đầu sách (seed=42)
│   └── gold_test_subset.jsonl   # ~50–80 mẫu Test đã hiệu đính tay lỗi ảo giác lịch sử
├── shared/
│   └── interfaces.py            # Hợp đồng 4 Plugin (giữ tương thích ngược)
├── modules/
│   ├── dat/                     # [ĐẠT - 25%] EDA, manifest, B1/E1, QualityGatePlugin, self_test.py
│   ├── ban/                     # [BẢN - 25%] E2/E3, CaptionPlugin, evaluator.py, self_test.py
│   ├── sang/                    # [SANG - 25%] OCRSafetyPlugin, TTSPlugin, OCR/TTS evals, self_test.py
│   └── tai/                     # [TÀI - 25%] B0, LLM-as-a-Judge, FastAPI + Accessible Web Demo, self_test.py
├── outputs/                     # preds_b0_tai.json, preds_b1_dat.json, preds_e1_dat.json, preds_e2_ban.json, preds_e3_ban.json
├── reports/                     # Bảng Ablation, biểu đồ ACL, Error Analysis, draft Seminar & ACL Paper
├── ROADMAP.md
└── TEAM_ROLES.md
```

**Quy tắc Git:** Không push ảnh nặng/checkpoint (`.pt`, `.safetensors`, `Dataset/`) lên Git (lưu checkpoint trên Hugging Face / Google Drive chung). Mỗi thành viên chỉ sửa trong `modules/<ten>/` sau khi đóng băng `data/manifest.jsonl`.

---

## 7. Bảng Theo Dõi Thực Nghiệm (Experiment Log Template)

| Exp ID | Mô hình & Cấu hình | Phụ trách | ROUGE-L | BLEU-4 | CIDEr | BERTScore | Entity F1 | LLM-Judge (1–5) | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | Zero-Shot Pretrained VLM (`figure` only) | Tài | - | - | - | - | - | - | - |
| `B1` | Standard QLoRA Fine-Tune (Raw `figure_detail`) | Đạt | - | - | - | - | - | - | - |
| `E1` | `B1` + Data Cleaning & Format Normalization | Đạt | - | - | - | - | - | - | - |
| `E2` | `E1` + OCR (`RapidOCR+VietOCR+XY-Cut`) & Page-Context Grounding | Bản | - | - | - | - | - | - | - |
| `E3` | `E2` + Backbone Upgrade / Confidence Filter | Bản | - | - | - | - | - | - | - |
| `E4` | Full Assistive Pipeline (`QG + OCR + VLM + Multi-Level TTS`) | Cả nhóm | - | - | - | - | - | - | *(End-to-End)* |
