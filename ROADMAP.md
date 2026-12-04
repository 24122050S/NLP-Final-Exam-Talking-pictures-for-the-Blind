# 🗺️ Roadmap Chi Tiết: Talking Pictures for the Blind

> [!IMPORTANT]
> **Mục tiêu kép của đồ án:**
> 1. **Đạt điểm tối đa môn học (NLP):** Làm chủ quy trình khoa học **Dữ liệu → Huấn luyện (Train) → Đánh giá định lượng → Cải tiến mô hình vượt Baseline (Ablation Study)** thay vì chỉ gọi API có sẵn.
> 2. **Xây dựng ứng dụng trợ năng hoàn thiện cho người khiếm thị:** Thiết kế giao diện **không cần nhìn (Eyes-Free UX)**, phản hồi giọng nói + rung (haptic), kiểm tra chất lượng ảnh mờ/tối, đọc chữ (OCR) và định hướng an toàn trong đời sống thực tế.

---

## 1. Tổng Quan Kiến Trúc Hệ Thống & Quy Trình Thực Nghiệm

### 1.1. Kiến trúc Plugin Độc Lập & Ứng dụng End-to-End

Ứng dụng được xây dựng dưới dạng **Mobile-First PWA (Progressive Web App)** chạy trực tiếp trên điện thoại Android/iOS (cài ra màn hình chính như app thật) kết nối tới **FastAPI Backend** điều phối các **Plugin độc lập** của 4 thành viên thông qua hợp đồng `shared/interfaces.py`:

```mermaid
flowchart LR
    U["Người khiếm thị (Điện thoại)"] --> UI["[Tài] PWA Eyes-Free UI (Chạm / Giọng nói / Rung)"]
    UI --> QG["[Đạt] QualityGate Plugin (Kiểm tra mờ, tối, che ống kính)"]
    QG -- "Ảnh lỗi" --> WARN["Cảnh báo giọng nói (Hướng dẫn chụp lại)"]
    QG -- "Ảnh đạt chuẩn" --> VL["[Bản] CaptionEngine Plugin (Improved VLM + Confidence Filter)"]
    QG -- "Chế độ đọc chữ / An toàn" --> OCR["[Sang] OCRSafety Plugin (Đọc nhãn + Vị trí vật cản)"]
    VL --> TTS["[Sang] TTS Plugin (Hợp nhất câu ngắn gọn + Edge-TTS)"]
    OCR --> TTS
    TTS --> UI
    WARN --> UI
```

### 1.2. Thang Thực Nghiệm Khoa Học (Ăn Điểm Cộng Khuyến Khích)

Để chứng minh rõ năng lực nghiên cứu và cải tiến so với Baseline, nhóm triển khai chuỗi thực nghiệm **Ablation Study** trên cùng một tập `Test` cố định trong `data/manifest.jsonl`:

```mermaid
flowchart TD
    B0["Baseline 0 [Tài]: Zero-Shot Pretrained (Chưa fine-tune)"] --> B1["Baseline 1 [Đạt]: Standard Fine-Tuning (Cross-Entropy + Greedy Decode)"]
    B1 --> E1["Exp 1 [Đạt]: + Blind-Specific Augmentation (Giả lập mờ, rung, thiếu sáng)"]
    E1 --> E2["Exp 2 [Bản]: + LoRA / Cosine LR / Label Smoothing + Beam Search"]
    E2 --> E3["Exp 3 [Bản]: + CIDEr Optimization (SCST RL) hoặc Kiến trúc nâng cao"]
    E3 --> E4["Exp 4 [Toàn hệ thống]: + Quality Gate [Đạt] + Confidence Filter [Bản] + OCRSafety/TTS [Sang]"]
    E4 --> OPT["Production: FP16 / SDPA / ONNX (Giảm độ trễ dưới 2 giây)"]
```

---

## 2. Chiến Lược Dữ Liệu, Mô Hình & Độ Đo (Chuẩn NLP)

### 2.1. Lựa chọn Dataset (Linh hoạt theo dữ liệu giảng viên gửi)

> [!TIP]
> **Việc đầu tiên Ngày 1–2:** Nhóm trưởng nhắn tin giảng viên lấy **bộ dữ liệu mẫu** trước để xác định chính xác ngôn ngữ yêu cầu (Tiếng Anh hay Tiếng Việt) và cấu trúc nhãn. Sau đó mở rộng/kết hợp theo bảng dưới đây:

| Dataset | Ngôn ngữ | Đặc điểm nổi bật | Vai trò đề xuất trong đồ án |
| :--- | :--- | :--- | :--- |
| **Data mẫu của giảng viên** | Theo đề bài | Đúng chuẩn chấm điểm của môn học | Tập lõi bắt buộc (nếu có) để báo cáo kết quả chuẩn |
| **VizWiz-Captions** | Tiếng Anh | Ảnh **do chính người khiếm thị chụp** (mờ, lệch góc, tối, sinh hoạt thật) + nhãn `quality issues` | **Vũ khí ăn điểm thực tiễn:** Chứng minh model chuẩn thất bại trên ảnh người khiếm thị và cách nhóm khắc phục |
| **UIT-ViIC / KT-ViIC** | Tiếng Việt | Bộ ảnh caption tiếng Việt chuẩn học thuật | Dùng nếu nhóm làm ứng dụng **thuần Tiếng Việt** phục vụ người khiếm thị Việt Nam |
| **Flickr8k / Flickr30k** | Tiếng Anh | Nhẹ (~8k–30k ảnh), sạch, mỗi ảnh 5 captions | Dùng để test nhanh pipeline train & debug code trước khi chạy tập lớn |
| **TextCaps** | Tiếng Anh | Ảnh chứa văn bản (chai thuốc, bao bì, biển báo) | Dùng đánh giá riêng chế độ **Đọc chữ + Mô tả (OCR Fusion)** |

**Gợi ý xử lý ngôn ngữ thông minh (nếu dùng VizWiz tiếng Anh nhưng muốn App nói tiếng Việt):**
- **Cách 1 (Khuyên dùng nếu GPU vừa phải):** Huấn luyện End-to-End chuẩn trên VizWiz (Tiếng Anh) để có benchmark học thuật uy tín nhất, đồng thời tích hợp bước dịch mượt sang tiếng Việt ở tầng TTS/Narration hoặc chạy thêm thực nghiệm so sánh Pipeline Anh → Dịch Việt vs Fine-tune trực tiếp Tiếng Việt.
- **Cách 2 (Thuần Tiếng Việt):** Dùng `UIT-ViIC` kết hợp tập con `VizWiz` đã dịch & hiệu đính tay tập Test để huấn luyện trực tiếp mô hình tiếng Việt.

### 2.2. Lựa chọn Mô Hình theo Tài Nguyên GPU

| Cấu hình phần cứng | Baseline 0 & 1 (Cơ sở) | Improved Model (Cải tiến ăn điểm cộng) | Kỹ thuật tối ưu đi kèm |
| :--- | :--- | :--- | :--- |
| **Tier A (Phổ biến):** Google Colab Free / Kaggle (`T4 16GB` hoặc `2x T4`) | **Modern Baseline:** `BLIP-base` (`blip-image-captioning-base`, 247M) hoặc `ViT-GPT2` fine-tune Cross-Entropy chuẩn | **`BLIP-base` Improved** (Blind-Aug + Label Smoothing + Discriminative LR + **SCST CIDEr RL** + Beam Search) **HOẶC** `Florence-2-base` (LoRA) / `ViT + BartPho` (nếu thuần Việt) | Mixed Precision (`FP16`), Gradient Accumulation, LoRA (`r=16`), `SDPA`, Export `ONNX/FP16` |
| **Tier B (GPU mạnh):** RTX 3090/4090 (24GB) / A100 / Server Lab | `BLIP-base` hoặc `ViT-GPT2` fine-tune chuẩn | **`Qwen2-VL-2B-Instruct` (QLoRA)** hoặc `BLIP-large` / `Florence-2-large` | `BF16`, QLoRA 4-bit, `vLLM` / `ONNX Runtime` |

### 2.3. Các hướng Cải Tiến cụ thể để giành Điểm Cộng

1. **Blind-Specific Data Augmentation (`Exp 1` — Đạt):** Mô phỏng lỗi chụp thực tế của người khiếm thị (**Motion Blur, Defocus Blur, Low-light Gamma, Slight Tilt/Crop**) khi train → cải thiện điểm trên ảnh mờ/tối thực tế.
2. **Tối ưu Huấn luyện & Giải mã (`Exp 2` — Bản):**
   - Áp dụng **Gradual Unfreezing / LoRA** + **Cosine Annealing Warmup** + **Label Smoothing (0.1)**.
   - So sánh định lượng các chiến lược Decoding: **Greedy** vs **Beam Search (`k=3, 5`) + Length Penalty + `no_repeat_ngram_size=3`** (diệt lỗi lặp từ).
3. **Self-Critical Sequence Training (`Exp 3` — Bản):**
   - Sau giai đoạn Cross-Entropy (XE), tiếp tục fine-tune tối ưu trực tiếp điểm **CIDEr** để giải quyết *Exposure Bias* và *Loss-Metric Mismatch* (hoặc nâng cấp kiến trúc với QLoRA nếu GPU mạnh).
4. **An toàn chống ảo giác & Quality Gate (Đạt + Bản):**
   - Kiểm tra độ sắc nét (Laplacian Variance), độ sáng và phát hiện che ống kính *trước* khi đưa vào AI.
   - Kiểm tra độ tự tin (`avg_logprob`) của câu sinh ra: nếu dưới ngưỡng an toàn, chủ động cảnh báo độ không chắc chắn thay vì bịa đặt gây nguy hiểm.
5. **Assistive Context Fusion (`OCRSafety` + `TTS` — Sang):**
   - Tích hợp OCR nhẹ (`PaddleOCR` / `VietOCR` / `EasyOCR`) + gợi ý vị trí vật cản cơ bản, ghép tự nhiên vào câu nói không lặp ý với giọng `Edge-TTS` chỉnh được tốc độ.

### 2.4. Bộ Độ Đo Đánh Giá Toàn Diện

- **Độ đo NLP tự động (Automatic Metrics):** `BLEU-1/2/3/4`, `METEOR`, `ROUGE-L`, **`CIDEr`** (quan trọng nhất), và **`CLIPScore` / `BERTScore`**.
- **Độ đo Bền vững (Robustness Breakdown):** Tách bảng điểm trên **Toàn tập Test** vs **Tập ảnh mờ/thiếu sáng/khó (`is_hard=true`)**.
- **Độ đo Thành phần & Hệ thống:** Độ chính xác Quality Gate, Word Accuracy/CER của OCR, độ trễ End-to-End (ms), kích thước model (MB), VRAM (GB).
- **Đánh giá Thực tế (Blindfold Usability Test):** Thử nghiệm bịt mắt sử dụng điện thoại với 5 tình huống thực tế (chấm theo thang 1–5).

---

## 3. Tóm Tắt Phân Công 4 Thành Viên Độc Lập 100% (25% Mỗi Người)

> [!NOTE]
> Xem chi tiết đầy đủ chữ ký hàm, lịch việc từng tuần và checklist DoD của từng bạn tại file `TEAM_ROLES.md`.
> - **Độc lập tuyệt đối (Zero-Dependency):** Sau khi đóng băng `data/manifest.jsonl` và `shared/interfaces.py` vào **Ngày 1–2**, 4 bạn làm việc song song trong 4 thư mục riêng (`modules/dat/`, `modules/ban/`, `modules/sang/`, `modules/tai/`) mà **không phải chờ code hay checkpoint của nhau**.

| Thành viên | Thư mục sở hữu (25%) | Phụ trách Thực nghiệm ML | Plugin / Sản phẩm Bàn giao |
| :--- | :---: | :--- | :--- |
| **Đạt** | `modules/dat/` | Chuẩn bị `data/manifest.jsonl` + EDA + Train **`B1`** (Baseline) & **`E1`** (Blind-Aug) | `QualityGatePlugin` + `outputs/preds_b1_dat.json`, `preds_e1_dat.json` |
| **Bản** | `modules/ban/` | Train **`E2`** (LoRA/Decoding) & **`E3`** (SCST/Upgrade) + Bộ chấm chuẩn `evaluator.py` + Error Analysis | `CaptionPlugin` (tối ưu FP16 + Confidence Filter) + `preds_e2_ban.json`, `preds_e3_ban.json` |
| **Sang** | `modules/sang/` | Đánh giá định lượng **OCR** (`Word Acc/CER`) trên tập có chữ + Benchmark **TTS** & Spatial Safety | `OCRSafetyPlugin` + `TTSPlugin` (hợp nhất câu trợ năng + Edge-TTS) |
| **Tài** | `modules/tai/` | Chạy **`B0`** (Zero-shot Pretrained) + Đo End-to-End Latency + Điều phối **Blindfold Test** | `FastAPI Orchestrator` (4 Mock Plugins → Real) + **PWA Eyes-Free App** + Deploy HTTPS + Video Demo |

---

## 4. Lộ Trình Triển Khai Chi Tiết (8 Tuần — Kèm Bản Rút Gọn 4–6 Tuần)

### Phase 0 — Ngày 1–2 (Đầu Tuần 1): Đóng Băng Data & Hợp Đồng Kỹ Thuật
- **Mục tiêu:** Chốt 2 thứ dùng chung duy nhất để 4 bạn tách nhánh làm việc song song hoàn toàn.
- **Công việc:**
  - Xin data mẫu từ giảng viên; chốt ngôn ngữ (Anh / Việt / Song ngữ) và GPU (Colab/Kaggle/Local).
  - **Đạt** xuất bản `data/manifest.jsonl` (cố định `train/val/test`, seed=42, cờ `is_hard`, `has_text`).
  - **Cả nhóm** duyệt & đóng băng `shared/interfaces.py` (`QualityOutput`, `CaptionOutput`, `OCRSafetyOutput`, `SpeechOutput`).
  - **Tài** tạo repo Git và 4 nhánh cá nhân + bộ `mocks.py` để phát triển app ngay.

### Phase 1 — Tuần 1–5: Chạy Song Song Độc Lập 100% Trong 4 Thư Mục Riêng
- **Đạt (`modules/dat/`):** Hoàn thành EDA → `QualityGatePlugin` + 50 ảnh thực tế khó → Train xong **`B1`** & **`E1`** (Blind-Aug) → Pass `self_test.py`.
- **Bản (`modules/ban/`):** Hoàn thành `evaluator.py` → Nghiên cứu Decoding & Train **`E2`** (LoRA/Smoothing/Beam) → Train **`E3`** (SCST / Upgrade) → Đóng gói `CaptionPlugin` (FP16 + Confidence Filter) → Pass `self_test.py`.
- **Sang (`modules/sang/`):** Hoàn thành `OCRSafetyPlugin` (OCR + Spatial Hint) + đánh giá trên `has_text=true` → Hoàn thành `TTSPlugin` (Narration Formatter + Edge-TTS) + benchmark Latency → Pass `self_test.py`.
- **Tài (`modules/tai/`):** Hoàn thành FastAPI với `mocks.py` + PWA Eyes-Free (chạm 60% dưới, vuốt đổi chế độ, Haptic, Audio Cues, High-Contrast Dark Mode, ARIA, Web Speech API Voice Commands, Local History) → Chạy **`B0`** (Zero-shot) → Deploy HTTPS bản Mock → Pass `self_test.py`.

### Phase 2 — Tuần 6–7: Ngày Merge (0-Conflict), Chấm Bảng Tổng Hợp & Sửa Lỗi Thực Tế
- **Bước 1 — Merge 4 PR vào `main` (0% xung đột):** Chỉ merge khi `self_test.py` của từng người đạt Pass 100%.
- **Bước 2 — Chạy 2 lệnh tổng hợp:**
  - **Bản** chạy `evaluator.py` chấm đồng loạt tất cả `outputs/preds_*.json` (`B0, B1, E1, E2, E3`) → ra **Bảng Ablation Study duy nhất** + **Error Analysis Trước–Sau**.
  - **Tài** bật công tắc `USE_REAL_PLUGINS=true` trong `registry.py` → nối 4 Plugin thật thành 1 hệ thống hoàn chỉnh và deploy HTTPS bản thật.
- **Bước 3 — Integration Fix & Blindfold Usability Test:**
  - Xử lý lỗi thực tế khi ghép nối (xoay ảnh EXIF mobile, VRAM khi load đồng thời Caption + OCR, tinh chỉnh độ dài câu ghép TTS, chỉnh ngưỡng mờ/tối trên camera thật).
  - Cả nhóm thực hiện **8–10 lượt Blindfold Test** (mỗi bạn mời 2–3 người bịt mắt thử nghiệm 5 tình huống) và chốt **Release v1.0**.

### Phase 3 — Tuần 8: Báo Cáo Khoa Học, Video Demo & Bảo Vệ Đồ Án
- **Viết báo cáo chia đều 4 phần:** Đạt (Data, EDA, `B1`, `E1`, Quality Gate), Bản (`E2`, `E3`, Ablation, Error Analysis, Confidence Filter), Sang (OCR, Spatial Safety, TTS Narration Fusion), Tài (`B0`, System Architecture, Eyes-Free UX, Privacy & Blindfold Test).
- **Quay Video Demo (2–3 phút):** Cảnh thực tế người dùng bịt mắt cầm điện thoại thao tác bằng chạm/giọng nói và nghe loa đọc kết quả.
- **Tổng duyệt Q&A:** Chạy thử bảo vệ nội bộ và hoàn thiện `README.md`.

### Bảng Ánh Xạ Rút Gọn (Nếu thời gian môn học ngắn hơn 8 tuần)

| Thời lượng thực tế | Phase 0 (Đóng băng) | Phase 1 (4 Track Độc lập) | Phase 2 (Merge + Test + Fix) | Phase 3 (Báo cáo) |
| :--- | :--- | :--- | :--- | :--- |
| **Kế hoạch 6 tuần** | Ngày 1–2 | Ngày 3 – Hết Tuần 3 | Tuần 4 – Tuần 5 | Tuần 6 |
| **Kế hoạch 4 tuần (Nước rút)** | Ngày 1–2 | Ngày 3–17 (BLIP-base + Aug/Beam/LoRA + OCR/TTS + PWA) | Ngày 18–24 (Merge + Blindfold Test + Fix) | Ngày 25–28 |

---

## 5. Cấu Trúc Thư Mục Dự Án (`d:\NLP_CK`) & Quy Trình Git

### 5.1. Cấu trúc Repo chống xung đột Git 100%

```text
NLP_CK/
├── data/
│   ├── raw/                     # Ảnh thô (KHÔNG commit lên Git — dùng .gitignore)
│   └── manifest.jsonl           # ĐÓNG BĂNG NGÀY 2: train / val / test (seed=42)
├── shared/
│   └── interfaces.py            # ĐÓNG BĂNG NGÀY 2: QualityOutput, CaptionOutput, OCRSafetyOutput, SpeechOutput
├── modules/
│   ├── dat/                     # [ĐẠT - 25%] Data, B1/E1, QualityGatePlugin, self_test.py
│   ├── ban/                     # [BẢN - 25%] E2/E3, CaptionPlugin, evaluator.py, self_test.py
│   ├── sang/                    # [SANG - 25%] OCRSafetyPlugin, TTSPlugin, self_test.py
│   └── tai/                     # [TÀI - 25%] FastAPI (mocks + registry), PWA Eyes-Free, B0, self_test.py
├── outputs/                     # preds_b0_tai.json, preds_b1_dat.json, preds_e1_dat.json, preds_e2_ban.json, preds_e3_ban.json
├── reports/                     # Bảng Ablation CSV, biểu đồ loss/metrics, ảnh error analysis
├── tests/                       # test_integration.py (chạy lúc Merge Tuần 6)
├── ROADMAP.md
├── TEAM_ROLES.md
└── README.md
```

### 5.2. Quy trình Git cho 4 thành viên (0% Merge Conflict)
- Nhánh `main`: Luôn ổn định; ghép đủ 4 module ở Tuần 6.
- Nhánh cá nhân: `feat/dat-data-vision`, `feat/ban-improve-eval`, `feat/sang-ocr-tts`, `feat/tai-app-ux`.
- **Quy tắc an toàn:** Tuyệt đối không sửa ngoài thư mục `modules/<ten_minh>/` sau Ngày 2; không push ảnh thô hay file trọng số nặng (`.pt`, `.ckpt`, `.onnx`) lên Git (lưu checkpoint lên Hugging Face Hub / Google Drive chung).

---

## 6. Tiêu Chuẩn Thiết Kế Trợ Năng Cho Người Khiếm Thị (Accessibility Checklist)

- [ ] **Thao tác không cần nhìn (Eyes-Free Gestures):** Chạm bất kỳ đâu ở 60% phía dưới màn hình để chụp & nghe mô tả ngay; vuốt ngang đổi chế độ (*Mô tả nhanh* ↔ *Đọc chữ & An toàn* ↔ *Mô tả chi tiết*) có tự đọc tên chế độ; nhấn đúp nghe lại.
- [ ] **Phản hồi đa giác quan (Audio + Haptic):** Rung 1 nhịp + tiếng *tách* khi chụp; tiếng *bíp* nhẹ lặp đều khi đang xử lý; rung 2 nhịp khi có kết quả; rung dài cảnh báo khi ảnh quá mờ/tối.
- [ ] **Điều khiển bằng giọng nói (Voice Commands):** *"Chụp ảnh"*, *"Đọc chữ"*, *"Đọc lại"*, *"Chậm lại"*, *"Nhanh hơn"*.
- [ ] **Hỗ trợ người thị lực yếu (Low Vision):** High-Contrast Dark Mode (`#000000` / `#FFD600`, font ≥ `24px`, nút ≥ `64x64px`), đầy đủ `aria-label` và `aria-live="assertive"` tương thích TalkBack/VoiceOver.
- [ ] **Quyền riêng tư & An toàn:** Ảnh xử lý trên RAM và xóa ngay; luôn cảnh báo độ không chắc chắn thay vì bịa đặt nội dung.

---

## 7. Checklist Câu Hỏi Phản Biện Thường Gặp (Cả 4 Bạn Cùng Ôn)

1. **Về Dữ liệu:** *Ảnh của người khiếm thị (như VizWiz) khác gì ảnh thông thường (COCO/Flickr)? Nhóm đã xử lý mất cân bằng / ảnh nhiễu như thế nào?*
2. **Về Huấn luyện:** *Tại sao dùng Warmup + Cosine Annealing và Label Smoothing? Làm sao phát hiện và ngăn chặn Overfitting?*
3. **Về Độ đo NLP:** *Tại sao `CIDEr` quan trọng hơn `BLEU` trong Image Captioning? Hạn chế của độ đo n-gram là gì và vì sao bổ sung `BERTScore`/`CLIPScore`?*
4. **Về Cải tiến (Điểm cộng):** *Từng cải tiến (`E1`, `E2`, `E3`) đóng góp tăng bao nhiêu điểm trong bảng Ablation Study? Tại sao SCST (RL) giúp tăng CIDEr?*
5. **Về Thực tế & An toàn:** *Nếu ảnh mờ/tối hoặc model không tự tin trên nhãn thuốc, ứng dụng xử lý thế nào? Độ trễ tổng từ lúc chạm đến lúc phát tiếng là bao nhiêu?*

---

## 8. Bảng Mẫu Theo Dõi Thực Nghiệm (Experiment Log Template)

| Exp ID | Mô hình & Cấu hình | Phụ trách | BLEU-4 | METEOR | ROUGE-L | CIDEr | CLIPScore / BERTScore | CIDEr (Ảnh khó) | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | Zero-shot Pretrained | Tài | - | - | - | - | - | - | - |
| `B1` | Baseline (Standard XE + Greedy) | Đạt | - | - | - | - | - | - | - |
| `E1` | `B1` + Blind-Specific Augmentation | Đạt | - | - | - | - | - | - | - |
| `E2` | LoRA / Cosine LR / Smoothing + Beam Search | Bản | - | - | - | - | - | - | - |
| `E3` | `E2` + SCST (CIDEr RL) / Model nâng cấp | Bản | - | - | - | - | - | - | - |
| `E4` | Full Assistive System (QG + Caption + OCR/TTS) | Cả nhóm | - | - | - | - | - | - | *(End-to-End)* |
