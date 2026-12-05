# 🧩 Phân Công Độc Lập Tuyệt Đối (Zero-Dependency Plugin Architecture): Đạt — Bản — Sang — Tài

> [!IMPORTANT]
> **Nguyên tắc vàng để 4 người KHÔNG PHỤ THUỘC NHAU (chỉ chung Data):**
> 1. **Ngày 1–2 (Bước chung duy nhất):** Cả nhóm chốt cứng 2 thứ rồi **đóng băng**: bộ dữ liệu `data/manifest.jsonl` (chia sẵn `train/val/test`) và file hợp đồng `shared/interfaces.py`.
> 2. **Từ Ngày 3 → Hết Tuần 5 (Chạy song song 100%):** Mỗi bạn làm việc trong **1 thư mục riêng biệt hoàn toàn** (`modules/dat/`, `modules/ban/`, `modules/sang/`, `modules/tai/`), có script tự test độc lập. Dù 1 bạn bận thi 1 tuần, **3 bạn còn lại vẫn làm đủ 100% tiến độ mà không bị đứng hình!**
> 3. **Tuần 6–7 (Ngày Merge & Sửa):** Vì 4 thư mục tách rời nên **0% xung đột Git (Zero Merge Conflict)**. Chỉ cần merge 4 nhánh, bật công tắc `USE_REAL_PLUGINS=true` trong `registry.py`, chạy chấm chéo bảng kết quả và sửa các lỗi ghép nối thực tế.

---

## 1. Sơ Đồ Kiến Trúc Độc Lập 100% (Chỉ Chung Data)

```mermaid
flowchart TD
    DATA["NGÀY 1-2 (ĐÓNG BĂNG): data/manifest.jsonl + shared/interfaces.py"]

    DATA --> DAT["Đạt (25% - modules/dat/) : Model Track A (Baseline + Blind-Aug) + QualityGate Plugin"]
    DATA --> BAN["Bản (25% - modules/ban/) : Model Track B (Improved LoRA/Decoding/SCST) + Caption Plugin + Evaluator"]
    DATA --> SANG["Sang (25% - modules/sang/) : Model Track C (OCR + Safety Spatial) + TTS Plugin"]
    DATA --> TAI["Tài (25% - modules/tai/) : FastAPI + Eyes-Free PWA (dùng Mock Plugins) + Zero-Shot B0"]

    DAT --> MERGE["TUẦN 6 (MERGE 0-CONFLICT): Bật USE_REAL_PLUGINS=true & Chấm bảng Ablation"]
    BAN --> MERGE
    SANG --> MERGE
    TAI --> MERGE
    MERGE --> FIX["TUẦN 6-7: Integration Test, Blindfold Usability Test & Fix Bug"]
```

---

## 2. Hai Thứ Duy Nhất Chốt Chung Ngày 1–2 (Đóng Băng Tới Cuối Kỳ)

### 2.1. Cấu trúc thư mục chống xung đột Git 100%
```text
NLP_CK/
├── data/
│   ├── raw/                     # Ảnh thô (không push Git, tải cùng 1 link Drive/Kaggle)
│   └── manifest.jsonl           # ĐÓNG BĂNG NGÀY 2: cố định train / val / test (seed=42)
├── shared/
│   └── interfaces.py            # ĐÓNG BĂNG NGÀY 2: Input/Output chuẩn của 4 Plugin
├── modules/
│   ├── dat/                     # 100% của ĐẠT (không ai khác sửa thư mục này)
│   ├── ban/                     # 100% của BẢN (không ai khác sửa thư mục này)
│   ├── sang/                    # 100% của SANG (không ai khác sửa thư mục này)
│   └── tai/                     # 100% của TÀI (không ai khác sửa thư mục này)
└── outputs/                     # Lưu kết quả predictions_*.json để chấm chéo lúc Merge
```

### 2.2. File hợp đồng duy nhất `shared/interfaces.py` (Chốt chung 15 phút ngày đầu)
Mỗi thành viên chỉ cần code Plugin của mình **nhận đúng Input và trả đúng Output** bên dưới — không cần biết bên trong code của 3 bạn kia viết thế nào:

```python
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class QualityOutput:                  # ĐẠT trả về
    is_usable: bool
    issues: List[str]                 # VD: ["too_blurry", "too_dark", "occluded"]
    blur_score: float
    brightness: float
    guidance_text: str                # Câu nhắc chụp lại khi ảnh lỗi

@dataclass
class CaptionOutput:                  # BẢN trả về (hoặc Đạt nếu muốn chạy fallback Baseline)
    caption: str
    confidence: float                 # 0.0 -> 1.0
    is_uncertain: bool                # True nếu nghi ngờ ảo giác (dưới ngưỡng an toàn)
    latency_ms: float

@dataclass
class OCRSafetyOutput:                # SANG trả về (Plugin 1)
    ocr_text: str                     # Chữ đọc được từ nhãn thuốc/biển báo ("" nếu không có)
    spatial_hint: str                 # Gợi ý vị trí/vật cản: VD "ở giữa", "bên phải" ("" nếu không cần)
    confidence: float
    latency_ms: float

@dataclass
class SpeechOutput:                   # SANG trả về (Plugin 2)
    spoken_text: str                  # Câu hoàn chỉnh đã hợp nhất caption + OCR cho người khiếm thị
    audio_base64: Optional[str]       # File âm thanh mp3/wav dạng base64 từ TTS
    latency_ms: float
```

Và chuẩn file dự đoán cho bảng so sánh thực nghiệm NLP (`outputs/preds_<ten_exp>.json`):
```json
[
  {"image_id": "img_0001", "prediction": "A white medicine bottle on a table.", "latency_ms": 320.5}
]
```

---

## 3. Phân Công Chi Tiết 4 Module Độc Lập (25% × 4 — ~48–50h/người)

---

### 👤 1. ĐẠT (`modules/dat/`) — Track A: Data + Baseline & Blind-Aug + Quality Gate (25% | ~48h)

- **Phụ thuộc ai?** ❌ **KHÔNG AI CẢ** (chỉ đọc `data/manifest.jsonl`).
- **Tự chịu trách nhiệm trọn gói 3 sản phẩm độc lập:**
  1. **Chuẩn bị Data đóng băng (Ngày 1–2):** Xin data từ giảng viên + gom thêm dataset (`VizWiz-Captions` / `UIT-ViIC`), làm sạch, chia cố định `train/val/test` (80/10/10, gắn cờ `is_hard`, `has_text`) thành `data/manifest.jsonl` + EDA (`modules/dat/eda.ipynb`).
  2. **Model Track A (`B1` & `E1` — Tự viết script train/eval độc lập trong `modules/dat/`):**
     - Train **Baseline chuẩn (`B1`)**: Fine-tune chuẩn Cross-Entropy + Greedy Decode (VD: `BLIP-base` hoặc `ViT-GPT2`).
     - Xây **Blind-Specific Augmentation** (giả lập rung tay mờ, tối, lệch góc của người khiếm thị) và train **`Exp 1` (`E1`)**.
     - Tự xuất `outputs/preds_b1_dat.json` và `outputs/preds_e1_dat.json` + vẽ đồ thị Train/Val Loss của Track A.
  3. **Plugin `QualityGate` (`modules/dat/quality_gate_plugin.py`):**
     - Hàm `check_quality(image_bytes: bytes) -> QualityOutput`: kiểm tra ảnh mờ (Laplacian Variance), quá tối/cháy sáng (Luminance), bị ngón tay che ống kính (Entropy/Std thấp) + sinh câu nhắc giọng nói hướng dẫn chụp lại.
     - Tạo bộ 50 ảnh thực tế khó (phòng tối, rung tay, nhãn thuốc) để tự test Plugin.
- **Lệnh tự kiểm thử trước khi Merge:**
  - `python modules/dat/self_test.py` → Pass kiểm tra Quality Gate (< 30ms/ảnh, độ chính xác ≥ 85%) và tồn tại đủ 2 file `outputs/preds_b1_dat.json`, `outputs/preds_e1_dat.json`.
- **Phần Báo cáo & Q&A:** Dataset, EDA, Baseline `B1`, Blind-Augmentation `E1` & Image Quality Gate.

---

### 👤 2. BẢN (`modules/ban/`) — Track B: Improved Model (Ăn Điểm Cộng) + Evaluator + Caption Plugin (25% | ~50h)

- **Phụ thuộc ai?** ❌ **KHÔNG AI CẢ** (chỉ đọc `data/manifest.jsonl` — tự load pretrained model từ Hugging Face, **không phải chờ checkpoint hay code train của Đạt!**).
- **Tự chịu trách nhiệm trọn gói 3 sản phẩm độc lập:**
  1. **Model Track B (`E2` & `E3` — Cải tiến chuyên sâu giành điểm cộng):**
     - **`Exp 2` (`E2`):** Áp dụng **LoRA / Gradual Unfreezing + Label Smoothing (0.1) + Cosine Warmup** + thí nghiệm **Decoding** (Beam Search `k=3,5` + `length_penalty` + `no_repeat_ngram_size=3` diệt lỗi lặp từ).
     - **`Exp 3` (`E3`):** Chọn **1** hướng nâng cấp chuyên sâu phù hợp GPU (**SCST — CIDEr Reinforcement Learning** *hoặc* kiến trúc mạnh hơn như `Florence-2-LoRA` / `ViT-BartPho` / `Qwen2-VL-QLoRA`).
     - Tự xuất `outputs/preds_e2_ban.json` và `outputs/preds_e3_ban.json` + biểu đồ Loss/Reward.
  2. **Plugin `CaptionEngine` (`modules/ban/caption_plugin.py`):**
     - Hàm `predict_caption(image_bytes: bytes, mode: str = "fast") -> CaptionOutput` (`mode="fast"` dùng beam nhỏ nhanh; `mode="detail"` dùng beam/độ dài cao hơn).
     - Tích hợp **Tối ưu tốc độ (`FP16` / `SDPA` / `ONNX`)** + **Confidence Filter chống ảo giác** (nếu `avg_logprob` thấp dưới ngưỡng hiệu chỉnh trên tập Val → đặt `is_uncertain=True`).
  3. **Bộ chấm chuẩn tự động (`modules/ban/evaluator.py`):**
     - Độc lập chấm `BLEU-1..4`, `METEOR`, `ROUGE-L`, **`CIDEr`**, **`BERTScore`/`CLIPScore`** (tách riêng Toàn tập Test vs Tập ảnh khó `is_hard=true`).
     - Trong lúc làm việc thì tự chấm cho `E2`, `E3`; **đến Tuần 6 Merge chỉ cần chạy 1 lệnh chấm đồng loạt tất cả file `outputs/preds_*.json` của cả 4 người** để ra Bảng Ablation Study duy nhất + Error Analysis!
- **Lệnh tự kiểm thử trước khi Merge:**
  - `python modules/ban/self_test.py` → Pass kiểm tra `CaptionPlugin` chạy 50 ảnh liên tiếp không lỗi VRAM OOM, Latency < 1.5s, đúng chuẩn `CaptionOutput`, và có đủ 2 file `outputs/preds_e2_ban.json`, `outputs/preds_e3_ban.json`.
- **Phần Báo cáo & Q&A:** Kỹ thuật Cải tiến (`E2`, `E3`), Tối ưu suy luận, Chống ảo giác, Bảng Ablation & Error Analysis.

---

### 👤 3. SANG (`modules/sang/`) — Track C: OCR, Spatial Safety & Speech Engine (TTS) (25% | ~48h)

- **Phụ thuộc ai?** ❌ **KHÔNG AI CẢ** (chỉ đọc `data/manifest.jsonl` cho tập ảnh có chữ `has_text=true` và tự test bằng câu caption mẫu).
- **Tự chịu trách nhiệm trọn gói 3 sản phẩm độc lập:**
  1. **Plugin 1 — `OCRSafetyPlugin` (`modules/sang/ocr_safety_plugin.py`):**
     - Hàm `analyze_text_and_safety(image_bytes: bytes, lang: str = "vi") -> OCRSafetyOutput`.
     - **OCR Engine:** Tích hợp OCR nhẹ (`PaddleOCR` / `VietOCR` / `EasyOCR`), lọc box độ tin cậy thấp (< 0.6), sắp xếp dòng đọc từ trên xuống dưới, loại bỏ ký tự nhiễu rác để đọc rõ **nhãn thuốc, chai nước, tiền giấy, biển báo**.
     - **Spatial / Safety Hint:** Nhận diện vị trí đồ vật chính/vật cản cơ bản (*bên trái / ở giữa / bên phải*) bằng object detector siêu nhẹ (`YOLOv8n`) hoặc phân vùng khung hình, ưu tiên cảnh báo an toàn.
     - **Thực nghiệm định lượng riêng của Sang:** Chấm độ chính xác OCR (`Word Accuracy` / `CER`) và tốc độ xử lý trên tập ảnh chứa chữ (`has_text=true` trong `manifest.jsonl` + 30 ảnh nhãn thuốc chụp thật).
  2. **Plugin 2 — `TTSPlugin` (`modules/sang/tts_plugin.py`):**
     - Hàm `format_and_speak(caption_out: CaptionOutput, ocr_out: OCRSafetyOutput | None, lang: str, speech_rate: float) -> SpeechOutput`.
     - **Hợp nhất câu thông minh (Assistive Narration Formatter):** Tránh lặp ý giữa `caption` và `ocr_text`, ưu tiên câu ngắn gọn dễ nghe cho người khiếm thị; nếu `is_uncertain=True` thì chèn câu nhắc an toàn (*"Ảnh chưa đủ rõ để chắc chắn, có thể là..."*).
     - **Speech Synthesis:** Tích hợp `Edge-TTS` (giọng Việt/Anh tự nhiên, hỗ trợ chỉnh tốc độ `0.8x–1.5x` cho người khiếm thị quen nghe nhanh) + đo benchmark Latency TTS.
- **Lệnh tự kiểm thử trước khi Merge:**
  - `python modules/sang/self_test.py` → Pass kiểm tra đọc đúng nhãn thuốc mẫu (< 500ms), ghép câu tự nhiên không lặp ý, sinh ra file audio nghe rõ và đúng chuẩn `OCRSafetyOutput` + `SpeechOutput`.
- **Phần Báo cáo & Q&A:** Bài toán đọc văn bản (OCR) & định hướng không gian cho người khiếm thị, đánh giá OCR/TTS, thuật toán hợp nhất câu nói trợ năng.

---

### 👤 4. TÀI (`modules/tai/`) — Full-Stack App (Eyes-Free PWA + FastAPI + Deploy) & Zero-Shot B0 (25% | ~48h)

- **Phụ thuộc ai?** ❌ **KHÔNG AI CẢ** (dùng **4 Mock Plugins** cài sẵn đúng chuẩn `shared/interfaces.py` để phát triển & test hoàn chỉnh 100% ứng dụng từ Tuần 1!).
- **Tự chịu trách nhiệm trọn gói 3 sản phẩm độc lập:**
  1. **FastAPI Orchestrator + Plugin Registry (`modules/tai/backend/`):**
     - Viết `registry.py` có biến môi trường `USE_REAL_PLUGINS=false` (chạy 4 Mock Plugins có sẵn trong `modules/tai/backend/mocks.py` trong suốt Tuần 1–5; đến Tuần 6 chỉ đổi thành `true` là cắm thẳng Plugin của Đạt, Bản, Sang!).
     - Các endpoint: `GET /api/v1/health`, `POST /api/v1/describe` (`mode=fast|ocr|detail`, `lang=vi|en`, `speech_rate=0.8..1.5`).
     - Đảm bảo **Privacy-by-Design**: xử lý ảnh hoàn toàn trên RAM rồi xóa ngay, không lưu ảnh lên đĩa.
     - Viết `tests/test_api.py` + `Dockerfile` + cấu hình **Deploy HTTPS** (bắt buộc HTTPS để điện thoại cho phép mở Camera!).
  2. **Frontend PWA Eyes-Free (`modules/tai/frontend/` — React/Vite + Tailwind):**
     - Mở Camera sau điện thoại, cài được ra màn hình chính như app thật (`manifest.json`).
     - **Giao diện không cần nhìn:** Chạm 60% phía dưới màn hình = Chụp ngay; vuốt trái/phải = Đổi chế độ (*Mô tả nhanh* ↔ *Đọc chữ & An toàn* ↔ *Mô tả chi tiết*) có tự đọc tên chế độ; nhấn đúp = Nghe lại; nút bật đèn Flash; chỉnh tốc độ đọc.
     - **Phản hồi đa giác quan:** Rung Haptic (`navigator.vibrate`) + âm báo Audio Cues (*tách* khi chụp, *beep* khi đang chờ, rung 2 nhịp khi có kết quả, rung dài khi ảnh lỗi).
     - **Voice Commands nhẹ (`Web Speech API`):** *"Chụp ảnh"*, *"Đọc chữ"*, *"Đọc lại"*, *"Nhanh hơn"*, *"Chậm lại"*.
     - **Hỗ trợ thị lực yếu & Screen Reader:** High-Contrast Dark Mode (`#000000` / `#FFD600`, font ≥ 24px), đủ `aria-label` & `aria-live="assertive"` (TalkBack/VoiceOver), Local History trên `localStorage`.
  3. **Thực nghiệm ML độc lập (`Baseline 0 — Zero-Shot`):**
     - Tự chạy 1 script nhẹ trên `data/manifest.jsonl` đánh giá mô hình Pretrained gốc chưa fine-tune (`B0`), xuất `outputs/preds_b0_tai.json` → vừa cung cấp điểm mốc đầu tiên cho bảng Ablation, vừa giúp Tài nắm chắc quy trình chạy model khi bảo vệ!
- **Lệnh tự kiểm thử trước khi Merge:**
  - `python modules/tai/self_test.py` & mở PWA trên điện thoại với Mock Server → Pass toàn bộ thao tác chạm, vuốt, rung, âm báo, lệnh giọng nói, phát âm thanh mẫu và có file `outputs/preds_b0_tai.json`.
- **Phần Báo cáo & Q&A:** Kiến trúc hệ thống Plugin, Thiết kế Trợ năng Eyes-Free & WCAG, Quyền riêng tư, Kết quả Zero-Shot `B0` & Video Demo.

---

## 4. Lịch Trình 8 Tuần: 5 Tuần Chạy Song Song + 2 Tuần Merge & Sửa + 1 Tuần Báo Cáo

| Giai đoạn | Đạt (`modules/dat/`) | Bản (`modules/ban/`) | Sang (`modules/sang/`) | Tài (`modules/tai/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Ngày 1–2** *(Chung)* | Chốt & đóng băng `data/manifest.jsonl` | Chốt & đóng băng `shared/interfaces.py` | Kiểm tra ảnh có chữ `has_text` | Dựng khung Repo & `mocks.py` |
| **Tuần 1–2** *(Độc lập)* | Hoàn tất EDA + Code train `B1` + Khung `QualityGate` | Xây `evaluator.py` + Code `Exp 2` (LoRA/Decoding) | Xây `OCRSafetyPlugin` + thu thập ảnh test nhãn thuốc | Dựng FastAPI Mock + PWA Camera + Gestures + Haptic |
| **Tuần 3–4** *(Độc lập)* | Train xong **`B1`** & **`E1`** (Blind-Aug) + Test `QualityGate` | Train xong **`E2`** + Train **`E3`** (SCST / Upgrade) | Chấm thực nghiệm OCR/Safety + Xây `TTSPlugin` (Edge-TTS) | Hoàn thiện High-Contrast, Voice UI, Local History + chạy **`B0`** |
| **Tuần 5** *(Chốt Module)* | Chạy `self_test.py` pass 100% + xuất `preds_b1`, `preds_e1` | Đóng gói `CaptionPlugin` (FP16 + Confidence) + `self_test.py` pass | Đóng gói 2 Plugin + `self_test.py` pass + benchmark Latency | Hoàn thiện `Dockerfile`, Deploy HTTPS (Mock) + `self_test.py` pass |
| **Tuần 6** *(NGÀY MERGE)* | Merge PR `modules/dat/` (0 conflict) → Fix ngưỡng QG trên mobile | Merge PR `modules/ban/` → **Chạy `evaluator.py` chấm đồng loạt `B0, B1, E1, E2, E3`** | Merge PR `modules/sang/` → Tinh chỉnh câu ghép thực tế với output Bản | Merge PR `modules/tai/` → **Bật `USE_REAL_PLUGINS=true`** → Deploy bản thật |
| **Tuần 7** *(TEST & SỬA)* | Sửa bug Quality Gate + chạy 2–3 ca Blindfold Test | Làm Error Analysis tổng hợp + chạy 2–3 ca Blindfold Test | Sửa bug OCR/TTS ngoài thực tế + chạy 2–3 ca Blindfold Test | Điều phối Blindfold Test + Fix lỗi UX/Latency → **Chốt Release v1.0** |
| **Tuần 8** *(BẢO VỆ)* | Viết phần báo cáo + Slide | Viết phần báo cáo + Slide | Viết phần báo cáo + Slide | Viết phần báo cáo + Slide + Quay dựng Video Demo |

---

## 5. Checklist Ngày Merge (Tuần 6 — Đúng 3 Bước Gọn Gàng)

1. **Bước 1 — Merge 4 PR vào `main` (15 phút, 0 conflict):**
   - Mỗi người chỉ được phép bấm Merge khi lệnh `python modules/<ten>/self_test.py` của riêng mình đã **PASS 100%**.
2. **Bước 2 — Chạy 2 lệnh tổng hợp toàn hệ thống (30 phút):**
   - **Lệnh ML (Bản chạy):** `python modules/ban/evaluator.py --all-preds outputs/preds_*.json` → Tự sinh Bảng Ablation Study hoàn chỉnh (`B0` của Tài → `B1, E1` của Đạt → `E2, E3` của Bản).
   - **Lệnh App (Tài bật):** Đổi `USE_REAL_PLUGINS=true` trong `modules/tai/backend/registry.py` và chạy `pytest tests/test_integration.py` kiểm tra toàn bộ luồng *Ảnh → Đạt (QualityGate) → Bản (Caption) + Sang (OCR/Safety) → Sang (TTS) → Tài (PWA)*.
3. **Bước 3 — Sửa lỗi ghép nối & Blindfold Test (Tuần 6–7):**
   - Chỉ tập trung xử lý 4 nhóm lỗi thường gặp khi ghép thật: (1) Ảnh chụp từ điện thoại xoay ngang EXIF orientation, (2) VRAM GPU khi load đồng thời Caption + OCR/YOLO, (3) Câu ghép caption + OCR hơi dài khi đọc loa, (4) Ngưỡng mờ/tối trên camera điện thoại thật.
