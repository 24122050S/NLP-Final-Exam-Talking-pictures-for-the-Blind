# Talking Pictures for the Blind — Vietnamese Historical Illustrated Books & Textbooks

Hệ thống trợ năng chuyển đổi hình minh họa trong **sách tranh và SGK Lịch sử Việt Nam** (tranh minh họa, bản đồ, biểu đồ, dòng thời gian, sơ đồ) thành **mô tả tiếng Việt trung thực (ít ảo giác lịch sử)** và **giọng đọc tiếng Việt đa mức độ** (*ngắn gọn / trung bình / chi tiết*).

Tài liệu này hướng dẫn cài đặt môi trường, thứ tự chạy lại từng module/notebook và cách đối chiếu số liệu trong các báo cáo tại thư mục `reports/`.

---

## 1. Kiến Trúc Pipeline 4 Plugin Độc Lập

```text
Ảnh hình minh họa (+ ngữ cảnh trang)
  -> [Đạt - Track A] QualityGatePlugin   (kiểm tra mờ/tối/độ phân giải, cờ adaptive preprocessing)
  -> [Sang - Track C] OCRSafetyPlugin    (RapidOCR PP-OCRv6 + VietOCR + Recursive XY-Cut + Adaptive Preproc)
  -> [Bản - Track B] CaptionPlugin       (QLoRA VLM: OCR- & Page-Context Grounded + Confidence Filter)
  -> [Sang - Track C] TTSPlugin          (làm sạch Markdown/preamble, chuẩn hóa thuật ngữ lịch sử, Edge-TTS 3 mức)
  -> [Tài - Track D] FastAPI + Web Demo  (hỗ trợ ARIA/bàn phím/screen reader + đo E2E latency)
```

Hợp đồng dữ liệu dùng chung được giữ cố định tại `shared/interfaces.py`.

---

## 2. Cấu Trúc Thư Mục

```text
.
├── Dataset/                         # Dữ liệu gốc 14 cuốn (1.629 ảnh crop; KHÔNG commit lên Git)
├── data/
│   ├── manifest.jsonl               # Book-level split cố định: Train=1.183 | Val=210 | Test=236
│   └── gold_test_subset.jsonl       # 60 mẫu Test phân tầng dùng để duyệt tay hiệu đính lịch sử
├── shared/
│   └── interfaces.py                # 4 dataclass dùng chung: Quality, Caption, OCRSafety, Speech
├── modules/
│   ├── dat/                         # [Track A] EDA, manifest, QualityGatePlugin, B1/E1 runner
│   ├── ban/                         # [Track B] QLoRA E2/E3, CaptionPlugin, evaluator.py
│   ├── sang/                        # [Track C] OCRSafetyPlugin, TTSPlugin, OCR cache & robustness eval
│   └── tai/                         # [Track D] B0 zero-shot, LLM-as-a-Judge & Entity F1, FastAPI Web Demo
├── outputs/
│   ├── ocr_cache_all.json           # Cache OCR trên toàn bộ 1.629 ảnh (516 ảnh có chữ)
│   ├── preds_b0_tai.json            # Dự đoán B0 (N=236)
│   ├── preds_b0_qwen25vl_zeroshot.json  # Dự đoán B0 Qwen2.5-VL-3B zero-shot (N=236)
│   ├── preds_e2_ban.json            # Dự đoán E2 Qwen2.5-VL-3B grounded (N=236)
│   ├── preds_e2_greedy_ablation.json # Ablation decoding greedy (N=60)
│   └── preds_e3_ban.json            # Dự đoán E3 Qwen2-VL-2B grounded (N=236)
├── reports/                         # Bảng số liệu (.md/.json/.tex), bản nháp báo cáo/slide, biểu đồ PNG
├── ROADMAP.md                       # Lộ trình chi tiết đồ án
└── TEAM_ROLES.md                    # Phân công 4 thành viên & checklist
```

---

## 3. Yêu Cầu Môi Trường & Cài Đặt

### 3.1. Yêu cầu chung
- **Python:** 3.10–3.12 *(Colab có thể chạy 3.12/3.13; xem lưu ý cài `vietocr` bên dưới)*.
- **CPU cục bộ:** Đủ để chạy `manifest.jsonl`, EDA, `QualityGatePlugin`, `evaluator.py` (không `--with-bertscore`), `judge_eval.py` (chế độ `heuristic` hoặc `gemini`), và Web Demo chế độ mock/Gemini.
- **GPU (khuyến nghị Kaggle / Google Colab T4 16GB trở lên):** Dùng cho OCR hàng loạt (`build_ocr_cache.py`), huấn luyện QLoRA (`B1/E1/E2/E3`), inference VLM (`B0/B1/E1/E2/E3`) và `BERTScore`.

### 3.2. Cài đặt thư viện theo từng phần

Tạo môi trường ảo (khuyến nghị):

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

Cài đặt dependencies theo nhu cầu:

```bash
# Track A (Đạt - EDA, manifest, QualityGatePlugin)
pip install -r modules/dat/requirements.txt

# Track B (Bản - QLoRA VLM, BERTScore, evaluator)
pip install -r modules/ban/requirements.txt

# Track C (Sang - OCR hybrid, Adaptive Preproc, Edge-TTS)
pip install -r modules/sang/requirements.txt
# Lưu ý trên Python 3.12/3.13 (Colab), cài vietocr với --no-deps để giữ Pillow/NumPy mới:
pip install --no-deps vietocr

# Track D (Tài - FastAPI Web Demo, judge_eval, benchmark_e2e)
pip install -r modules/tai/requirements.txt
```

> **Biến môi trường tùy chọn (không commit secret):** Nếu chạy Web Demo với Gemini Vision hoặc `judge_eval.py --backend gemini`, đặt `GEMINI_API_KEY` trong file `.env` (hoặc biến môi trường).

---

## 4. Chuẩn Bị Dữ Liệu

1. Giải nén bộ dữ liệu 14 cuốn sách vào thư mục gốc `Dataset/` sao cho khớp đường dẫn trong `data/manifest.jsonl`, ví dụ:
   - `Dataset/Hai Ba Trung/LSVNBT_T.06.jsonl`
   - `Dataset/Hai Ba Trung/Hai Ba Trung_Crop/figure_page2_0.png`
   - `Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl`
2. **Không cần chạy lại OCR nếu chỉ muốn đối chiếu kết quả VLM:** repo đã có sẵn `data/manifest.jsonl` (1.629 dòng) và `outputs/ocr_cache_all.json` (1.629 ảnh, 516 ảnh có chữ).

---

## 5. Thứ Tự Chạy Lại Toàn Bộ Thực Nghiệm

Chạy tất cả các lệnh từ **thư mục gốc repo**.

### Bước 1 — Dữ liệu, EDA & QualityGate (Track A — Đạt)
```bash
# 1. Tạo / xác minh manifest chia theo đầu sách (train=1183, val=210, test=236)
python modules/dat/build_manifest.py

# 2. Chạy EDA & xuất báo cáo chất lượng dữ liệu + 2 biểu đồ
python modules/dat/eda_audit.py

# 3. Đánh giá QualityGatePlugin trên 1.629 ảnh thật + 800 mẫu suy biến
python modules/dat/eval_quality_gate.py
```
**Đầu ra đối chiếu:** `data/manifest.jsonl`, `reports/dat_eda_report.md`, `reports/dat_quality_gate_eval.md`, `reports/charts/dat_*.png`.

### Bước 2 — OCR Hybrid, Adaptive Preprocessing & TTS (Track C — Sang)
*(Khuyến nghị chạy trên Google Colab GPU qua [modules/sang/colab_runner.ipynb](modules/sang/colab_runner.ipynb))*
```bash
# Kiểm tra nhanh không cần tải trọng số OCR
python modules/sang/build_ocr_cache.py --dry-run

# Xây dựng cache OCR cho toàn bộ 1.629 ảnh (resumable trên GPU)
python modules/sang/build_ocr_cache.py --device cuda --resume

# Đánh giá 4-way OCR ablation trên 55 ảnh lịch sử + TTS trên 70 caption
python modules/sang/eval_history_dataset.py --device cuda

# Sinh biểu đồ Track C
python modules/sang/generate_report_charts.py
```
**Đầu ra đối chiếu:** `outputs/ocr_cache_all.json`, `reports/sang_history_eval.md`, `reports/sang_history_robustness.md`, `reports/charts/`.

### Bước 3 — Huấn luyện & Suy luận các mô hình VLM (GPU Colab / Kaggle T4)

| Thực nghiệm | Mục tiêu | Script / Notebook | Đầu ra dự đoán |
| :--- | :--- | :--- | :--- |
| **`B0` (Tài)** | Zero-shot VLM (`image_only`) | `modules/tai/kaggle_b0_runner.ipynb` hoặc `python -m modules.tai.run_b0_zeroshot --backbone vintern --output outputs/preds_b0_tai.json` | `outputs/preds_b0_tai.json` *(đã có, N=236)* |
| **`B0` Qwen (Bản)** | Zero-shot `Qwen2.5-VL-3B-Instruct` | `modules/ban/kaggle_runner.ipynb` | `outputs/preds_b0_qwen25vl_zeroshot.json` *(đã có, N=236)* |
| **`B1` & `E1` (Đạt)** | Raw QLoRA vs Cleaned QLoRA (`image_only`) | `modules/dat/kaggle_runner_b1_e1.ipynb` hoặc `python modules/dat/run_b1_e1.py --exp all --stage all` | `outputs/preds_b1_dat.json`, `outputs/preds_e1_dat.json` *(chưa chạy xong)* |
| **`E2` (Bản)** | `Qwen2.5-VL-3B` + OCR & Page-Context Grounding | `modules/ban/kaggle_runner.ipynb` (phần tiếp: `kaggle_runner_part2.ipynb`, Colab: `colab_runner.ipynb`) hoặc `modules/ban/train_vlm_qlora.py` + `infer_vlm.py` | `outputs/preds_e2_ban.json` *(đã có, N=236)* |
| **`E3` (Bản)** | So sánh backbone `Qwen2-VL-2B-Instruct` Grounded | `modules/ban/kaggle_runner_e3.ipynb` | `outputs/preds_e3_ban.json` *(đã có, N=236)* |

Ví dụ lệnh huấn luyện & suy luận CLI cho `E2`:
```bash
python modules/ban/train_vlm_qlora.py \
  --backbone qwen25vl \
  --grounding-mode full_grounded \
  --output-dir checkpoints/e2_qwen25vl_grounded \
  --epochs 2 --grad-accum 8 --lr 2e-4

python modules/ban/infer_vlm.py \
  --backbone qwen25vl \
  --adapter-path checkpoints/e2_qwen25vl_grounded \
  --grounding-mode full_grounded \
  --decoding-preset balanced \
  --split test \
  --output outputs/preds_e2_ban.json \
  --resume
```

Kiểm tra cấu hình `B1/E1` cục bộ (CPU, không tải model):
```bash
python modules/dat/run_b1_e1.py --exp all --stage dry_run
```

### Bước 4 — Chấm điểm Tổng hợp & Error Analysis (Đối chiếu số liệu báo cáo)
```bash
# Bảng Ablation tự động (ROUGE-L, BLEU-4, METEOR, CIDEr-D, Entity F1, Rep-4g, Latency)
# Thêm --with-bertscore nếu chạy trên máy có GPU & bert-score
python modules/ban/evaluator.py --all-preds outputs/preds_*.json --with-bertscore

# Chấm Historical Entity F1 & LLM-as-a-Judge (chế độ offline: heuristic | API: gemini / openai)
python -m modules.tai.judge_eval \
  --manifest data/manifest.jsonl \
  --all-preds outputs/preds_*.json \
  --backend heuristic \
  --judge-samples 50 \
  --output-dir reports
```
**Đầu ra đối chiếu:**
- `reports/ban_ablation_table.md`, `reports/ban_ablation_table.tex`, `reports/ban_error_analysis.md`
- `reports/tai_judge_eval.md`, `reports/tai_judge_eval.tex`, `reports/tai_judge_rubric_appendix.md`

### Bước 5 — Benchmark E2E Latency & Chạy Web Demo Trợ Năng (Track D — Tài)
```bash
# Đo độ trễ End-to-End theo 3 mức nghe (concise / medium / detailed)
python -m modules.tai.benchmark_e2e --runs 15 --output-dir reports

# Chạy Web Demo (chế độ mặc định — không cần GPU)
uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000 --reload

# Chạy Web Demo với 4 real plugins:
# Linux / macOS / Git Bash:
USE_REAL_PLUGINS=true uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
# Windows PowerShell:
$env:USE_REAL_PLUGINS="true"; uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000`.

> **Lưu ý minh bạch:** File `reports/tai_e2e_latency.json` hiện lưu kết quả ở chế độ `gemini` với `active_plugins` dạng `mock` (chưa đo trên 4 real plugins cùng lúc).

---

## 6. Kiểm Thử Nhanh Từng Module (`self_test.py`)

```bash
python modules/dat/self_test.py
python modules/ban/self_test.py
python modules/sang/self_test.py
python modules/tai/self_test.py
```

---

## 7. Tóm Tắt Kết Quả Đã Có (Đối chiếu nhanh)

Chi tiết đầy đủ nằm tại [reports/ban_ablation_table.md](reports/ban_ablation_table.md), [reports/tai_judge_eval.md](reports/tai_judge_eval.md), [reports/sang_history_eval.md](reports/sang_history_eval.md), và [reports/dat_quality_gate_eval.md](reports/dat_quality_gate_eval.md).

- **VLM Captioning (Test, `N=236`):**
  - `B0` Zero-Shot Qwen2.5-VL-3B: ROUGE-L `14.12` | BLEU-4 `4.11` | CIDEr-D `0.256` | BERTScore `84.02` | Entity F1 `27.66`
  - `E2` Qwen2.5-VL-3B Grounded: ROUGE-L `27.00` | BLEU-4 `16.57` | CIDEr-D `0.895` | BERTScore `88.14` | Entity F1 `43.53`
  - `E3` Qwen2-VL-2B Grounded: ROUGE-L `23.23` | BLEU-4 `9.36` | CIDEr-D `0.384` | BERTScore `87.50` | Entity F1 `47.63`
  - *(Chưa có số liệu `B1`, `E1` — đang chờ chạy GPU.)*
- **LLM-as-a-Judge (`gemini-2.5-flash`, `N=50`):**
  - `b0_tai`: `1.84 / 5` | `b0_qwen25vl_zeroshot`: `1.55 / 5` | `e2_ban`: `2.37 / 5` | `e3_ban`: `2.32 / 5`
- **OCR Hybrid (`N=55` ảnh lịch sử thật, Tesla T4):**
  - `Exp A` EasyOCR raw: Token F1 `67.08%`, CER `0.3412`, WAcc `53.81%`
  - `Exp D` RapidOCR + VietOCR + XY-Cut + Adaptive: Token F1 `92.12%`, CER `0.1493`, WAcc `78.96%`
- **QualityGatePlugin (CPU):**
  - Clean False Reject (`N=1.629`): `0.0%` | Hard-Degraded F1 (`N=600`): `100.0%` | Latency p50: `28.24 ms`
