# Talking Pictures for the Blind — Vietnamese Historical Illustrated Books & Textbooks

Hệ thống trợ năng chuyển đổi **1.629 hình minh họa** trong **14 cuốn sách tranh & SGK Lịch sử Việt Nam** (tranh vẽ, bản đồ, biểu đồ, dòng thời gian, sơ đồ) thành **mô tả tiếng Việt trung thực lịch sử** và **giọng đọc tiếng Việt đa mức độ** (*ngắn gọn / trung bình / chi tiết*) cho học sinh khiếm thị.

Tài liệu này hướng dẫn chi tiết cách **kiểm chứng lại toàn bộ số liệu trong báo cáo trên CPU (~2–3 phút)**, cách **chạy Web Demo trợ năng**, và cách **chạy lại toàn bộ quá trình huấn luyện/suy luận trên GPU (Colab / Kaggle)**.

> **Kho tài nguyên Google Drive (Dataset 1.629 ảnh, Checkpoints `E2`/`E3`, gói nộp bài):** https://drive.google.com/drive/folders/1PKl2cRFnwlfmYP2Fj7on5IHkiPWOz4Aa?usp=sharing

---

## 1. Kiểm Chứng Nhanh Toàn Bộ Số Liệu Báo Cáo (Dành Cho Giảng Viên — CPU ~2–3 Phút)

> **Không cần GPU hay API key.** Từ thư mục gốc của repo (sau khi cài thư viện ở Mục 3 và có sẵn thư mục `Dataset/`):

```bash
python reproduce_metrics.py
```

Lệnh duy nhất này tự động chạy lại và kiểm chứng trực tiếp **5 hạng mục**:
1. **Track A (Đạt):** `modules/dat/self_test.py --check-gpu-preds` (**16/16 PASS** — xác minh `data/manifest.jsonl` đủ 1.629 ảnh, `0` rò rỉ sách, 4 mẫu degenerate, `QualityGatePlugin`, `preds_b1_dat.json` & `preds_e1_dat.json` đủ 236 ảnh).
2. **Track B (Bản):** `modules/ban/self_test.py --check-gpu-preds` (**15/15 PASS** — xác minh bộ lọc ảo giác lịch sử `HistoricalFactualityVerifier`, `CaptionPlugin`, `evaluator.py`, `preds_e2_ban.json` & `preds_e3_ban.json`).
3. **Track C (Sang):** `modules/sang/eval_tts_on_e2.py --skip-tts-network` (chạy lại benchmark `TTSPlugin` trực tiếp trên 236 đầu ra thật của `E2`: `100%` sạch Markdown/preamble, `100%` tuân thủ ngân sách từ 3 mức, `30/30` cảnh báo `is_uncertain`, LRU cache `< 2 ms`).
4. **Track D (Tài):** `modules/tai/self_test.py` (xác minh `PluginRegistry`, FastAPI + Web Demo WCAG AAA, `judge_eval.py`, và E2E latency benchmark).
5. **Tái tính toán & đối chiếu bảng Ablation 6 mô hình (`B0`, `B0-Tai`, `B1`, `E1`, `E2`, `E3`):** Chấm lại toàn bộ `outputs/preds_*.json` trên `Test N=236` và tập `Gold-60` xác minh tay (đủ 4 thành viên × 15 mẫu), đối chiếu sai số `≤ 0.02` với `reports/unified_team_ablation.json`.

*(Nếu muốn kiểm tra nhanh trong ~30 giây không chấm lại 236 mẫu: `python reproduce_metrics.py --quick`; nếu máy có CUDA GPU muốn tính lại cả `BERTScore`: `python reproduce_metrics.py --with-bertscore`.)*

---

## 2. Kiến Trúc Pipeline 4 Plugin & Cấu Trúc Thư Mục

```text
Ảnh hình minh họa (+ ngữ cảnh trang)
  -> [Đạt - Track A] QualityGatePlugin   (kiểm tra mờ/tối/độ phân giải trên CPU, p50 = 28.2 ms)
  -> [Sang - Track C] OCRSafetyPlugin    (RapidOCR PP-OCRv6 + VietOCR + Recursive XY-Cut + Adaptive Preproc)
  -> [Bản - Track B] CaptionPlugin       (QLoRA VLM + OCR/Page-Context Grounding + HistoricalFactualityVerifier)
  -> [Sang - Track C] TTSPlugin          (làm sạch Markdown/preamble, chuẩn hóa thuật ngữ lịch sử, Edge-TTS 3 mức)
  -> [Tài - Track D] FastAPI + Web Demo  (giao diện WCAG AAA, phím tắt, ARIA screen reader + đo E2E latency)
```

```text
.
├── Dataset/                            # 14 cuốn sách (1.417 trang, 1.629 ảnh PNG; nằm trong gói Drive nộp bài)
├── data/
│   ├── manifest.jsonl                  # Book-level split cố định: Train=1.183 | Val=210 | Test=236 (0 rò rỉ sách)
│   └── gold_test_subset.jsonl          # 60 mẫu Test phân tầng (60/60 đã xác minh trực quan: Đạt/Bản/Sang/Tài × 15)
├── shared/
│   └── interfaces.py                   # 4 dataclass dùng chung: QualityOutput, CaptionOutput, OCRSafetyOutput, SpeechOutput
├── modules/
│   ├── dat/                            # [Track A] EDA, manifest, QualityGatePlugin, B1/E1 Kaggle & Colab runners
│   ├── ban/                            # [Track B] QLoRA E2/E3, FactualityFilter, CaptionPlugin, evaluator.py, notebooks
│   ├── sang/                           # [Track C] OCRSafetyPlugin, TTSPlugin, OCR 55-fig/robustness/E2-TTS evals
│   └── tai/                            # [Track D] B0 zero-shot, LLM-as-a-Judge & Entity F1, FastAPI WCAG Web Demo
├── outputs/
│   ├── ocr_cache_all.json              # Cache OCR cho toàn bộ 1.629 ảnh (516 ảnh có chữ)
│   ├── preds_b0_qwen25vl_zeroshot.json # B0 Zero-Shot Qwen2.5-VL-3B (N=236)
│   ├── preds_b0_tai.json               # B0 Zero-Shot Qwen2-VL-2B (Tài, N=236)
│   ├── preds_b1_dat.json               # B1 Raw QLoRA Qwen2.5-VL-3B (Đạt, N=236)
│   ├── preds_e1_dat.json               # E1 Cleaned QLoRA Qwen2.5-VL-3B (Đạt, N=236)
│   ├── preds_e2_ban.json               # E2 Grounded QLoRA Qwen2.5-VL-3B (Bản, N=236)
│   ├── preds_e2_greedy_ablation.json   # Decoding ablation Greedy vs Balanced (N=60)
│   └── preds_e3_ban.json               # E3 Grounded QLoRA Qwen2-VL-2B (Bản, N=236)
├── reports/
│   ├── unified_team_ablation.md/.json  # Bảng tổng hợp 6 mô hình (Test-236 + Gold-60 xác minh tay)
│   ├── final_seminar_20_slides.md      # Bộ Slide Seminar hoàn chỉnh đúng 20 slide
│   ├── acl_short_paper/                # Mã nguồn LaTeX ACL Short Paper (main.tex, references.bib, README.md)
│   ├── charts/                         # Toàn bộ biểu đồ 300-DPI chuẩn báo cáo
│   └── {dat,ban,sang,tai}_*.md/.tex    # Báo cáo chi tiết từng Track & Error Analysis
├── reproduce_metrics.py                # 1 lệnh kiểm chứng tự động toàn bộ 4 track & số liệu báo cáo
├── ROADMAP.md
└── TEAM_ROLES.md
```

---

## 3. Yêu Cầu Môi Trường & Cài Đặt

- **Python:** 3.10–3.12 *(khuyến nghị tạo môi trường ảo `.venv`)*.
- **Chạy kiểm chứng số liệu & Web Demo (CPU):** Chỉ cần máy tính thường, không cần GPU.
- **Chạy lại huấn luyện & suy luận VLM / OCR hàng loạt (GPU):** Google Colab hoặc Kaggle `GPU T4 x2` (16GB VRAM).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Cài tối thiểu để chạy reproduce_metrics.py, evaluator.py, EDA, QualityGate & Web Demo (CPU):
pip install -r modules/dat/requirements.txt -r modules/tai/requirements.txt

# Cài thêm nếu chạy GPU training/inference VLM & BERTScore (Track B):
pip install -r modules/ban/requirements.txt

# Cài thêm nếu chạy lại Hybrid OCR + Edge-TTS (Track C):
pip install -r modules/sang/requirements.txt
pip install --no-deps vietocr
```

> **Biến môi trường tùy chọn (không commit secret):** Nếu chạy Web Demo với Gemini Vision hoặc `judge_eval.py --backend gemini`, đặt `GEMINI_API_KEY` trong tệp `.env` ở thư mục gốc.

---

## 4. Hướng Dẫn Chạy Lại Chi Tiết Từng Thực Nghiệm

### 4.1. Chạy lại trên CPU (EDA, QualityGate, Evaluator, Judge, TTS, Web Demo)

```bash
# 1. Track A — Tạo/xác minh manifest, EDA (1.629 ảnh) & QualityGatePlugin (1.629 sạch + 800 suy biến)
python modules/dat/build_manifest.py
python modules/dat/eda_audit.py
python modules/dat/eval_quality_gate.py

# 2. Track B — Chấm lại toàn bộ bảng Ablation & Error Analysis (thêm --with-bertscore nếu có GPU)
python modules/ban/evaluator.py --all-preds outputs/preds_*.json --manifest data/manifest.jsonl --gold-manifest data/gold_test_subset.jsonl

# 3. Track C — Chạy lại benchmark TTSPlugin trên 236 đầu ra thật của E2
python modules/sang/eval_tts_on_e2.py --skip-tts-network

# 3b. Cải tiến E4-Selective (OCR-Gated Routing) & Paired Bootstrap Significance (B=1.000)
python modules/ban/selective_routing_and_stats.py

# 4. Track D — Chấm Historical Entity F1 & Judge (offline: heuristic | API: gemini)
python -m modules.tai.judge_eval --manifest data/manifest.jsonl --all-preds outputs/preds_*.json --backend heuristic --judge-samples 50 --output-dir reports

# 5. Track D — Chạy Web Demo Trợ Năng WCAG AAA (mở http://127.0.0.1:8000)
uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4.2. Chạy lại Huấn luyện & Suy luận trên GPU (Colab / Kaggle Notebooks)

| Thực nghiệm | Mục tiêu | Notebook / CLI tái lập trên GPU | Đầu ra đã lưu sẵn |
| :--- | :--- | :--- | :--- |
| **OCR Cache + 55-fig Eval (Sang)** | `RapidOCR+VietOCR+XY-Cut+Adaptive` (1.629 ảnh & 55 ảnh benchmark) | `modules/sang/kaggle_runner.ipynb` *(Kaggle T4, `PREVIOUS="AUTO"`)* · `modules/sang/colab_runner.ipynb` · `modules/sang/eval_history_dataset.py` | `outputs/ocr_cache_all.json`, `reports/sang_history_eval.md` |
| **`B0` Zero-Shot (Tài)** | Zero-shot `Qwen2-VL-2B` (`image_only`) + Judge Eval | `modules/tai/kaggle_b0_runner.ipynb` *(Kaggle T4, `main`, `PREVIOUS="AUTO"`)* · `modules/tai/run_b0_zeroshot.py` | `outputs/preds_b0_tai.json` (`N=236`) |
| **`B0` Zero-Shot (Bản)** | Zero-shot `Qwen2.5-VL-3B` (`image_only`) | `modules/ban/kaggle_runner.ipynb` *(1 notebook gộp, `RUN_STAGE="B0"` hoặc `"ALL"`)* | `outputs/preds_b0_qwen25vl_zeroshot.json` (`N=236`) |
| **`B1` & `E1` (Đạt)** | Raw QLoRA vs Cleaned QLoRA (`Qwen2.5-VL-3B`, `image_only`) | `modules/dat/kaggle_runner_b1_e1.ipynb` *(Kaggle T4, `main`, `PREVIOUS="AUTO"`)* · `modules/dat/colab_runner_b1_e1.ipynb` · `modules/dat/run_b1_e1.py` | `outputs/preds_b1_dat.json`, `outputs/preds_e1_dat.json` (`N=236`) |
| **`E2` + Decoding (Bản)** | Grounded QLoRA `Qwen2.5-VL-3B` (OCR + Page Context) + Greedy Ablation | `modules/ban/kaggle_runner.ipynb` *(tự kế thừa checkpoint đệ quy `PREVIOUS="AUTO"`)* · `modules/ban/colab_runner.ipynb` | `outputs/preds_e2_ban.json` (`N=236`), `preds_e2_greedy_ablation.json` (`N=60`) |
| **`E3` Backbone (Bản)** | Compact Grounded QLoRA `Qwen2-VL-2B` + Factuality Filter | `modules/ban/kaggle_runner.ipynb` *(cùng 1 notebook gộp, tự nối tiếp sau `E2`)* | `outputs/preds_e3_ban.json` (`N=236`) |

> **Đồng bộ Kaggle `Add Input` & chạy đệ quy trên cả 4 Track (`main`):** Toàn bộ 4 notebook Kaggle (`modules/{dat,ban,sang,tai}/*kaggle*.ipynb`) đều clone trực tiếp từ nhánh **`main`**, tự động nhận diện bộ **`Dataset-History`** (dạng thư mục hoặc `.zip`) trong `/kaggle/input/`, và hỗ trợ **`PREVIOUS = "AUTO"`** — khi nối sang phiên mới chỉ cần bấm **Edit → + Add Input → Your Work → Notebooks → chọn Output của Version trước → Save & Run All** mà không cần sửa đường dẫn.

#### Hướng dẫn chạy chi tiết theo từng Track

1. **Track A — Đạt (`B1` Raw QLoRA vs `E1` Cleaned QLoRA):**
   - **Trên Kaggle GPU T4:** Mở [modules/dat/kaggle_runner_b1_e1.ipynb](modules/dat/kaggle_runner_b1_e1.ipynb) → chọn **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, **+ Add Input** bộ `Dataset-History` → giữ mặc định `PREVIOUS = "AUTO"`, `RUN_STAGE = "ALL"` (hoặc chọn riêng `"B1"`, `"E1"`, `"EVAL"`) → bấm **Save & Run All**. Checkpoint tự lưu mỗi 15 bước vào `/kaggle/working/dat_outputs/`; nếu chạm giới hạn 12 giờ, bấm **Edit → + Add Input → Your Work → chọn Output Version trước → Save & Run All** để nối tiếp. Đầu ra cuối: `dat_outputs_bundle.zip` (`preds_b1_dat.json`, `preds_e1_dat.json`, biểu đồ `dat_b1_e1_loss.png`, bảng Ablation kèm Gold-60 & BERTScore).
   - **Trên Google Colab Pro (L4 / A100, nhanh ~3–6×):** Mở [modules/dat/colab_runner_b1_e1.ipynb](modules/dat/colab_runner_b1_e1.ipynb) → chọn GPU L4/A100, đặt `Dataset-History.zip` vào `MyDrive/NLP_CK_Dat/` (hoặc bật `USE_KAGGLEHUB = True`) → **Run All** (~5–7 giờ trọn bộ trên A100, tự lưu trực tiếp vào Drive).

2. **Track B — Bản (`B0` Zero-Shot 3B → `E2` Grounded 3B + Greedy Ablation → `E3` Grounded 2B → Eval & Biểu đồ):**
   - **Trên Kaggle GPU T4 (1 notebook duy nhất):** Mở [modules/ban/kaggle_runner.ipynb](modules/ban/kaggle_runner.ipynb) → chọn **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, **+ Add Input** bộ `Dataset-History` → giữ `PREVIOUS = "AUTO"`, `RUN_STAGE = "ALL"` → bấm **Save & Run All**.
   - **Nối phiên đệ quy vượt giới hạn 12h:** Checkpoint huấn luyện (`resume.pt`) tự lưu mỗi 15 bước và suy luận lưu mỗi 15 ảnh vào `/kaggle/working/ban_outputs/`. Sang Version 2/3 chỉ cần bấm **Edit → + Add Input → Your Work → Notebooks → chọn Output của chính notebook ở Version trước → Save & Run All** (không cần sửa code; tự bỏ qua phần đã xong).
   - **Kiểm chứng nhanh chỉ chấm lại GPU `BERTScore` & 3 biểu đồ (~10–15 phút):** Gắn thêm `ban_outputs_bundle_full.zip` vào Kaggle Input, đặt `RUN_STAGE = "EVAL"` và `REEVALUATE = True` rồi chạy.
   - **Trên Google Colab:** Dùng [modules/ban/colab_runner.ipynb](modules/ban/colab_runner.ipynb) (đặt `Dataset-History.zip` tại `MyDrive/NLP_CK/`, lưu kết quả về `MyDrive/NLP_CK/ban_outputs/`).

3. **Track C — Sang (`Hybrid OCR Cache` 1.629 ảnh + `55-Fig Ablation` + `Adaptive Robustness` + `TTS` trên `E2`):**
   - **Trên Kaggle GPU T4 (~15–20 phút trọn bộ):** Mở [modules/sang/kaggle_runner.ipynb](modules/sang/kaggle_runner.ipynb) → chọn **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, **+ Add Input** bộ `Dataset-History` → bấm **Save & Run All**. `PREVIOUS = "AUTO"` tự resume `ocr_cache_all.json` mỗi 50 ảnh; đầu ra cuối là `sang_outputs_bundle.zip` gồm `ocr_cache_all.json` và toàn bộ báo cáo `sang_*`.
   - **Trên Google Colab:** Mở [modules/sang/colab_runner.ipynb](modules/sang/colab_runner.ipynb) → chọn GPU T4, mount Drive chứa `Dataset-*.zip` → chạy lần lượt các cell để tự sinh `ocr_cache_all.json`, bảng Ablation OCR 4 nhánh & biểu đồ 300-DPI.

4. **Track D — Tài (`B0` Zero-Shot 2B + `Entity F1` & `Gemini LLM-as-a-Judge`):**
   - **Trên Kaggle GPU T4 (~1,5–2 giờ trọn bộ):** Mở [modules/tai/kaggle_b0_runner.ipynb](modules/tai/kaggle_b0_runner.ipynb) → chọn **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, **+ Add Input** bộ `Dataset-History`. *(Tùy chọn)* Thêm Kaggle Secret `GEMINI_API_KEY` để chấm `LLM-as-a-Judge` thật bằng Gemini (nếu không thêm sẽ tự fallback sang `heuristic`). Bấm **Save & Run All** để xuất `tai_outputs_bundle.zip` (`preds_b0_tai.json`, `tai_judge_eval.*`, biểu đồ `tai_judge_entity_comparison.png`).

5. **Chạy Web Demo với đủ 4 Plugin thật trên GPU:** Xem hướng dẫn chi tiết từng bước ở **Mục 4.3** bên dưới.

### 4.3. Hướng Dẫn Chạy Web Demo *Editorial Studio* Trên GPU (Đủ 4 Plugin Thật)

Giao diện Web Demo trợ năng (`QualityGate` + `RapidOCR/VietOCR` + `E2/E3 QLoRA 4-bit` + `Edge-TTS`) hỗ trợ 2 cách chạy trực tiếp trên GPU:

#### Cách A — Chạy 1-Click trên Google Colab T4 GPU miễn phí *(Khuyến nghị)*
1. **Chuẩn bị tệp trên Google Drive:**
   - Tải hoặc thêm lối tắt (*Add shortcut to Drive*) từ kho tài nguyên của nhóm: https://drive.google.com/drive/folders/1PKl2cRFnwlfmYP2Fj7on5IHkiPWOz4Aa?usp=sharing
   - Đảm bảo có gói checkpoint `ban_outputs_bundle_full.zip` (hoặc thư mục `e2_qwen25vl_grounded` / `e3_qwen2vl2b_grounded`) trong Google Drive (ví dụ: `MyDrive/TalkingPictures/ban_outputs_bundle_full.zip`).
   - *(Tùy chọn)* Đặt thêm `Dataset-History.zip` vào `MyDrive/TalkingPictures/` để Cell 2 tự giải nén nhanh **4 ảnh tư liệu lịch sử mẫu** cho nút thử nhanh trên Web *(không bắt buộc — vẫn upload ảnh bất kỳ từ máy tính bình thường)*.
2. **Mở notebook [colab_web_demo_gpu.ipynb](colab_web_demo_gpu.ipynb) trên Google Colab:**
   - Vào menu **Runtime → Change runtime type → `T4 GPU` → Save**.
   - Ở **Cell 2**, chọn mô hình ở ô `MODEL_CHOICE`:
     - **`E2 (Qwen2.5-VL-3B)`**: chất lượng mô tả & độ bám chữ OCR cao nhất (`METEOR 37.00`).
     - **`E3 (Qwen2-VL-2B)`**: nhẹ hơn, suy luận nhanh gấp ~2 lần (`72 MB` adapter).
   - Bấm **Runtime → Run all** (lần đầu cài thư viện & tải trọng số mất ~3–5 phút).
3. **Mở giao diện Web Live:**
   - Khi **Cell 5** chạy xong, bấm nút **`Mở Talking Pictures Web Demo (GPU) ↗`** (sử dụng proxy chính chủ `google.colab.kernel.proxyPort(8000)` — ổn định, không bị lỗi DNS `trycloudflare.com` và không cần tài khoản `ngrok`).
   - Ảnh đầu tiên mất ~30–60 giây để nạp mô hình 4-bit vào VRAM; từ ảnh thứ 2 trở đi chạy nhanh hơn hẳn. Có thể chạy **Cell 6** bất kỳ lúc nào để xem mức VRAM và 40 dòng log server gần nhất.

#### Cách B — Chạy trực tiếp trên máy cá nhân / server có CUDA GPU (≥ 12–16 GB VRAM)
1. Cài đủ thư viện của cả 4 Track (xem Mục 3) và giải nén checkpoint `E2` (hoặc `E3`) vào `checkpoints/e2_qwen25vl_grounded/` (phải chứa đủ `adapter_config.json` và `adapter_model.safetensors`).
2. Khởi chạy FastAPI với đầy đủ 4 Plugin thật (tắt fallback Gemini để chạy 100% mô hình QLoRA cục bộ trên GPU):

```powershell
# Windows PowerShell:
$env:USE_REAL_PLUGINS = "true"
$env:BAN_ADAPTER_PATH = "checkpoints/e2_qwen25vl_grounded"
$env:DISABLE_GEMINI_VISION = "1"
uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Linux / macOS:
USE_REAL_PLUGINS=true BAN_ADAPTER_PATH=checkpoints/e2_qwen25vl_grounded DISABLE_GEMINI_VISION=1 \
uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
```

3. Mở trình duyệt tại **`http://127.0.0.1:8000`** và kiểm tra **`http://127.0.0.1:8000/api/health`** để xác nhận cả 4 plugin (`quality_gate`, `ocr_safety`, `caption_vlm`, `tts`) đều ở trạng thái `"real"`. *(Đổi sang `checkpoints/e3_qwen2vl2b_grounded` nếu muốn chạy bản 2B nhẹ và nhanh gấp ~2 lần.)*

---

## 5. Bảng Tóm Tắt Kết Quả Đã Xác Minh (Khớp 100% Báo Cáo ACL & Slide)

### 5.1. VLM Dense Captioning — Ablation 6 Mô Hình (`Test N=236` & `Gold-60` Xác Minh Tay)
Chi tiết: [reports/unified_team_ablation.md](reports/unified_team_ablation.md), [reports/dat_ablation_5way.md](reports/dat_ablation_5way.md), [reports/tai_judge_eval.md](reports/tai_judge_eval.md).

| Thực nghiệm | ROUGE-L (236) | BLEU-4 (236) | METEOR (236) | CIDEr-D (236) | BERTScore (236) | Ent. F1 (236) | METEOR (Gold-60) | OCR Rec (Gold-60) | Judge (1–5) | p50 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: Zero-Shot `Qwen2.5-VL-3B` | 14.12 | 4.11 | 17.43 | 0.256 | 84.02 | 27.66 | 19.11 | 53.77 | 1.61 | 22.4 |
| `B0`: Zero-Shot `Qwen2-VL-2B` (Tài) | 14.69 | 3.27 | 16.54 | 0.189 | 84.72 | 38.72 | 19.38 | 64.77 | 1.86 | **15.5** |
| `B1`: Raw QLoRA (Đạt) | 26.98 | 14.99 | 35.20 | 0.823 | 88.07 | 46.24 | 33.95 | **74.16** | 2.44 | 51.0 |
| **`E1`: Cleaned QLoRA (Đạt)** | **28.04** | **16.79** | 36.93 | **0.943** | **88.30** | **48.98** | **34.83** | 72.51 | 2.55 | 47.1 |
| **`E2`: Grounded 3B (Bản)** | 27.00 | 16.57 | **37.00** | 0.895 | 88.14 | 43.53 | 33.59 | 64.67 | **2.57** | 57.4 |
| `E3`: Grounded 2B (Bản) | 23.23 | 9.36 | 27.74 | 0.384 | 87.50 | 47.63 | 27.71 | 53.36 | 2.48 | 28.0 |
| **`E4-Selective`: OCR-Gated (E1+E2)** | 27.55 | 16.12 | 36.65 | 0.861 | — | 45.57 | 33.70 | 64.67 | **2.60** | 51.2 |

> **Cải tiến thuật toán & Kiểm định thống kê ([reports/ablation_significance_and_selective.md](reports/ablation_significance_and_selective.md)):**
> - **Prompt-Exempt Decoding Guardrails (`modules/ban/caption_plugin.py`):** Custom `GeneratedOnly` `LogitsProcessor` (`--decoding-preset prompt_exempt`) miễn trừ hoàn toàn token `ocr_text` trong prompt khỏi `no_repeat_ngram_size=4` và `repetition_penalty=1.15` (chỉ chặn lặp trong phần sinh ra; verified 16/16 unit test).
> - **Paired Bootstrap (`B=1.000`):** Xác nhận các bước nhảy `B0→B1/E2/E4` (`p<0.001`), `B1→E1` (`ROUGE-L p=0.004`, `METEOR p<0.001`), và `E2→E4-Selective` (`ROUGE-L +0.54`, `p=0.038`) đều có ý nghĩa thống kê.

### 5.2. Các Thành Phần Bổ Trợ (`QualityGate`, `OCR`, `TTS`, `Web Demo`)
- **QualityGatePlugin (Đạt, CPU):** Clean False Reject (`N=1.629`): **`0.0%`** · Hard-Defect F1 (`N=600`): **`100.0%`** · Latency p50: **`28.24 ms`**.
- **Hybrid OCR (Sang, Tesla T4, `N=55` ảnh lịch sử thật):** EasyOCR Baseline (`67.08%` Token F1, `CER 0.3412`, `WAcc 53.81%`) → **RapidOCR + VietOCR + XY-Cut + Adaptive** (**`92.12%` Token F1**, **`CER 0.1493`**, **`WAcc 78.96%`**); Adaptive thắng Fixed `5/5` điều kiện (**`+15.91%`** trên ảnh tối + mờ + nghiêng).
- **TTSPlugin trên đầu ra `E2` (Sang, `N=236`):** Clean Markdown/preamble **`100.0%`**, đạt ngân sách từ 3 mức **`100.0%`**, gắn cảnh báo `is_uncertain` **`30/30`**, in-memory LRU cache hit **`p50 = 1.385 ms`**.
- **Web Demo E2E Latency (Tài, cloud Gemini demo):** **`1.88 – 3.73 s`** p50 (QualityGate `~5.8 ms` + TTS `~4.5 ms` chiếm `< 0.5%`).

---

## 6. Sản Phẩm Báo Cáo, Slide & Tài Nguyên Google Drive
- **Báo cáo ACL Short Paper (tiếng Anh, ≤ 4 trang chính):** [reports/acl_short_paper/main.tex](reports/acl_short_paper/main.tex) *(xem hướng dẫn biên dịch Overleaf tại [reports/acl_short_paper/README.md](reports/acl_short_paper/README.md))*.
- **Bộ Slide Seminar (đúng 20 slide):** [reports/final_seminar_20_slides.md](reports/final_seminar_20_slides.md).
- **Google Drive (Dataset, Checkpoints `E2`/`E3`, Video & Tài nguyên nộp bài):** https://drive.google.com/drive/folders/1PKl2cRFnwlfmYP2Fj7on5IHkiPWOz4Aa?usp=sharing
