"""Baseline 0 (B0) — Zero-Shot Pretrained VLM Runner for Track D (Tài).

Runs a zero-shot pretrained Vision-Language Model (figure image ONLY, no fine-tuning,
no OCR/page-context grounding) on the fixed `test` split of `data/manifest.jsonl`,
and exports `outputs/preds_b0_tai.json` in the unified Ablation format from TEAM_ROLES.md.

Supported backbones:
- `vintern`  : `5CD-AI/Vintern-1B-v3_5` (fast Vietnamese VLM, runs on Colab T4 16GB)
- `qwen25vl` : `Qwen/Qwen2.5-VL-3B-Instruct` (dynamic-resolution multilingual VLM)
- `qwen2vl`  : `Qwen/Qwen2-VL-2B-Instruct`
- `mock`     : Deterministic offline backend for CI / local `self_test.py` without GPU

Usage:
    # Real GPU inference (Colab / Kaggle T4 16GB):
    python -m modules.tai.run_b0_zeroshot --backbone vintern --output outputs/preds_b0_tai.json

    # Offline mock verification:
    python -m modules.tai.run_b0_zeroshot --backbone mock --max-samples 10 --output outputs/preds_b0_tai.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "preds_b0_tai.json"

# Deterministic Book-Level Split (0 book leakage, aligned with Track B & Track C):
# Test = 236 figs (Hai Ba Trung: 96 + Lich Su va Dia Li 9: 140)
DEFAULT_BOOK_SPLIT: Dict[str, str] = {
    "Hai Ba Trung": "test",
    "Lich Su va Dia Li 9": "test",
    "Ly Thuong Kiet": "val",
    "Lich Su va Dia Li 7": "val",
    "Co Lau Van Thang Vuong": "train",
    "Nhuy Kieu Tuong Quan Ba Trieu": "train",
    "Nuoc Dai Viet": "train",
    "Nuoc Van Xuan": "train",
    "Thang Long Buoi Dau": "train",
    "Vua Le Dai Hanh": "train",
    "Xay Dang Nha Ly": "train",
    "Y Lan Nguyen Phi": "train",
    "Lich Su va Dia Li 6": "train",
    "Lich Su va Dia Li 8": "train",
}

BACKBONE_IDS: Dict[str, str] = {
    "vintern": "5CD-AI/Vintern-1B-v3_5",
    "qwen25vl": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2vl": "Qwen/Qwen2-VL-2B-Instruct",
    "mock": "mock-zero-shot-vlm",
}

# Standard Zero-Shot Image-Only Prompt (no OCR, no page context — B0 Baseline)
B0_SYSTEM_PROMPT = (
    "Bạn là trợ lý mô tả hình ảnh cho người khiếm thị Việt Nam. "
    "Hãy mô tả chi tiết, rõ ràng, mạch lạc bằng tiếng Việt nội dung của hình minh họa "
    "lịch sử sau đây (bố cục, nhân vật, bối cảnh, chữ viết/số liệu nếu nhìn thấy trong hình). "
    "Không sử dụng ký hiệu Markdown hay lời mở đầu thừa."
)

B0_USER_PROMPT = (
    "Hãy mô tả chi tiết hình minh họa lịch sử này bằng tiếng Việt tự nhiên "
    "để người khiếm thị có thể hiểu rõ nội dung chính của bức hình."
)

# Fallback synthetic test records used ONLY when `--backbone mock` is run without manifest/Dataset
_MOCK_FALLBACK_RECORDS: List[Dict[str, Any]] = [
    {
        "sample_id": "Hai_Ba_Trung__figure_page2_0",
        "book": "Hai Ba Trung",
        "doc_type": "Picture Book",
        "split": "test",
        "has_text": True,
        "image_path": "",
        "caption": (
            "Hình ảnh là biểu tượng tròn trên bìa cuốn Lịch sử Việt Nam bằng tranh Tập 6: "
            "Hai Bà Trưng, nổi bật với dòng chữ tiêu đề và hình minh họa hai nữ anh hùng "
            "Trưng Trắc và Trưng Nhị cưỡi voi ra trận năm 40 sau Công nguyên."
        ),
    },
    {
        "sample_id": "Hai_Ba_Trung__figure_page7_0",
        "book": "Hai Ba Trung",
        "doc_type": "Picture Book",
        "split": "test",
        "has_text": True,
        "image_path": "",
        "caption": (
            "Bản đồ hành chính vùng Giao Chỉ và Cửu Chân thời Bắc thuộc thế kỉ I, "
            "thể hiện các địa danh lịch sử như Mê Linh, Long Biên, sông Hồng và Biển Đông."
        ),
    },
    {
        "sample_id": "Lich_Su_va_Dia_Li_9__figure_page45_0",
        "book": "Lich Su va Dia Li 9",
        "doc_type": "SGK",
        "split": "test",
        "has_text": True,
        "image_path": "",
        "caption": (
            "Sơ đồ dòng thời gian các mốc sự kiện chính của cuộc kháng chiến chống Pháp "
            "từ năm 1945 đến chiến thắng Điện Biên Phủ năm 1954."
        ),
    },
    {
        "sample_id": "Lich_Su_va_Dia_Li_9__figure_page78_1",
        "book": "Lich Su va Dia Li 9",
        "doc_type": "SGK",
        "split": "test",
        "has_text": True,
        "image_path": "",
        "caption": (
            "Biểu đồ cột so sánh tốc độ tăng trưởng kinh tế Việt Nam giai đoạn 1986–2000 "
            "sau công cuộc Đổi mới, trục hoành ghi các mốc năm và trục tung ghi tỷ lệ phần trăm."
        ),
    },
]


def _make_sample_id(book: str, image_path: str) -> str:
    book_slug = "_".join(book.strip().split())
    stem = Path(image_path.replace("\\", "/")).stem
    return f"{book_slug}__{stem}"


def _infer_doc_type(book: str) -> str:
    return "SGK" if "lich su va dia li" in book.lower() else "Picture Book"


def build_manifest_from_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    manifest_out: Path = DEFAULT_MANIFEST,
) -> List[Dict[str, Any]]:
    """Build deterministic Book-Level Split manifest directly from `Dataset/` if missing."""
    if not dataset_dir.exists():
        return []

    records: List[Dict[str, Any]] = []
    for jsonl_path in sorted(dataset_dir.rglob("*.jsonl")):
        book = jsonl_path.parent.name
        split = DEFAULT_BOOK_SPLIT.get(book, "train")
        doc_type = _infer_doc_type(book)
        crop_dirs = [p for p in jsonl_path.parent.iterdir() if p.is_dir() and p.name.endswith("_Crop")]

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                page_obj = json.loads(line)
                page_text = str(page_obj.get("text_in_image", "") or "").strip()
                figs = page_obj.get("figure_detail") or []
                for fig in figs:
                    raw_img = str(fig.get("image_path") or fig.get("path") or fig.get("file_name") or "").strip()
                    if not raw_img:
                        continue
                    fname = Path(raw_img.replace("\\", "/")).name
                    resolved: Optional[Path] = None
                    for cdir in crop_dirs:
                        cand = cdir / fname
                        if cand.exists():
                            resolved = cand
                            break
                    if resolved is None:
                        cand2 = jsonl_path.parent / raw_img.replace("\\", "/")
                        if cand2.exists():
                            resolved = cand2
                    if resolved is None:
                        continue

                    try:
                        rel_path = resolved.relative_to(PROJECT_ROOT).as_posix()
                    except ValueError:
                        rel_path = resolved.as_posix()

                    caption = str(fig.get("caption") or "").strip()
                    records.append(
                        {
                            "sample_id": _make_sample_id(book, rel_path),
                            "book": book,
                            "doc_type": doc_type,
                            "split": split,
                            "image_path": rel_path,
                            "caption": caption,
                            "text_in_image": page_text,
                            "has_text": bool(page_text),
                        }
                    )

    if records:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        with manifest_out.open("w", encoding="utf-8") as out:
            for rec in records:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def load_manifest_records(
    manifest_path: Path,
    split: str = "test",
    allow_mock_fallback: bool = False,
) -> List[Dict[str, Any]]:
    """Load records for `split` from `data/manifest.jsonl` (auto-builds from `Dataset/` if present)."""
    if not manifest_path.exists() and DEFAULT_DATASET_DIR.exists():
        build_manifest_from_dataset(DEFAULT_DATASET_DIR, manifest_path)

    if manifest_path.exists():
        records: List[Dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if split == "all" or row.get("split") == split:
                    records.append(row)
        return records

    if allow_mock_fallback:
        return [r for r in _MOCK_FALLBACK_RECORDS if split == "all" or r["split"] == split]

    raise FileNotFoundError(
        f"Manifest not found at {manifest_path} and Dataset/ directory not found. "
        "Please mount Dataset/ or generate `data/manifest.jsonl`, or pass `--backbone mock`."
    )


def resolve_image_path(raw_path: str, project_root: Path = PROJECT_ROOT) -> Optional[Path]:
    """Resolve relative or absolute image path safely."""
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    candidate = project_root / raw_path.replace("\\", "/")
    if candidate.exists():
        return candidate
    return None


def _vintern_dynamic_preprocess(
    image: Image.Image,
    image_size: int = 448,
    max_num: int = 6,
) -> List[Image.Image]:
    """Dynamic tiling for InternVL / Vintern-1B-v3.5."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / max(orig_height, 1)
    target_ratios = sorted(
        {
            (i, j)
            for n in range(1, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if 1 <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    best_ratio = min(
        target_ratios,
        key=lambda r: abs(aspect_ratio - (r[0] / r[1])),
    )
    target_w = image_size * best_ratio[0]
    target_h = image_size * best_ratio[1]
    resized = image.resize((target_w, target_h))
    tiles: List[Image.Image] = []
    for row in range(best_ratio[1]):
        for col in range(best_ratio[0]):
            box = (
                col * image_size,
                row * image_size,
                (col + 1) * image_size,
                (row + 1) * image_size,
            )
            tiles.append(resized.crop(box))
    if len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


class ZeroShotVLMRunner:
    """Zero-Shot VLM wrapper for B0 evaluation."""

    def __init__(
        self,
        backbone: str = "vintern",
        model_id: Optional[str] = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 384,
        uncertainty_threshold: float = 0.60,
    ) -> None:
        if backbone not in BACKBONE_IDS:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from: {list(BACKBONE_IDS)}")
        self.backbone = backbone
        self.model_id = model_id or BACKBONE_IDS[backbone]
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.uncertainty_threshold = uncertainty_threshold
        self.model = None
        self.processor = None
        self.tokenizer = None

        if self.backbone != "mock":
            self._load_model()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

        quant_config = None
        if self.load_in_4bit and torch.cuda.is_available():
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        if self.backbone == "vintern":
            # Vintern-1B is only ~2GB in FP16/BF16; skip 4-bit bnb to avoid
            # `InternVLChatModel` missing `all_tied_weights_keys` on transformers>=5.x.
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True, use_fast=False
            )
            self.model = AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map="auto",
            ).eval()
        else:
            from transformers import Qwen2VLForConditionalGeneration

            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25Class
            except ImportError:
                Qwen25Class = Qwen2VLForConditionalGeneration

            model_cls = Qwen25Class if self.backbone == "qwen25vl" else Qwen2VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self.model = model_cls.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                quantization_config=quant_config,
                device_map="auto",
                trust_remote_code=True,
            ).eval()

    def predict(
        self,
        image: Optional[Image.Image],
        sample_id: str = "",
        doc_type: str = "Picture Book",
    ) -> Tuple[str, float, bool, float]:
        """Return `(prediction, confidence, is_uncertain, latency_ms)`."""
        t0 = time.perf_counter()

        if self.backbone == "mock":
            # Realistic zero-shot baseline output (intentionally more generic than grounded E2)
            if doc_type == "SGK":
                pred = (
                    "Đây là một hình minh họa trong sách giáo khoa lịch sử Việt Nam. "
                    "Hình ảnh trình bày sơ đồ hoặc biểu đồ với các mốc thời gian và số liệu cơ bản, "
                    "bố cục rõ ràng nhưng chưa có thông tin ngữ cảnh trang để xác nhận chi tiết."
                )
                conf = 0.62
            else:
                pred = (
                    "Đây là một bức tranh minh họa lịch sử Việt Nam vẽ theo phong cách truyền thống. "
                    "Bức tranh khắc họa các nhân vật lịch sử trong bối cảnh cổ xưa với đường nét rõ ràng."
                )
                conf = 0.58
            latency_ms = round((time.perf_counter() - t0) * 1000.0 + 12.5, 2)
            return pred, conf, conf < self.uncertainty_threshold, latency_ms

        if image is None:
            raise ValueError(f"Image is required for non-mock backbone '{self.backbone}' ({sample_id})")

        image = ImageOps.exif_transpose(image).convert("RGB")
        if self.backbone == "vintern":
            pred, conf = self._predict_vintern(image)
        else:
            pred, conf = self._predict_qwen(image)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_uncertain = conf < self.uncertainty_threshold
        return pred.strip(), round(conf, 4), is_uncertain, latency_ms

    def _predict_vintern(self, image: Image.Image) -> Tuple[str, float]:
        import torch
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        transform = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB")),
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        tiles = _vintern_dynamic_preprocess(image, image_size=448, max_num=6)
        pixel_values = torch.stack([transform(t) for t in tiles])
        dtype = next(self.model.parameters()).dtype
        pixel_values = pixel_values.to(device=self.model.device, dtype=dtype)

        question = f"<image>\n{B0_SYSTEM_PROMPT}\n{B0_USER_PROMPT}"
        generation_config = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.15,
            num_beams=1,
        )
        with torch.inference_mode():
            response = self.model.chat(self.tokenizer, pixel_values, question, generation_config)
        # Vintern .chat() does not return token scores directly; use conservative default confidence
        confidence = 0.68 if len(response.split()) >= 20 else 0.52
        return str(response), confidence

    def _predict_qwen(self, image: Image.Image) -> Tuple[str, float]:
        import torch

        messages = [
            {"role": "system", "content": B0_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": B0_USER_PROMPT},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=4,
                return_dict_in_generate=True,
                output_scores=True,
            )

        input_len = inputs["input_ids"].shape[1]
        gen_ids = outputs.sequences[0][input_len:]
        response = self.processor.decode(gen_ids, skip_special_tokens=True)

        # Compute mean token probability from generation scores
        if outputs.scores:
            logprobs: List[float] = []
            for step_idx, logits in enumerate(outputs.scores):
                if step_idx >= len(gen_ids):
                    break
                token_id = int(gen_ids[step_idx].item())
                probs = torch.log_softmax(logits[0].float(), dim=-1)
                logprobs.append(float(probs[token_id].item()))
            avg_logprob = sum(logprobs) / max(len(logprobs), 1)
            confidence = max(0.0, min(1.0, math.exp(avg_logprob)))
        else:
            confidence = 0.65

        return response, confidence


def run_b0_experiment(
    manifest_path: Path = DEFAULT_MANIFEST,
    output_path: Path = DEFAULT_OUTPUT,
    backbone: str = "vintern",
    model_id: Optional[str] = None,
    split: str = "test",
    max_samples: Optional[int] = None,
    max_new_tokens: int = 384,
    load_in_4bit: bool = True,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Run B0 zero-shot evaluation and persist predictions in TEAM_ROLES.md schema."""
    records = load_manifest_records(
        manifest_path, split=split, allow_mock_fallback=(backbone == "mock")
    )
    if max_samples is not None:
        records = records[:max_samples]

    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and output_path.exists():
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing_by_id = {item["sample_id"]: item for item in loaded if "sample_id" in item}
        except Exception:
            existing_by_id = {}

    runner = ZeroShotVLMRunner(
        backbone=backbone,
        model_id=model_id,
        load_in_4bit=load_in_4bit,
        max_new_tokens=max_new_tokens,
    )

    results: List[Dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records, start=1):
        sample_id = rec["sample_id"]
        if sample_id in existing_by_id:
            results.append(existing_by_id[sample_id])
            continue

        img: Optional[Image.Image] = None
        if backbone != "mock":
            img_path = resolve_image_path(rec.get("image_path", ""))
            if img_path is None:
                raise FileNotFoundError(f"Missing image for {sample_id}: {rec.get('image_path')}")
            img = Image.open(img_path)

        pred, conf, is_uncertain, latency_ms = runner.predict(
            image=img,
            sample_id=sample_id,
            doc_type=rec.get("doc_type", "Picture Book"),
        )

        results.append(
            {
                "sample_id": sample_id,
                "book": rec.get("book", "Unknown"),
                "doc_type": rec.get("doc_type", "Picture Book"),
                "prediction": pred,
                "confidence": conf,
                "is_uncertain": is_uncertain,
                "latency_ms": latency_ms,
            }
        )

        # Periodic checkpoint every 10 samples
        if idx % 10 == 0 or idx == len(records):
            output_path.write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[B0:{backbone}] Progress {idx}/{len(records)} (last={latency_ms:.0f} ms)", flush=True)

    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run B0 Zero-Shot Pretrained VLM Baseline (Tài)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--backbone",
        type=str,
        default="vintern",
        choices=list(BACKBONE_IDS.keys()),
    )
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_b0_experiment(
        manifest_path=args.manifest,
        output_path=args.output,
        backbone=args.backbone,
        model_id=args.model_id,
        split=args.split,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=not args.no_4bit,
        resume=not args.no_resume,
    )
    print(f"[B0] Completed {len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
