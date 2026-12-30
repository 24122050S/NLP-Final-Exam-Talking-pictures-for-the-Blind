"""Production CaptionPlugin for Track B (Bản — modules/ban/caption_plugin.py).

Implements the TEAM_ROLES.md contract:
    predict_caption(
        image_bytes: bytes,
        mode: str = "medium",
        ocr_context: str = "",
        page_context: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CaptionOutput

Supported backends:
- `qwen25vl` : `Qwen/Qwen2.5-VL-3B-Instruct` (+ optional PEFT QLoRA adapter)
- `qwen2vl`  : `Qwen/Qwen2-VL-2B-Instruct` (+ optional PEFT QLoRA adapter)
- `vintern`  : `5CD-AI/Vintern-1B-v3_5` (+ optional PEFT LoRA adapter)
- `mock`     : Fast deterministic CPU backend for offline CI / self-tests / mock integration

Features:
- 4-bit NF4 quantization or FP16/BF16 inference for Google Colab T4 (16GB) compatibility.
- Decoding guardrails (`repetition_penalty`, `no_repeat_ngram_size`, mode-based `max_new_tokens`).
- Extracts sequence mean token log-probability (`avg_logprob`) directly from `generate()`.
- Runs `HistoricalFactualityVerifier` to compute calibrated `confidence` & `is_uncertain`.
"""

from __future__ import annotations

import io
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from modules.ban.data_utils import build_grounded_prompt, clean_caption_text
from modules.ban.factuality_filter import FactualityReport, HistoricalFactualityVerifier
from shared.interfaces import CaptionOutput

BACKBONE_DEFAULT_IDS: Dict[str, str] = {
    "qwen25vl": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2vl": "Qwen/Qwen2-VL-2B-Instruct",
    "vintern": "5CD-AI/Vintern-1B-v3_5",
    "mock": "mock-grounded-vlm",
}


class GenerationCancelledError(RuntimeError):
    """Raised when an active VLM generation job is cancelled by the user."""

MODE_MAX_NEW_TOKENS: Dict[str, int] = {
    "fast": 140,
    "concise": 140,
    "medium": 280,
    "detail": 460,
}

DECODING_PRESETS: Dict[str, Dict[str, Any]] = {
    "greedy": {
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
    },
    "balanced": {
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
    },
    "prompt_exempt": {
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
        "prompt_exempt": True,
    },
    "beam": {
        "do_sample": False,
        "num_beams": 3,
        "length_penalty": 1.05,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
        "early_stopping": True,
    },
}


def build_prompt_exempt_logits_processors(
    prompt_len: int,
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 4,
):
    """Build custom HF LogitsProcessors that apply repetition guardrails ONLY to generated tokens.

    Standard Hugging Face `RepetitionPenaltyLogitsProcessor` and `NoRepeatNGramLogitsProcessor`
    inspect the ENTIRE `input_ids` tensor (prompt + generated). When OCR text is injected into
    the prompt (`E2`/`E3`), standard guardrails inadvertently forbid the model from copying
    4-gram historical titles/slogans verbatim from `ocr_text` and penalize OCR entity tokens.
    These processors slice `input_ids[:, prompt_len:]` so OCR prompt tokens remain 100% exempt
    while repetition loops inside the generated caption are strictly prevented.
    """
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class GeneratedOnlyRepetitionPenaltyLogitsProcessor(LogitsProcessor):
        def __init__(self, penalty: float, p_len: int) -> None:
            if penalty <= 0:
                raise ValueError(f"penalty must be > 0, got {penalty}")
            self.penalty = float(penalty)
            self.prompt_len = int(max(0, p_len))

        def __call__(self, input_ids: "torch.LongTensor", scores: "torch.FloatTensor") -> "torch.FloatTensor":
            if self.penalty == 1.0 or input_ids.shape[1] <= self.prompt_len:
                return scores
            gen_ids = input_ids[:, self.prompt_len :]
            score = torch.gather(scores, 1, gen_ids)
            score = torch.where(score < 0, score * self.penalty, score / self.penalty)
            return scores.scatter(1, gen_ids, score)

    class GeneratedOnlyNoRepeatNGramLogitsProcessor(LogitsProcessor):
        def __init__(self, ngram_size: int, p_len: int) -> None:
            self.ngram_size = int(ngram_size)
            self.prompt_len = int(max(0, p_len))

        def __call__(self, input_ids: "torch.LongTensor", scores: "torch.FloatTensor") -> "torch.FloatTensor":
            if self.ngram_size <= 0:
                return scores
            gen_len = input_ids.shape[1] - self.prompt_len
            if gen_len < self.ngram_size:
                return scores
            n = self.ngram_size
            batch_size = input_ids.shape[0]
            for b in range(batch_size):
                gen_tokens = input_ids[b, self.prompt_len :].tolist()
                prefix = tuple(gen_tokens[-(n - 1) :]) if n > 1 else ()
                banned: List[int] = []
                for idx in range(len(gen_tokens) - n + 1):
                    if tuple(gen_tokens[idx : idx + n - 1]) == prefix:
                        banned.append(gen_tokens[idx + n - 1])
                if banned:
                    scores[b, banned] = -float("inf")
            return scores

    procs = LogitsProcessorList()
    if repetition_penalty and float(repetition_penalty) != 1.0:
        procs.append(GeneratedOnlyRepetitionPenaltyLogitsProcessor(float(repetition_penalty), prompt_len))
    if no_repeat_ngram_size and int(no_repeat_ngram_size) > 0:
        procs.append(GeneratedOnlyNoRepeatNGramLogitsProcessor(int(no_repeat_ngram_size), prompt_len))
    return procs


def decode_image_bytes(image_bytes: bytes) -> Optional[Image.Image]:
    """Decode raw bytes safely into an EXIF-oriented RGB PIL Image."""
    if not image_bytes:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _vintern_build_pixel_values(image: Image.Image, input_size: int = 448, max_num: int = 6):
    """Preprocess PIL image into normalized patches expected by InternVL / Vintern-1B."""
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    transform = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # Dynamic aspect-ratio tiling (compact max_num=6 fits comfortably in T4 16GB)
    orig_w, orig_h = image.size
    aspect_ratio = orig_w / max(orig_h, 1)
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
        key=lambda r: (abs(aspect_ratio - r[0] / r[1]), r[0] * r[1]),
    )
    target_w = input_size * best_ratio[0]
    target_h = input_size * best_ratio[1]
    blocks = best_ratio[0] * best_ratio[1]

    resized = image.resize((target_w, target_h))
    tiles: List[Image.Image] = []
    for i in range(blocks):
        box = (
            (i % (target_w // input_size)) * input_size,
            (i // (target_w // input_size)) * input_size,
            ((i % (target_w // input_size)) + 1) * input_size,
            ((i // (target_w // input_size)) + 1) * input_size,
        )
        tiles.append(resized.crop(box))
    if len(tiles) != 1:
        tiles.append(image.resize((input_size, input_size)))

    pixel_values = torch.stack([transform(tile) for tile in tiles])
    return pixel_values


_JOINED_BO_WORD_RE = re.compile(r"\b(bộ)(vest|com-?lê|đồ|quân|áo)\b", re.IGNORECASE)
_NESTED_SECTION_HEADER_RE = re.compile(
    r"(?:^|(?<=[\.\!\?]\s)|(?<=\n))\s*"
    r"(?:Trang phục và tư thế|Trang phục|Bố cục|Bối cảnh|Chi tiết|Màu sắc và ánh sáng|Ánh sáng và màu sắc|Đặc điểm nổi bật|Nội dung chính)"
    r"\s*:\s*(?=[A-ZÀ-Ỹ][^:\.\n]{1,35}:)",
    re.IGNORECASE,
)
_INLINE_LABEL_PREFIX_RE = re.compile(
    r"(?:^|(?<=[\.\!\?]\s)|(?<=\n))\s*"
    r"(?:Vest đen|Áo sơ mi trắng|Cà vạt|Khuôn mặt|Ánh sáng|Tư thế|Trang phục|Bối cảnh|Nền|Hậu cảnh|Tiền cảnh)"
    r"\s*:\s*",
    re.IGNORECASE,
)


def _is_monochrome_image(image: Image.Image) -> bool:
    """Return True if an RGB image is effectively grayscale / black-and-white."""
    small = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    pixels = list(small.getdata())
    if not pixels:
        return False
    spreads = sorted(max(r, g, b) - min(r, g, b) for r, g, b in pixels)
    p95 = spreads[int(0.95 * (len(spreads) - 1))]
    mean_spread = sum(spreads) / len(spreads)
    return mean_spread < 6.0 and p95 < 14


def _polish_caption_prose(text: str) -> str:
    """Fix minor tokenization joins and awkward nested colon-headings for TTS readability."""
    if not text:
        return ""
    s = _JOINED_BO_WORD_RE.sub(r"\1 \2", text)
    s = _NESTED_SECTION_HEADER_RE.sub("", s)
    s = _INLINE_LABEL_PREFIX_RE.sub("", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


class CaptionPlugin:
    """Grounded Vietnamese Historical Figure Captioning Plugin (Track B — Bản)."""

    def __init__(
        self,
        backend: str = "qwen25vl",
        model_id: Optional[str] = None,
        adapter_path: Optional[str] = None,
        device: str = "auto",
        load_in_4bit: bool = True,
        grounding_mode: str = "full_grounded",
        decoding_preset: str = "balanced",
        uncertainty_threshold: float = 0.62,
        max_image_side: int = 768,
    ) -> None:
        self.backend = backend.lower().strip()
        if self.backend not in BACKBONE_DEFAULT_IDS:
            raise ValueError(
                f"Unsupported backend '{backend}'. Choose from {sorted(BACKBONE_DEFAULT_IDS)}."
            )
        self.model_id = model_id or BACKBONE_DEFAULT_IDS[self.backend]
        self.adapter_path = adapter_path
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.grounding_mode = grounding_mode
        self.decoding_preset = decoding_preset
        self.max_image_side = max_image_side

        self.verifier = HistoricalFactualityVerifier(
            uncertainty_threshold=uncertainty_threshold
        )
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._loaded: bool = False
        self.last_report: Optional[FactualityReport] = None

    def _resolve_device_and_dtype(self):
        import torch

        if self.device == "auto":
            use_cuda = torch.cuda.is_available()
        else:
            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            dtype = torch.bfloat16 if bf16_ok else torch.float16
            return "cuda", dtype
        return "cpu", torch.float32

    def load_model(self) -> None:
        """Lazy-load backbone + optional PEFT LoRA adapter."""
        if self._loaded or self.backend == "mock":
            self._loaded = True
            return

        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        dev, dtype = self._resolve_device_and_dtype()
        bnb_cfg = None
        if self.load_in_4bit and dev == "cuda":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        if self.backend in ("qwen25vl", "qwen2vl"):
            from transformers import AutoProcessor

            if self.backend == "qwen25vl":
                from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
            else:
                from transformers import Qwen2VLForConditionalGeneration as ModelCls

            self._processor = AutoProcessor.from_pretrained(
                self.model_id,
                min_pixels=256 * 28 * 28,
                max_pixels=512 * 28 * 28,
            )
            self._model = ModelCls.from_pretrained(
                self.model_id,
                quantization_config=bnb_cfg,
                torch_dtype=dtype if bnb_cfg is None else None,
                device_map="auto" if dev == "cuda" else None,
                attn_implementation="sdpa",
            )
            if dev == "cpu":
                self._model.to("cpu")

        elif self.backend == "vintern":
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True, use_fast=False
            )
            self._model = AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            ).to(dev)

        if self.adapter_path and Path(self.adapter_path).exists():
            from peft import PeftModel

            if self.backend == "vintern" and hasattr(self._model, "language_model"):
                self._model.language_model = PeftModel.from_pretrained(
                    self._model.language_model, self.adapter_path
                )
            else:
                self._model = PeftModel.from_pretrained(self._model, self.adapter_path)

        self._model.eval()
        self._loaded = True

    def _generate_qwen(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int,
        decoding_cfg: Dict[str, Any],
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, Optional[float]]:
        import torch

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Caption generation cancelled before start.")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[chat_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        model_device = next(self._model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}

        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs = dict(decoding_cfg)
        use_prompt_exempt = bool(gen_kwargs.pop("prompt_exempt", False))
        gen_kwargs.update(
            {
                "max_new_tokens": max_new_tokens,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
        )
        if use_prompt_exempt:
            rep_pen = float(gen_kwargs.pop("repetition_penalty", 1.15))
            ng_size = int(gen_kwargs.pop("no_repeat_ngram_size", 4))
            gen_kwargs["logits_processor"] = build_prompt_exempt_logits_processors(
                prompt_len=prompt_len,
                repetition_penalty=rep_pen,
                no_repeat_ngram_size=ng_size,
            )
        elif gen_kwargs.get("no_repeat_ngram_size", 0) <= 0:
            gen_kwargs.pop("no_repeat_ngram_size", None)

        if cancel_event is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class _CancelCriteria(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs) -> bool:
                    return cancel_event.is_set()

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_CancelCriteria()])

        if on_token is not None:
            from transformers import TextIteratorStreamer

            tokenizer = getattr(self._processor, "tokenizer", self._processor)
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=90.0,
            )
            gen_kwargs["streamer"] = streamer
            holder: Dict[str, Any] = {"outputs": None, "error": None}

            def _run_gen() -> None:
                try:
                    with torch.inference_mode():
                        holder["outputs"] = self._model.generate(**inputs, **gen_kwargs)
                except Exception as exc:
                    holder["error"] = exc

            worker = threading.Thread(target=_run_gen, daemon=True)
            worker.start()

            chunks: List[str] = []
            last_emit = 0.0
            try:
                for piece in streamer:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not piece:
                        continue
                    chunks.append(piece)
                    now = time.perf_counter()
                    if now - last_emit >= 0.08:
                        last_emit = now
                        try:
                            on_token("".join(chunks))
                        except Exception:
                            pass
                if chunks and not (cancel_event is not None and cancel_event.is_set()):
                    try:
                        on_token("".join(chunks))
                    except Exception:
                        pass
            finally:
                worker.join()

            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Caption generation cancelled by user.")
            if holder["error"] is not None:
                raise holder["error"]
            outputs = holder["outputs"]
        else:
            with torch.inference_mode():
                outputs = self._model.generate(**inputs, **gen_kwargs)
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Caption generation cancelled by user.")

        gen_ids = outputs.sequences[0][prompt_len:]
        caption = self._processor.decode(gen_ids, skip_special_tokens=True).strip()

        avg_logprob: Optional[float] = None
        if outputs.scores:
            logprobs: List[float] = []
            for step_idx, step_logits in enumerate(outputs.scores):
                if step_idx >= len(gen_ids):
                    break
                tok_id = int(gen_ids[step_idx].item())
                step_lp = torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()
                if not math.isnan(step_lp) and not math.isinf(step_lp):
                    logprobs.append(step_lp)
            if logprobs:
                avg_logprob = sum(logprobs) / len(logprobs)

        return caption, avg_logprob

    def _generate_vintern(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int,
        decoding_cfg: Dict[str, Any],
    ) -> Tuple[str, Optional[float]]:
        import torch

        dev, dtype = self._resolve_device_and_dtype()
        pixel_values = _vintern_build_pixel_values(image, input_size=448, max_num=6)
        pixel_values = pixel_values.to(device=dev, dtype=dtype)

        gen_cfg = {
            "max_new_tokens": max_new_tokens,
            "do_sample": decoding_cfg.get("do_sample", False),
            "num_beams": decoding_cfg.get("num_beams", 1),
            "repetition_penalty": decoding_cfg.get("repetition_penalty", 1.15),
        }
        if decoding_cfg.get("no_repeat_ngram_size", 0) > 0:
            gen_cfg["no_repeat_ngram_size"] = decoding_cfg["no_repeat_ngram_size"]

        question = f"<image>\n{prompt}"
        with torch.inference_mode():
            response = self._model.chat(self._tokenizer, pixel_values, question, gen_cfg)

        return str(response or "").strip(), None

    def _generate_mock(
        self,
        image: Image.Image,
        mode: str,
        ocr_context: str,
        book_title: str,
        doc_type: str,
    ) -> Tuple[str, float]:
        w, h = image.size
        orient = "ngang" if w >= h else "dọc"
        title_str = f' trong tài liệu "{book_title}"' if book_title else ""
        type_str = "sách giáo khoa lịch sử" if doc_type == "SGK" else "sách tranh lịch sử Việt Nam"
        ocr_clean = " ".join((ocr_context or "").split())

        if ocr_clean:
            cap = (
                f"Đây là hình minh họa khổ {orient} trích từ {type_str}{title_str}. "
                f"Hình ảnh thể hiện nội dung trực quan kèm văn bản chữ Việt rõ ràng: {ocr_clean[:260]}."
            )
            if mode == "detail":
                cap += (
                    " Bố cục được trình bày mạch lạc theo từng khối thông tin, giúp người nghe nắm bắt "
                    "đầy đủ các mốc thời gian, tên riêng và nội dung chính có trong hình."
                )
            return cap, -0.14
        cap = (
            f"Đây là hình minh họa khổ {orient} trích từ {type_str}{title_str}, "
            "miêu tả bối cảnh và nhân vật lịch sử với bố cục rõ ràng, không có khối chữ lớn nổi bật."
        )
        return cap, -0.22

    def predict_caption(
        self,
        image_bytes: bytes,
        mode: str = "medium",
        ocr_context: str = "",
        page_context: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> CaptionOutput:
        """Generate a grounded Vietnamese historical caption with hallucination verification."""
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Caption generation cancelled before start.")
        t0 = time.perf_counter()
        image = decode_image_bytes(image_bytes)
        if image is None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return CaptionOutput(
                caption="Không thể đọc dữ liệu hình ảnh đầu vào.",
                confidence=0.0,
                is_uncertain=True,
                latency_ms=latency_ms,
            )

        # Bound resolution to prevent mobile/scan OOM
        if max(image.size) > self.max_image_side:
            image.thumbnail((self.max_image_side, self.max_image_side), Image.Resampling.LANCZOS)

        meta = metadata or {}
        book_title = str(meta.get("title") or meta.get("book") or "")
        doc_type = str(meta.get("doc_type") or "")
        mode_key = (mode or "medium").lower().strip()
        max_new_tokens = MODE_MAX_NEW_TOKENS.get(mode_key, 280)
        decoding_cfg = DECODING_PRESETS.get(self.decoding_preset, DECODING_PRESETS["balanced"])

        is_mono = _is_monochrome_image(image)
        prompt = build_grounded_prompt(
            grounding_mode=self.grounding_mode,
            detail_mode=mode_key,
            ocr_text=ocr_context,
            page_context=page_context,
            book_title=book_title,
            doc_type=doc_type,
        )
        if is_mono:
            prompt += (
                "\n- Lưu ý ảnh đơn sắc: Đây là ảnh đen trắng (không màu). "
                "TUYỆT ĐỐI không suy đoán hay bịa màu sắc (như màu xanh, đỏ, vàng, nâu, tím) "
                "cho trang phục, cà vạt hay đồ vật; chỉ mô tả sắc độ sáng tối, đen trắng, xám."
            )

        self.load_model()

        if self.backend == "mock":
            raw_caption, avg_logprob = self._generate_mock(
                image=image,
                mode=mode_key,
                ocr_context=ocr_context,
                book_title=book_title,
                doc_type=doc_type,
            )
            if on_token is not None:
                try:
                    on_token(raw_caption)
                except Exception:
                    pass
        elif self.backend in ("qwen25vl", "qwen2vl"):
            raw_caption, avg_logprob = self._generate_qwen(
                image=image,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                decoding_cfg=decoding_cfg,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        else:
            raw_caption, avg_logprob = self._generate_vintern(
                image=image,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                decoding_cfg=decoding_cfg,
            )
            if on_token is not None:
                try:
                    on_token(raw_caption)
                except Exception:
                    pass

        clean_cap = clean_caption_text(
            raw_caption,
            strip_markdown=True,
            strip_preamble=True,
            repair_degenerate=True,
            max_words=450,
        )
        clean_cap = _polish_caption_prose(clean_cap)

        report = self.verifier.verify(
            caption=clean_cap,
            avg_logprob=avg_logprob,
            ocr_text=ocr_context,
            book_title=book_title,
            page_context=page_context,
        )
        self.last_report = report

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CaptionOutput(
            caption=clean_cap,
            confidence=report.confidence,
            is_uncertain=report.is_uncertain,
            latency_ms=latency_ms,
        )
