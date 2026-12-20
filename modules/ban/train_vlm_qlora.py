"""Unified QLoRA 4-bit Fine-Tuning Script for Track B (Bản — Exp E2 & E3).

Supports training Vietnamese Historical Dense Captioning VLMs on Google Colab T4 (16GB)
or L4/A100 GPUs with:
- Backbone selection (`--backbone qwen25vl | qwen2vl | vintern`) for E3 backbone comparison.
- Grounding ablation (`--grounding-mode image_only | ocr_grounded | full_grounded`).
- Data quality ablation (`--use-clean-captions` vs raw targets).
- Assistant-only label masking (loss computed ONLY on generated Vietnamese caption tokens).
- 4-bit NF4 QLoRA (`r=16, lora_alpha=32`), Cosine LR warmup, gradient checkpointing,
  gradient accumulation, and JSON loss history export for ACL report curves.

Usage (Google Colab T4 GPU):
    # Exp E2: Qwen2.5-VL-3B + OCR & Page-Context Grounding (Cleaned)
    python modules/ban/train_vlm_qlora.py \
        --backbone qwen25vl \
        --grounding-mode full_grounded \
        --output-dir checkpoints/e2_qwen25vl_grounded \
        --epochs 2 --grad-accum 8 --lr 2e-4

    # Exp E3: Vintern-1B-v3.5 Backbone Comparison + Full Grounding
    python modules/ban/train_vlm_qlora.py \
        --backbone vintern \
        --grounding-mode full_grounded \
        --output-dir checkpoints/e3_vintern1b_grounded \
        --epochs 3 --grad-accum 8 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.ban.caption_plugin import BACKBONE_DEFAULT_IDS, _vintern_build_pixel_values
from modules.ban.data_utils import (
    DEFAULT_OCR_CACHE,
    build_grounded_prompt,
    load_manifest,
    summarize_manifest,
)


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_sft_records(
    records: List[Dict[str, Any]],
    split: str,
    grounding_mode: str,
    detail_mode: str,
    use_clean_captions: bool,
    drop_degenerate: bool,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Filter split records and construct grounded (image_path, prompt, target) pairs."""
    out: List[Dict[str, Any]] = []
    for r in records:
        if r["split"] != split:
            continue
        if drop_degenerate and r.get("is_degenerate"):
            continue
        target = r["caption_clean"] if use_clean_captions else r["caption_raw"]
        if not target or len(target.split()) < 10:
            continue
        img_full = PROJECT_ROOT / r["image_path"]
        if not img_full.exists():
            continue
        prompt = build_grounded_prompt(
            grounding_mode=grounding_mode,
            detail_mode=detail_mode,
            ocr_text=r.get("ocr_text", ""),
            page_context=r.get("page_text_in_image", ""),
            book_title=r.get("title") or r.get("book", ""),
            doc_type=r.get("doc_type", ""),
        )
        out.append(
            {
                "sample_id": r["sample_id"],
                "book": r["book"],
                "doc_type": r["doc_type"],
                "image_path": str(img_full),
                "prompt": prompt,
                "target": target,
            }
        )
        if max_samples and len(out) >= max_samples:
            break
    return out


def _find_subsequence(seq: List[int], subseq: List[int]) -> int:
    """Return end index of the last occurrence of subseq in seq, or -1 if absent."""
    n, m = len(seq), len(subseq)
    if m == 0 or m > n:
        return -1
    for i in range(n - m, -1, -1):
        if seq[i : i + m] == subseq:
            return i + m
    return -1


def train_qwen_qlora(
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    backbone: str,
    model_id: str,
    output_dir: Path,
    epochs: int,
    lr: float,
    grad_accum: int,
    lora_r: int,
    lora_alpha: int,
    max_target_tokens: int,
    max_image_side: int,
    eval_every: int,
    seed: int,
    checkpoint_every: int = 0,
) -> Dict[str, Any]:
    """QLoRA 4-bit training loop for Qwen2.5-VL-3B-Instruct / Qwen2-VL-2B-Instruct."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    if backbone == "qwen25vl":
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    else:
        from transformers import Qwen2VLForConditionalGeneration as ModelCls

    use_bf16 = torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )
    model = ModelCls.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Token sequence marking start of assistant response for assistant-only loss masking
    assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def encode_sample(item: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        img = Image.open(item["image_path"]).convert("RGB")
        if max(img.size) > max_image_side:
            img.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)

        # Truncate target text gently by token count to guarantee T4 VRAM safety
        tgt_ids = processor.tokenizer.encode(item["target"], add_special_tokens=False)[:max_target_tokens]
        tgt_text = processor.tokenizer.decode(tgt_ids, skip_special_tokens=True)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": item["prompt"]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": tgt_text}],
            },
        ]
        full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        batch = processor(text=[full_text], images=[img], padding=True, return_tensors="pt")
        input_ids = batch["input_ids"][0].tolist()
        labels = batch["input_ids"].clone()
        start_idx = _find_subsequence(input_ids, assistant_marker)
        if start_idx > 0:
            labels[:, :start_idx] = -100
        labels[labels == processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(train_items) * epochs / grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.06))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    device = next(model.parameters()).device
    history: Dict[str, Any] = {
        "backbone": backbone,
        "model_id": model_id,
        "epochs": epochs,
        "train_size": len(train_items),
        "val_size": len(val_items),
        "train_steps": [],
        "val_steps": [],
    }

    def evaluate_val(max_val_eval: int = 60) -> float:
        model.eval()
        losses: List[float] = []
        subset = val_items[:max_val_eval]
        with torch.no_grad():
            for it in subset:
                b = {k: v.to(device) for k, v in encode_sample(it).items()}
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    out = model(**b)
                losses.append(float(out.loss.detach().cpu().item()))
        model.train()
        return round(sum(losses) / max(len(losses), 1), 4)

    best_val_loss = float("inf")
    global_step = 0
    t_start = time.perf_counter()

    # Keep the latest optimizer state separate from the best validation adapter.
    checkpoint = output_dir / "resume.pt"
    config = (backbone, model_id, epochs, lr, grad_accum, lora_r, lora_alpha,
              max_target_tokens, max_image_side, eval_every, seed,
              [it["sample_id"] for it in train_items], [it["sample_id"] for it in val_items])
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    start_epoch, offset = 1, 0
    if checkpoint_every and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config or state["weights"].keys() != trainable.keys():
            raise ValueError("Checkpoint does not match this Qwen run")
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_val_loss = state["best"]
        global_step = state["step"]
        start_epoch, offset = state["epoch"], state["offset"]
        t_start -= state["elapsed"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
        print(f"[RESUME] {backbone} step {global_step}, epoch {start_epoch}, offset {offset}")

    def save_progress(epoch: int, consumed: int) -> None:
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({
            "config": config, "weights": trainable, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": history, "best": best_val_loss,
            "epoch": epoch, "offset": consumed, "step": global_step,
            "elapsed": time.perf_counter() - t_start, "python_rng": random.getstate(),
            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        }, tmp)
        tmp.replace(checkpoint)

    model.train()
    optimizer.zero_grad()

    for ep in range(start_epoch, epochs + 1):
        rng = random.Random(seed + ep)
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        running_loss = 0.0
        micro_count = 0

        for idx, item in enumerate(shuffled, start=1):
            if ep == start_epoch and idx <= offset:
                continue
            batch = {k: v.to(device) for k, v in encode_sample(item).items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu().item())
            micro_count += 1

            if (idx % grad_accum == 0) or (idx == len(shuffled)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_step_loss = round(running_loss / max(micro_count, 1), 4)
                cur_lr = float(scheduler.get_last_lr()[0])
                history["train_steps"].append(
                    {"epoch": ep, "step": global_step, "loss": avg_step_loss, "lr": round(cur_lr, 7)}
                )
                print(
                    f"[Epoch {ep}/{epochs} | Step {global_step}/{total_opt_steps}] "
                    f"train_loss={avg_step_loss:.4f} lr={cur_lr:.2e}"
                )
                running_loss = 0.0
                micro_count = 0

                if eval_every > 0 and (global_step % eval_every == 0) and val_items:
                    v_loss = evaluate_val()
                    history["val_steps"].append({"epoch": ep, "step": global_step, "val_loss": v_loss})
                    print(f"  -> Val loss @ step {global_step}: {v_loss:.4f}")
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        model.save_pretrained(output_dir)
                        processor.save_pretrained(output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    history["best_val_loss"] = None if best_val_loss == float("inf") else best_val_loss
                    (output_dir / "loss_history.json").write_text(
                        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
                    )

                if checkpoint_every and global_step % checkpoint_every == 0:
                    save_progress(ep, idx)

        if val_items:
            v_loss = evaluate_val()
            history["val_steps"].append({"epoch": ep, "step": global_step, "val_loss": v_loss})
            print(f"==> End of Epoch {ep} | Val loss: {v_loss:.4f}")
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                model.save_pretrained(output_dir)
                processor.save_pretrained(output_dir)
        else:
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
        if checkpoint_every:
            save_progress(ep + 1, 0)

    history["best_val_loss"] = None if best_val_loss == float("inf") else best_val_loss
    history["elapsed_minutes"] = round((time.perf_counter() - t_start) / 60.0, 2)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loss_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return history


def train_vintern_lora(
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    model_id: str,
    output_dir: Path,
    epochs: int,
    lr: float,
    grad_accum: int,
    lora_r: int,
    lora_alpha: int,
    max_target_tokens: int,
    eval_every: int,
    seed: int,
) -> Dict[str, Any]:
    """LoRA fine-tuning loop for `5CD-AI/Vintern-1B-v3_5` (InternVL2 architecture)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    use_bf16 = torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to("cuda")
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    # Freeze vision encoder, apply LoRA to Qwen2 LLM decoder + unfreeze MLP projector
    for p in model.vision_model.parameters():
        p.requires_grad = False

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model.language_model = get_peft_model(model.language_model, lora_config)
    model.language_model.print_trainable_parameters()

    num_image_token = getattr(model, "num_image_token", 256)

    def encode_vintern(item: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        img = Image.open(item["image_path"]).convert("RGB")
        pixel_values = _vintern_build_pixel_values(img, input_size=448, max_num=6).to(
            device="cuda", dtype=compute_dtype
        )
        n_patches = pixel_values.shape[0]
        img_tokens = "<img>" + ("<IMG_CONTEXT>" * (num_image_token * n_patches)) + "</img>"

        tgt_ids = tokenizer.encode(item["target"], add_special_tokens=False)[:max_target_tokens]
        tgt_text = tokenizer.decode(tgt_ids, skip_special_tokens=True)

        prompt_part = f"<|im_start|>user\n{img_tokens}\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        full_part = prompt_part + tgt_text + "<|im_end|>"

        prompt_ids = tokenizer.encode(prompt_part, add_special_tokens=False)
        full_ids = tokenizer.encode(full_part, add_special_tokens=False)

        input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, : len(prompt_ids)] = -100
        image_flags = torch.ones((n_patches, 1), dtype=torch.long, device="cuda")

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_flags": image_flags,
            "labels": labels,
        }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(train_items) * epochs / grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.06))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    history: Dict[str, Any] = {
        "backbone": "vintern",
        "model_id": model_id,
        "epochs": epochs,
        "train_size": len(train_items),
        "val_size": len(val_items),
        "train_steps": [],
        "val_steps": [],
    }

    def evaluate_val(max_val_eval: int = 60) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for it in val_items[:max_val_eval]:
                b = encode_vintern(it)
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    out = model(**b)
                losses.append(float(out.loss.detach().cpu().item()))
        model.train()
        return round(sum(losses) / max(len(losses), 1), 4)

    best_val_loss = float("inf")
    global_step = 0
    t_start = time.perf_counter()
    model.train()
    optimizer.zero_grad()

    for ep in range(1, epochs + 1):
        rng = random.Random(seed + ep)
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        running_loss = 0.0
        micro_count = 0

        for idx, item in enumerate(shuffled, start=1):
            batch = encode_vintern(item)
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu().item())
            micro_count += 1

            if (idx % grad_accum == 0) or (idx == len(shuffled)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_step_loss = round(running_loss / max(micro_count, 1), 4)
                cur_lr = float(scheduler.get_last_lr()[0])
                history["train_steps"].append(
                    {"epoch": ep, "step": global_step, "loss": avg_step_loss, "lr": round(cur_lr, 7)}
                )
                print(
                    f"[Vintern Epoch {ep}/{epochs} | Step {global_step}/{total_opt_steps}] "
                    f"train_loss={avg_step_loss:.4f} lr={cur_lr:.2e}"
                )
                running_loss = 0.0
                micro_count = 0

                if eval_every > 0 and (global_step % eval_every == 0) and val_items:
                    v_loss = evaluate_val()
                    history["val_steps"].append({"epoch": ep, "step": global_step, "val_loss": v_loss})
                    print(f"  -> Val loss @ step {global_step}: {v_loss:.4f}")
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        output_dir.mkdir(parents=True, exist_ok=True)
                        model.language_model.save_pretrained(output_dir)
                        tokenizer.save_pretrained(output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    history["best_val_loss"] = None if best_val_loss == float("inf") else best_val_loss
                    (output_dir / "loss_history.json").write_text(
                        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
                    )

        if val_items:
            v_loss = evaluate_val()
            history["val_steps"].append({"epoch": ep, "step": global_step, "val_loss": v_loss})
            print(f"==> End of Epoch {ep} | Val loss: {v_loss:.4f}")
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                output_dir.mkdir(parents=True, exist_ok=True)
                model.language_model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)

    history["best_val_loss"] = None if best_val_loss == float("inf") else best_val_loss
    history["elapsed_minutes"] = round((time.perf_counter() - t_start) / 60.0, 2)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loss_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning for Track B Vietnamese History VLM.")
    parser.add_argument("--backbone", choices=["qwen25vl", "qwen2vl", "vintern"], default="qwen25vl")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument(
        "--grounding-mode",
        choices=["image_only", "ocr_grounded", "full_grounded"],
        default="full_grounded",
    )
    parser.add_argument("--detail-mode", choices=["fast", "medium", "detail"], default="detail")
    parser.add_argument("--raw-captions", action="store_true", help="Train on uncleaned raw targets (B1 parity).")
    parser.add_argument("--keep-degenerate", action="store_true", help="Do not drop >850w degenerate loops.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/e2_qwen25vl_grounded"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-target-tokens", type=int, default=420)
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Verify dataset & prompts without loading GPU weights.")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save and resume Qwen training every N optimizer steps (0 disables).")
    args = parser.parse_args()

    set_seed(args.seed)
    records = load_manifest(manifest_path=args.manifest, ocr_cache_path=args.ocr_cache)
    print("Manifest summary:", json.dumps(summarize_manifest(records), ensure_ascii=False, indent=2))

    train_items = prepare_sft_records(
        records,
        split="train",
        grounding_mode=args.grounding_mode,
        detail_mode=args.detail_mode,
        use_clean_captions=not args.raw_captions,
        drop_degenerate=not args.keep_degenerate,
        max_samples=args.max_train_samples,
    )
    val_items = prepare_sft_records(
        records,
        split="val",
        grounding_mode=args.grounding_mode,
        detail_mode=args.detail_mode,
        use_clean_captions=not args.raw_captions,
        drop_degenerate=not args.keep_degenerate,
        max_samples=args.max_val_samples,
    )
    print(f"Prepared SFT samples -> train={len(train_items)}, val={len(val_items)}")
    if train_items:
        print("Sample prompt preview:\n" + train_items[0]["prompt"][:500])

    if args.dry_run:
        print("[DRY RUN] SFT preparation verified successfully. Exiting before model load.")
        return

    model_id = args.model_id or BACKBONE_DEFAULT_IDS[args.backbone]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = vars(args).copy()
    run_cfg.pop("checkpoint_every")
    run_cfg["manifest"] = str(args.manifest) if args.manifest else "auto"
    run_cfg["ocr_cache"] = str(args.ocr_cache)
    run_cfg["output_dir"] = str(args.output_dir)
    run_cfg["resolved_model_id"] = model_id
    (args.output_dir / "train_config.json").write_text(
        json.dumps(run_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.backbone in ("qwen25vl", "qwen2vl"):
        history = train_qwen_qlora(
            train_items=train_items,
            val_items=val_items,
            backbone=args.backbone,
            model_id=model_id,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_target_tokens=args.max_target_tokens,
            max_image_side=args.max_image_side,
            eval_every=args.eval_every,
            seed=args.seed,
            checkpoint_every=args.checkpoint_every,
        )
    else:
        history = train_vintern_lora(
            train_items=train_items,
            val_items=val_items,
            model_id=model_id,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_target_tokens=args.max_target_tokens,
            eval_every=args.eval_every,
            seed=args.seed,
        )

    print(f"Training completed in {history['elapsed_minutes']} min. Best val loss: {history['best_val_loss']}")


if __name__ == "__main__":
    main()
