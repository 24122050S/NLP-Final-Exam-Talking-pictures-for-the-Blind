"""Track A (Đạt — modules/dat/run_b1_e1.py): Controlled-Ablation Runner for B1 & E1.

Wraps Track B's `modules/ban/train_vlm_qlora.py` and `modules/ban/infer_vlm.py` with
100% locked hyperparameters matching `E2` (`modules/ban/kaggle_runner.ipynb`) so that
`B0 -> B1 -> E1 -> E2` is a strictly controlled, apples-to-apples ablation:

  - Backbone        : Qwen/Qwen2.5-VL-3B-Instruct (`qwen25vl`), 4-bit NF4 QLoRA
  - Grounding mode  : `image_only` (isolates data cleaning vs. OCR+context grounding in E2)
  - Detail mode     : `detail`
  - Training        : epochs=2, lr=2e-4, grad_accum=8, lora_r=16, lora_alpha=32,
                      max_target_tokens=420, max_image_side=768, eval_every=40, seed=42
  - Inference       : decoding_preset=`balanced`, split=`test`, N=236

Controlled variable ONLY:
  - B1 (raw)   : `--raw-captions --keep-degenerate` -> `outputs/preds_b1_dat.json`
  - E1 (clean) : cleaned captions + drop degenerate -> `outputs/preds_e1_dat.json`

Usage:
    # Verify SFT counts & prompts locally (CPU only, no GPU weights loaded)
    python modules/dat/run_b1_e1.py --exp all --stage dry_run

    # Train & infer on Kaggle / Colab T4 GPU
    python modules/dat/run_b1_e1.py --exp all --stage all --out-dir /kaggle/working/dat_outputs

    # Plot Train/Val loss comparison after training
    python modules/dat/run_b1_e1.py --plot-loss \
        --loss-logs checkpoints/b1_qwen25vl_raw/loss_history.json \
                    checkpoints/e1_qwen25vl_clean/loss_history.json \
        --chart-out reports/charts/dat_b1_e1_loss.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_OCR_CACHE = PROJECT_ROOT / "outputs" / "ocr_cache_all.json"
DEFAULT_WORK_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_PREDS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_LOSS_CHART = PROJECT_ROOT / "reports" / "charts" / "dat_b1_e1_loss.png"

TRAIN_SCRIPT = PROJECT_ROOT / "modules" / "ban" / "train_vlm_qlora.py"
INFER_SCRIPT = PROJECT_ROOT / "modules" / "ban" / "infer_vlm.py"

# Locked hyperparameters matching Track B's E2 run for fair ablation comparison
SHARED_CONFIG: Dict[str, Any] = {
    "backbone": "qwen25vl",
    "grounding_mode": "image_only",
    "detail_mode": "detail",
    "epochs": 2,
    "lr": "2e-4",
    "grad_accum": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "max_target_tokens": 420,
    "max_image_side": 768,
    "eval_every": 40,
    "checkpoint_every": 15,
    "seed": 42,
    "decoding_preset": "balanced",
    "split": "test",
}

EXP_SPECS: Dict[str, Dict[str, Any]] = {
    "b1": {
        "label": "B1: Raw QLoRA (image_only)",
        "adapter_dir_name": "b1_qwen25vl_raw",
        "pred_filename": "preds_b1_dat.json",
        "train_extra_flags": ["--raw-captions", "--keep-degenerate"],
    },
    "e1": {
        "label": "E1: Cleaned QLoRA (image_only)",
        "adapter_dir_name": "e1_qwen25vl_clean",
        "pred_filename": "preds_e1_dat.json",
        "train_extra_flags": [],
    },
}


def load_test_sample_ids(manifest_path: Path) -> List[str]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Frozen manifest not found at {manifest_path}. Run `python modules/dat/build_manifest.py` first."
        )
    test_ids: List[str] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") == "test":
                test_ids.append(str(rec["sample_id"]))
    return test_ids


def build_train_command(
    exp_key: str,
    adapter_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    epochs: int = SHARED_CONFIG["epochs"],
    eval_every: int = SHARED_CONFIG["eval_every"],
    checkpoint_every: int = SHARED_CONFIG["checkpoint_every"],
    dry_run: bool = False,
) -> List[str]:
    spec = EXP_SPECS[exp_key]
    cmd = [
        sys.executable,
        "-u",
        str(TRAIN_SCRIPT),
        "--backbone", str(SHARED_CONFIG["backbone"]),
        "--manifest", str(manifest_path),
        "--ocr-cache", str(ocr_cache_path),
        "--grounding-mode", str(SHARED_CONFIG["grounding_mode"]),
        "--detail-mode", str(SHARED_CONFIG["detail_mode"]),
        "--output-dir", str(adapter_dir),
        "--epochs", str(epochs),
        "--lr", str(SHARED_CONFIG["lr"]),
        "--grad-accum", str(SHARED_CONFIG["grad_accum"]),
        "--lora-r", str(SHARED_CONFIG["lora_r"]),
        "--lora-alpha", str(SHARED_CONFIG["lora_alpha"]),
        "--max-target-tokens", str(SHARED_CONFIG["max_target_tokens"]),
        "--max-image-side", str(SHARED_CONFIG["max_image_side"]),
        "--eval-every", str(eval_every),
        "--checkpoint-every", str(checkpoint_every),
        "--seed", str(SHARED_CONFIG["seed"]),
        *spec["train_extra_flags"],
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def build_infer_command(
    exp_key: str,
    adapter_dir: Path,
    pred_path: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    ocr_cache_path: Path = DEFAULT_OCR_CACHE,
    checkpoint_every: int = SHARED_CONFIG["checkpoint_every"],
    max_samples: Optional[int] = None,
) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        str(INFER_SCRIPT),
        "--backbone", str(SHARED_CONFIG["backbone"]),
        "--adapter-path", str(adapter_dir),
        "--manifest", str(manifest_path),
        "--ocr-cache", str(ocr_cache_path),
        "--grounding-mode", str(SHARED_CONFIG["grounding_mode"]),
        "--detail-mode", str(SHARED_CONFIG["detail_mode"]),
        "--decoding-preset", str(SHARED_CONFIG["decoding_preset"]),
        "--split", str(SHARED_CONFIG["split"]),
        "--checkpoint-every", str(checkpoint_every),
        "--resume",
        "--output", str(pred_path),
    ]
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])
    return cmd


def verify_predictions_parity(pred_path: Path, expected_test_ids: List[str]) -> None:
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file missing: {pred_path}")
    rows = json.loads(pred_path.read_text(encoding="utf-8"))
    actual_ids = [str(r.get("sample_id")) for r in rows]
    if actual_ids != expected_test_ids:
        raise ValueError(
            f"Sample ID mismatch in {pred_path}: expected {len(expected_test_ids)}, "
            f"got {len(actual_ids)}, same_set={set(actual_ids) == set(expected_test_ids)}"
        )
    print(f"[OK] Verified 1-to-1 Test parity: {pred_path.name} ({len(rows)}/{len(expected_test_ids)})")


def plot_b1_e1_loss_curves(loss_logs: List[Path], out_path: Path = DEFAULT_LOSS_CHART) -> Path:
    """Plot publication-grade 300-DPI Train & Val loss comparison for B1 (raw) vs E1 (cleaned)."""
    palette = ["#EF4444", "#2563EB", "#10B981", "#F59E0B"]
    fig, (ax_tr, ax_va) = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=300)

    plotted = 0
    for idx, log_path in enumerate(loss_logs):
        if not log_path.exists():
            continue
        data = json.loads(log_path.read_text(encoding="utf-8"))
        parent_name = log_path.parent.name.lower()
        if "b1" in parent_name:
            label = "B1: Raw QLoRA"
            color = "#EF4444"
        elif "e1" in parent_name:
            label = "E1: Cleaned QLoRA"
            color = "#2563EB"
        else:
            label = log_path.parent.name
            color = palette[idx % len(palette)]

        tr_pts = data.get("train_steps") or []
        if tr_pts:
            xs = [p.get("step", i + 1) for i, p in enumerate(tr_pts)]
            ys = [p.get("loss", p.get("train_loss", 0.0)) for p in tr_pts]
            ax_tr.plot(xs, ys, label=label, color=color, linewidth=1.6, alpha=0.9)
            plotted += 1

        va_pts = data.get("val_steps") or []
        if va_pts:
            vx = [p.get("step", i + 1) for i, p in enumerate(va_pts)]
            vy = [p.get("val_loss", p.get("loss", 0.0)) for p in va_pts]
            ax_va.plot(vx, vy, label=label, color=color, marker="o", markersize=4.5, linewidth=1.8)
            plotted += 1

    if plotted == 0:
        plt.close(fig)
        raise ValueError(f"No valid train/val points found in loss logs: {loss_logs}")

    ax_tr.set_title("Training Loss (B1 Raw vs. E1 Cleaned)", fontsize=10.5, fontweight="bold")
    ax_tr.set_xlabel("Optimizer Step", fontsize=9.2)
    ax_tr.set_ylabel("Cross-Entropy Loss (Assistant Tokens)", fontsize=9.0)
    ax_tr.grid(linestyle="--", alpha=0.3)
    ax_tr.legend(fontsize=8.2, frameon=True)
    ax_tr.spines["top"].set_visible(False)
    ax_tr.spines["right"].set_visible(False)

    ax_va.set_title("Validation Loss (Book-Level Val Split)", fontsize=10.5, fontweight="bold")
    ax_va.set_xlabel("Optimizer Step", fontsize=9.2)
    ax_va.set_ylabel("Val Loss", fontsize=9.0)
    ax_va.grid(linestyle="--", alpha=0.3)
    ax_va.legend(fontsize=8.2, frameon=True)
    ax_va.spines["top"].set_visible(False)
    ax_va.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Loss comparison chart saved: {out_path}")
    return out_path


def run_experiment(
    exp_key: str,
    stage: str,
    manifest_path: Path,
    ocr_cache_path: Path,
    work_dir: Path,
    preds_dir: Path,
    epochs: int,
    eval_every: int,
    checkpoint_every: int,
    max_samples: Optional[int] = None,
) -> None:
    spec = EXP_SPECS[exp_key]
    adapter_dir = work_dir / spec["adapter_dir_name"]
    pred_path = preds_dir / spec["pred_filename"]
    expected_test_ids = load_test_sample_ids(manifest_path)

    print(f"\n=== {spec['label']} (stage={stage}) ===")
    if stage == "dry_run":
        cmd = build_train_command(
            exp_key,
            adapter_dir=adapter_dir,
            manifest_path=manifest_path,
            ocr_cache_path=ocr_cache_path,
            epochs=epochs,
            eval_every=eval_every,
            checkpoint_every=checkpoint_every,
            dry_run=True,
        )
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        return

    if stage in ("train", "all"):
        cmd = build_train_command(
            exp_key,
            adapter_dir=adapter_dir,
            manifest_path=manifest_path,
            ocr_cache_path=ocr_cache_path,
            epochs=epochs,
            eval_every=eval_every,
            checkpoint_every=checkpoint_every,
            dry_run=False,
        )
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    if stage in ("infer", "all"):
        cmd = build_infer_command(
            exp_key,
            adapter_dir=adapter_dir,
            pred_path=pred_path,
            manifest_path=manifest_path,
            ocr_cache_path=ocr_cache_path,
            checkpoint_every=checkpoint_every,
            max_samples=max_samples,
        )
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        if max_samples is None:
            verify_predictions_parity(pred_path, expected_test_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A (Đạt) controlled-ablation runner for B1 & E1.")
    parser.add_argument("--exp", choices=["b1", "e1", "all"], default="all")
    parser.add_argument("--stage", choices=["dry_run", "train", "infer", "all"], default="dry_run")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--preds-dir", type=Path, default=DEFAULT_PREDS_DIR)
    parser.add_argument("--epochs", type=int, default=SHARED_CONFIG["epochs"])
    parser.add_argument("--eval-every", type=int, default=SHARED_CONFIG["eval_every"])
    parser.add_argument("--checkpoint-every", type=int, default=SHARED_CONFIG["checkpoint_every"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--plot-loss", action="store_true")
    parser.add_argument("--loss-logs", nargs="*", type=Path, default=[])
    parser.add_argument("--chart-out", type=Path, default=DEFAULT_LOSS_CHART)
    args = parser.parse_args()

    if args.plot_loss:
        logs = args.loss_logs or [
            args.work_dir / EXP_SPECS["b1"]["adapter_dir_name"] / "loss_history.json",
            args.work_dir / EXP_SPECS["e1"]["adapter_dir_name"] / "loss_history.json",
        ]
        plot_b1_e1_loss_curves(logs, args.chart_out)
        return

    exps = ["b1", "e1"] if args.exp == "all" else [args.exp]
    for exp_key in exps:
        run_experiment(
            exp_key=exp_key,
            stage=args.stage,
            manifest_path=args.manifest,
            ocr_cache_path=args.ocr_cache,
            work_dir=args.work_dir,
            preds_dir=args.preds_dir,
            epochs=args.epochs,
            eval_every=args.eval_every,
            checkpoint_every=args.checkpoint_every,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
