"""Generate publication-quality 300-DPI ACL charts for Track B (Bản — modules/ban/).

Reads `reports/ban_ablation_results.json` and optional `loss_history.json` files to produce:
1. `reports/charts/ban_ablation_metrics.png`       — Ablation progression across ROUGE-L, BLEU-4, METEOR, Entity F1
2. `reports/charts/ban_book_vs_sgk_breakdown.png`  — Picture Book vs SGK vs Has-OCR-Text breakdown
3. `reports/charts/ban_training_loss.png`          — QLoRA Train & Val loss curves (if loss_history.json provided)

Usage:
    python modules/ban/generate_report_charts.py
    python modules/ban/generate_report_charts.py --loss-logs checkpoints/e2_qwen25vl_grounded/loss_history.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "ban_ablation_results.json"
DEFAULT_CHART_DIR = PROJECT_ROOT / "reports" / "charts"


def _shorten_label(label: str) -> str:
    return label.split(":")[0].strip() if ":" in label else label[:18]


def plot_ablation_metrics(results: Dict[str, Any], out_path: Path) -> None:
    exps = results.get("experiments", {})
    if not exps:
        return

    names = [_shorten_label(k) for k in exps.keys()]
    rouge_l = [v["overall"]["rouge_l"] for v in exps.values()]
    bleu_4 = [v["overall"]["bleu_4"] for v in exps.values()]
    meteor = [v["overall"]["meteor"] for v in exps.values()]
    ent_f1 = [v["overall"]["entity_f1"] for v in exps.values()]

    x = np.arange(len(names))
    w = 0.19

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=300)
    b1 = ax.bar(x - 1.5 * w, rouge_l, w, label="ROUGE-L", color="#2563EB")
    b2 = ax.bar(x - 0.5 * w, bleu_4, w, label="BLEU-4", color="#0EA5E9")
    b3 = ax.bar(x + 0.5 * w, meteor, w, label="METEOR", color="#10B981")
    b4 = ax.bar(x + 1.5 * w, ent_f1, w, label="Entity F1", color="#F59E0B")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_ylim(0, min(108, max(rouge_l + bleu_4 + meteor + ent_f1 + [20]) * 1.18))
    ax.set_title("Ablation Study on Vietnamese Historical Figure Captioning (Test Split)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, ncol=4, loc="upper left", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_slice_breakdown(results: Dict[str, Any], out_path: Path) -> None:
    exps = results.get("experiments", {})
    if not exps:
        return

    names = [_shorten_label(k) for k in exps.keys()]
    pb_rl = [v.get("slices", {}).get("picture_book", {}).get("rouge_l", 0.0) for v in exps.values()]
    sgk_rl = [v.get("slices", {}).get("sgk", {}).get("rouge_l", 0.0) for v in exps.values()]
    ht_ent = [v.get("slices", {}).get("has_text", {}).get("entity_f1", 0.0) for v in exps.values()]

    x = np.arange(len(names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=300)
    b1 = ax.bar(x - w, pb_rl, w, label="Picture Book (ROUGE-L)", color="#6366F1")
    b2 = ax.bar(x, sgk_rl, w, label="SGK Textbook (ROUGE-L)", color="#14B8A6")
    b3 = ax.bar(x + w, ht_ent, w, label="Has-OCR Figures (Entity F1)", color="#EF4444")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_ylim(0, min(108, max(pb_rl + sgk_rl + ht_ent + [20]) * 1.18))
    ax.set_title("Performance Breakdown: Picture Book vs. SGK vs. Text-Bearing Figures", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_training_losses(loss_logs: List[Path], out_path: Path) -> None:
    valid = [p for p in loss_logs if p.exists()]
    if not valid:
        return

    fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=300)
    palette = ["#2563EB", "#DC2626", "#059669", "#7C3AED"]
    for idx, p in enumerate(valid):
        data = json.loads(p.read_text(encoding="utf-8"))
        color = palette[idx % len(palette)]
        label_base = p.parent.name
        tr = data.get("train_steps", [])
        va = data.get("val_steps", [])
        if tr:
            ax.plot(
                [s["step"] for s in tr],
                [s["loss"] for s in tr],
                label=f"{label_base} (Train)",
                color=color,
                alpha=0.85,
                linewidth=1.7,
            )
        if va:
            ax.plot(
                [s["step"] for s in va],
                [s["val_loss"] for s in va],
                label=f"{label_base} (Val)",
                color=color,
                linestyle="--",
                marker="o",
                markersize=4,
                linewidth=1.8,
            )

    ax.set_xlabel("Optimizer Step", fontsize=10)
    ax.set_ylabel("Cross-Entropy Loss (Assistant Tokens)", fontsize=10)
    ax.set_title("QLoRA Training & Validation Loss Curves", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ACL charts for Track B.")
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--loss-logs", nargs="*", type=Path, default=[])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHART_DIR)
    args = parser.parse_args()

    if args.results_json.exists():
        results = json.loads(args.results_json.read_text(encoding="utf-8"))
        plot_ablation_metrics(results, args.out_dir / "ban_ablation_metrics.png")
        plot_slice_breakdown(results, args.out_dir / "ban_book_vs_sgk_breakdown.png")
        print(f"Saved ablation charts -> {args.out_dir}")
    else:
        print(f"[WARN] {args.results_json} not found; skipping ablation charts.")

    if args.loss_logs:
        plot_training_losses(args.loss_logs, args.out_dir / "ban_training_loss.png")
        print(f"Saved training loss chart -> {args.out_dir / 'ban_training_loss.png'}")


if __name__ == "__main__":
    main()
