"""Generate publication-quality (300 DPI) matplotlib charts from Sang's verified reports.

Reads directly from verified GPU benchmark files in `reports/`:
- `reports/sang_ocr_ablation.md`
- `reports/sang_history_eval.json`
- `reports/sang_spatial_ablation.md`
- `reports/sang_ocr_robustness.json`

Outputs PNG charts into `reports/charts/`.

Usage:
    python modules/sang/generate_report_charts.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)


def _clean_num(s: str) -> float:
    cleaned = re.sub(r"[*%`]", "", s).strip()
    return float(cleaned)


def _parse_md_table(md_path: Path, section_marker: str) -> List[List[str]]:
    text = md_path.read_text(encoding="utf-8")
    idx = text.find(section_marker)
    if idx < 0:
        return []
    rows: List[List[str]] = []
    in_table = False
    for line in text[idx:].splitlines():
        s = line.strip()
        if s.startswith("|"):
            in_table = True
            cols = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set(":- ") for c in cols):
                continue
            rows.append(cols)
        elif in_table:
            break
    return rows[1:] if len(rows) > 1 else []


def chart_ocr_ablation_4way(out_dir: Path) -> Path | None:
    md_path = REPORTS_DIR / "sang_ocr_ablation.md"
    hist_json = REPORTS_DIR / "sang_history_eval.json"
    if not md_path.exists() or not hist_json.exists():
        return None

    mixed_rows = _parse_md_table(md_path, "## 1. 4-Way OCR Ablation")
    hist_data = json.loads(hist_json.read_text(encoding="utf-8"))["ocr_ablation"]
    if len(mixed_rows) < 4 or len(hist_data) < 4:
        return None

    labels = ["Exp A\nEasyOCR\nBaseline", "Exp B\nEasyOCR\nImproved", "Exp C\nRapidOCR\nPP-OCRv6", "Exp D\nRapidOCR +\nVietOCR"]
    mixed_wacc = [_clean_num(r[2]) for r in mixed_rows[:4]]
    mixed_vi_wacc = [_clean_num(r[4]) for r in mixed_rows[:4]]
    hist_wacc = [d["mean_word_accuracy"] * 100.0 for d in hist_data[:4]]
    hist_f1 = [d["mean_token_f1"] * 100.0 for d in hist_data[:4]]

    x = np.arange(len(labels))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    b1 = ax1.bar(x - w / 2, mixed_wacc, w, label="All 30 Images (VI+EN)", color="#4C78A8")
    b2 = ax1.bar(x + w / 2, mixed_vi_wacc, w, label="Vietnamese Labels (10)", color="#2CA02C")
    ax1.set_title("30-Image Mixed OCR Ablation (T4 GPU)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Word Accuracy (%) ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 112)
    ax1.legend(frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    n_hist = hist_data[0].get("num_samples", 10)
    b3 = ax2.bar(x - w / 2, hist_wacc, w, label="Word Accuracy (%)", color="#F58518")
    b4 = ax2.bar(x + w / 2, hist_f1, w, label="Token F1 (VI Diacritics)", color="#54A24B")
    ax2.set_title(f"{n_hist} Real History Figures (Adaptive + XY-Cut)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Score (%) ↑")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.legend(frameon=False, fontsize=8.5)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "ocr_ablation_4way.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def chart_xycut_upgrade(out_dir: Path) -> Path | None:
    hist_md = REPORTS_DIR / "sang_history_eval.md"
    if not hist_md.exists():
        return None
    rows = _parse_md_table(hist_md, "## 3. Reading-Order")
    if len(rows) < 4:
        return None

    labels = ["Exp A\nEasyOCR Base", "Exp B\nEasyOCR Imp", "Exp C\nRapidOCR v6", "Exp D\nHybrid VietOCR"]
    cer_before = [_clean_num(r[1]) for r in rows[:4]]
    cer_after = [_clean_num(r[2]) for r in rows[:4]]
    wacc_before = [_clean_num(r[4]) for r in rows[:4]]
    wacc_after = [_clean_num(r[5]) for r in rows[:4]]

    x = np.arange(len(labels))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    b1 = ax1.bar(x - w / 2, cer_before, w, label="Before (Row-Sort)", color="#9CA3AF")
    b2 = ax1.bar(x + w / 2, cer_after, w, label="After (XY-Cut + Watermark)", color="#2563EB")
    ax1.set_title("Character Error Rate (CER ↓) on Real History Diagrams", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("CER (Lower is Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, max(cer_before) * 1.22)
    ax1.legend(frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    b3 = ax2.bar(x - w / 2, wacc_before, w, label="Before (Row-Sort)", color="#9CA3AF")
    b4 = ax2.bar(x + w / 2, wacc_after, w, label="After (XY-Cut + Watermark)", color="#16A34A")
    ax2.set_title("Word Accuracy (↑) on Real History Diagrams", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Word Accuracy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(wacc_after) * 1.25)
    ax2.legend(frameon=False, fontsize=8.5)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "xycut_before_after.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def chart_blind_robustness(out_dir: Path) -> Path | None:
    rob_json = REPORTS_DIR / "sang_ocr_robustness.json"
    if not rob_json.exists():
        return None
    data = json.loads(rob_json.read_text(encoding="utf-8"))
    conds = data.get("conditions", [])
    if not conds:
        return None

    short_labels = {
        "clean": "Clean\nOriginal",
        "low_light": "Low-Light\n(Gamma 2.6)",
        "motion_blur": "Motion Blur\n(7px Shake)",
        "tilted_8deg": "Camera Tilt\n(+8°)",
        "hard_combined": "Hard Combined\n(Dark+Blur+Tilt)",
    }
    has_fixed = all("fixed_word_acc" in c for c in conds)
    labels = [short_labels.get(c["condition"], c["label"]) for c in conds]
    raw_wacc = [c["raw_word_acc"] * 100.0 for c in conds]
    fix_wacc = [c.get("fixed_word_acc", 0.0) * 100.0 for c in conds]
    imp_wacc = [c["improved_word_acc"] * 100.0 for c in conds]
    raw_cer = [c["raw_cer"] for c in conds]
    fix_cer = [c.get("fixed_cer", 0.0) for c in conds]
    imp_cer = [c["improved_cer"] for c in conds]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    if has_fixed:
        w = 0.27
        b1 = ax1.bar(x - w, raw_wacc, w, label="Raw OCR (None)", color="#EF4444", alpha=0.82)
        b_fix = ax1.bar(x, fix_wacc, w, label="Fixed Preprocess (Legacy)", color="#F59E0B", alpha=0.88)
        b2 = ax1.bar(x + w, imp_wacc, w, label="Adaptive Preprocess (Ours)", color="#10B981")
        wacc_bars = (b1, b_fix, b2)

        b3 = ax2.bar(x - w, raw_cer, w, label="Raw OCR (None)", color="#EF4444", alpha=0.82)
        b3_fix = ax2.bar(x, fix_cer, w, label="Fixed Preprocess (Legacy)", color="#F59E0B", alpha=0.88)
        b4 = ax2.bar(x + w, imp_cer, w, label="Adaptive Preprocess (Ours)", color="#2563EB")
        cer_bars = (b3, b3_fix, b4)
        max_cer = max(max(raw_cer), max(fix_cer), max(imp_cer))
        label_fs = 7.0
    else:
        w = 0.35
        b1 = ax1.bar(x - w / 2, raw_wacc, w, label="Raw OCR (No Preprocess)", color="#EF4444", alpha=0.82)
        b2 = ax1.bar(x + w / 2, imp_wacc, w, label="Assistive Preprocess", color="#10B981")
        wacc_bars = (b1, b2)

        b3 = ax2.bar(x - w / 2, raw_cer, w, label="Raw OCR (No Preprocess)", color="#EF4444", alpha=0.82)
        b4 = ax2.bar(x + w / 2, imp_cer, w, label="Assistive Preprocess", color="#2563EB")
        cer_bars = (b3, b4)
        max_cer = max(max(raw_cer), max(imp_cer))
        label_fs = 8.0

    ax1.set_title("Blind-Photography Robustness: Word Accuracy (↑)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Word Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 124)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    for bars in wacc_bars:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=label_fs)

    ax2.set_title("Blind-Photography Robustness: CER (↓)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Character Error Rate (Lower is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max_cer * 1.28 + 0.025)
    ax2.legend(frameon=False, fontsize=8)
    for bars in cer_bars:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=label_fs)

    fig.tight_layout()
    out_path = out_dir / "ocr_robustness_blind.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def chart_history_category_breakdown(out_dir: Path) -> Path | None:
    hist_json = REPORTS_DIR / "sang_history_eval.json"
    if not hist_json.exists():
        return None
    data = json.loads(hist_json.read_text(encoding="utf-8"))
    ablation = data.get("ocr_ablation") or []
    if not ablation:
        return None
    breakdown = ablation[-1].get("category_breakdown") or {}
    if not breakdown:
        return None

    cat_names = {
        "book_cover": "Book Covers",
        "chart": "Charts",
        "concept_diagram": "Concept\nDiagrams",
        "historical_map": "Historical\nMaps",
        "org_chart": "Org\nCharts",
        "timeline": "Timelines",
    }
    cats = list(breakdown.keys())
    labels = [f"{cat_names.get(c, c)}\n(n={breakdown[c]['num_samples']})" for c in cats]
    f1s = [breakdown[c]["mean_token_f1"] * 100.0 for c in cats]
    waccs = [breakdown[c]["mean_word_accuracy"] * 100.0 for c in cats]

    x = np.arange(len(cats))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    b1 = ax.bar(x - w / 2, f1s, w, label="Token F1 (VI Diacritics) ↑", color="#10B981")
    b2 = ax.bar(x + w / 2, waccs, w, label="Word Accuracy ↑", color="#3B82F6")
    total_n = data.get("num_ocr_samples", sum(breakdown[c]["num_samples"] for c in cats))
    ax.set_title(
        f"Exp D (RapidOCR + VietOCR + XY-Cut + Adaptive) by Figure Type (N={total_n})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_ylabel("Score (%) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 114)
    ax.legend(frameon=False, fontsize=8.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "history_ocr_by_category.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def chart_spatial_and_tts(out_dir: Path) -> Path | None:
    sp_md = REPORTS_DIR / "sang_spatial_ablation.md"
    hist_json = REPORTS_DIR / "sang_history_eval.json"
    if not sp_md.exists() or not hist_json.exists():
        return None

    sp_rows = _parse_md_table(sp_md, "## 1. Single-Threshold")
    tts = json.loads(hist_json.read_text(encoding="utf-8")).get("tts_eval", {})
    if len(sp_rows) < 4 or not tts:
        return None

    sp_labels = ["Single\n0.25", "Single\n0.40", "Single\n0.55", "Dual\n(0.25/0.30)"]
    reg_acc = [_clean_num(r[1]) for r in sp_rows[:4]]
    haz_rec = [_clean_num(r[4]) for r in sp_rows[:4]]
    haz_f1 = [_clean_num(r[5]) for r in sp_rows[:4]]

    x = np.arange(len(sp_labels))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    b1 = ax1.bar(x - w, reg_acc, w, label="Region Acc (%)", color="#3B82F6")
    b2 = ax1.bar(x, haz_rec, w, label="Hazard Recall (%)", color="#F59E0B")
    b3 = ax1.bar(x + w, haz_f1, w, label="Hazard F1 (%)", color="#10B981")
    ax1.set_title("Spatial Safety (YOLOv8n, COCO128 N=126)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Score (%) ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sp_labels, fontsize=8.5)
    ax1.set_ylim(0, 102)
    ax1.legend(frameon=False, fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    # Right subplot: Edge-TTS Cold Miss vs LRU Cache Hit (log scale for clarity)
    miss_ms = float(tts.get("tts_miss_mean_ms", 900.0))
    hit_ms = float(tts.get("tts_cache_hit_mean_ms", 1.0))
    speedup = miss_ms / max(hit_ms, 0.01)
    bars_t = ax2.bar(
        ["Edge-TTS Cold Call\n(Network Stream)", "In-Memory LRU Cache\n(Repeated Alerts)"],
        [miss_ms, hit_ms],
        width=0.45,
        color=["#6366F1", "#10B981"],
    )
    ax2.set_yscale("log")
    ax2.set_ylim(0.2, miss_ms * 4.5)
    ax2.set_ylabel("Latency (ms, log scale) ↓")
    ax2.set_title(f"TTS Latency Optimization ({speedup:.0f}x Faster on Cache Hit)", fontsize=10.5, fontweight="bold")
    for bar, val in zip(bars_t, [miss_ms, hit_ms]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.25,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path = out_dir / "spatial_safety_and_tts.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    for fn in (
        chart_ocr_ablation_4way,
        chart_xycut_upgrade,
        chart_blind_robustness,
        chart_history_category_breakdown,
        chart_spatial_and_tts,
    ):
        p = fn(CHARTS_DIR)
        if p is not None:
            generated.append(p)
            print(f"[CHART] {p}")
    print(f"Generated {len(generated)} chart(s) in {CHARTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
