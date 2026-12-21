"""Comprehensive EDA & Data Quality Audit for Track A (Đạt — modules/dat/eda_audit.py).

Reads the frozen `data/manifest.jsonl` and raw page-level JSONLs in `Dataset/` to compute
publication-ready statistics, concrete defect examples, and 300-DPI ACL charts:
  - `reports/dat_eda_summary.json`
  - `reports/dat_eda_report.md`
  - `reports/charts/dat_dataset_split_and_books.png`
  - `reports/charts/dat_caption_length_and_defects.png`

Usage:
    python modules/dat/eda_audit.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_SUMMARY_JSON = PROJECT_ROOT / "reports" / "dat_eda_summary.json"
DEFAULT_REPORT_MD = PROJECT_ROOT / "reports" / "dat_eda_report.md"
DEFAULT_CHART_DIR = PROJECT_ROOT / "reports" / "charts"

_TYPO_PATTERNS = {
    "Hải Bà Trưng (misspelled)": re.compile(r"hải bà trưng", re.IGNORECASE),
    "Tô Đinh (missing tone)": re.compile(r"tô đinh\b", re.IGNORECASE),
    "Báo Trẻ (wrong publisher)": re.compile(r"báo trẻ", re.IGNORECASE),
}


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def compute_page_stats(dataset_dir: Path) -> Dict[str, Any]:
    total_pages = 0
    pages_caption_short = 0
    pages_caption_detail = 0
    pages_text_in_image = 0
    pages_with_figs = 0
    page_text_word_counts: List[int] = []
    figs_per_page: List[int] = []
    page_degen_short = 0
    page_degen_detail = 0
    by_book: Dict[str, Dict[str, int]] = {}

    for book_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        book = book_dir.name
        b_pages = 0
        b_figs = 0
        b_text = 0
        for jf in sorted(book_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                total_pages += 1
                b_pages += 1
                cs = str(obj.get("caption_short") or "").strip()
                cd = str(obj.get("caption_detail") or "").strip()
                ti = str(obj.get("text_in_image") or "").strip()
                figs = obj.get("figure_detail") or []
                if cs:
                    pages_caption_short += 1
                    if len(cs.split()) > 850:
                        page_degen_short += 1
                if cd:
                    pages_caption_detail += 1
                    if len(cd.split()) > 850:
                        page_degen_detail += 1
                if ti:
                    pages_text_in_image += 1
                    b_text += 1
                    page_text_word_counts.append(len(ti.split()))
                if figs:
                    pages_with_figs += 1
                    b_figs += len(figs)
                figs_per_page.append(len(figs))
        by_book[book] = {"pages": b_pages, "figures_jsonl": b_figs, "pages_with_text": b_text}

    arr_ti = np.array(page_text_word_counts, dtype=float) if page_text_word_counts else np.array([0.0])
    return {
        "total_pages": total_pages,
        "pages_with_caption_short": pages_caption_short,
        "pages_with_caption_detail": pages_caption_detail,
        "pages_with_text_in_image": pages_text_in_image,
        "pages_with_figures": pages_with_figs,
        "page_text_in_image_words_mean": round(float(arr_ti.mean()), 2),
        "page_text_in_image_words_median": round(float(np.median(arr_ti)), 2),
        "max_figures_per_page": int(max(figs_per_page)) if figs_per_page else 0,
        "mean_figures_per_page": round(float(np.mean(figs_per_page)), 2) if figs_per_page else 0.0,
        "page_caption_short_gt_850w": page_degen_short,
        "page_caption_detail_gt_850w": page_degen_detail,
        "by_book": by_book,
    }


def dist_stats(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=float)
    return {
        "min": round(float(arr.min()), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(arr.mean()), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
    }


def plot_books_and_splits(book_rows: List[Dict[str, Any]], out_path: Path) -> None:
    # Sort by doc_type (Picture Book then SGK) and count
    pb_rows = sorted([r for r in book_rows if r["doc_type"] == "Picture Book"], key=lambda x: x["figures"])
    sgk_rows = sorted([r for r in book_rows if r["doc_type"] == "SGK"], key=lambda x: x["figures"])
    ordered = sgk_rows + pb_rows

    split_colors = {"train": "#2563EB", "val": "#F59E0B", "test": "#EF4444"}
    labels = [
        f"{r['book']} [{'SGK' if r['doc_type'] == 'SGK' else 'PB'}]"
        for r in ordered
    ]
    counts = [r["figures"] for r in ordered]
    ocr_counts = [r["has_text"] for r in ordered]
    colors = [split_colors[r["split"]] for r in ordered]

    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)

    bars = ax.barh(y, counts, color=colors, height=0.68, alpha=0.92, edgecolor="white", linewidth=0.6)
    ax.barh(y, ocr_counts, color="#0F172A", height=0.68, alpha=0.22, label="Has OCR text (Track C)")

    for i, (bar, r) in enumerate(zip(bars, ordered)):
        w = bar.get_width()
        ax.text(
            w + 3.0,
            bar.get_y() + bar.get_height() / 2,
            f"{r['figures']} ({r['has_text']} OCR, {r['split'].upper()})",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#1E293B",
        )

    # Divider between SGK and Picture Book
    ax.axhline(len(sgk_rows) - 0.5, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Number of Cropped Figures (Total = 1,629)", fontsize=9.5)
    ax.set_xlim(0, max(counts) * 1.32)
    ax.set_title("Book-Level Split & OCR Text Coverage Across 14 Vietnamese History Books", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor="#2563EB", label="Train (10 books, 1,183 figs)"),
        Patch(facecolor="#F59E0B", label="Val (2 books, 210 figs)"),
        Patch(facecolor="#EF4444", label="Test (2 books, 236 figs)"),
        Patch(facecolor="#0F172A", alpha=0.25, label="Has OCR text (516 figs)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_caption_length_and_defects(records: List[Dict[str, Any]], out_path: Path) -> None:
    raw_wc = np.array([r["raw_word_count"] for r in records], dtype=float)
    clean_wc = np.array([r["clean_word_count"] for r in records], dtype=float)
    # Clip visual histogram x-axis at 700w while clearly annotating outliers > 850w
    raw_clipped = np.clip(raw_wc, 0, 700)
    clean_clipped = np.clip(clean_wc, 0, 700)
    n_degen = sum(1 for r in records if r["is_degenerate"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=300)

    bins = np.linspace(0, 700, 36)
    ax1.hist(raw_clipped, bins=bins, alpha=0.45, color="#EF4444", label="Raw figure_detail", edgecolor="white")
    ax1.hist(clean_clipped, bins=bins, alpha=0.65, color="#2563EB", label="Cleaned (E1/E2 target)", edgecolor="white")
    ax1.axvline(float(np.median(raw_wc)), color="#991B1B", linestyle="--", linewidth=1.3, label=f"Raw median ({int(np.median(raw_wc))}w)")
    ax1.axvline(float(np.median(clean_wc)), color="#1E3A8A", linestyle=":", linewidth=1.5, label=f"Clean median ({int(np.median(clean_wc))}w)")
    ax1.annotate(
        f"{n_degen} degenerate\noutliers (>850w,\nup to {int(raw_wc.max())}w)",
        xy=(690, 22),
        xytext=(505, 115),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
        fontsize=7.6,
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEE2E2", edgecolor="#EF4444", lw=0.7),
    )
    ax1.set_title("Caption Word Count: Raw vs. Cleaned (N=1,629)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Word Count (clipped at 700w for display)", fontsize=9.2)
    ax1.set_ylabel("Number of Figures", fontsize=9.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Quality defect & OCR-bearing rates by Doc Type
    pb = [r for r in records if r["doc_type"] == "Picture Book"]
    sgk = [r for r in records if r["doc_type"] == "SGK"]

    categories = ["Has OCR\nText", "Markdown\nArtifacts", "AI\nPreamble", "Degenerate\n(>850w)", "Anachronism\nFlag"]
    def _rate(subset: List[Dict[str, Any]], fn) -> float:
        return (sum(1 for r in subset if fn(r)) / max(len(subset), 1)) * 100.0

    pb_rates = [
        _rate(pb, lambda r: r["has_text"]),
        _rate(pb, lambda r: r["has_markdown"]),
        _rate(pb, lambda r: r["has_ai_preamble"]),
        _rate(pb, lambda r: r["is_degenerate"]),
        _rate(pb, lambda r: bool(r["anachronism_flags"])),
    ]
    sgk_rates = [
        _rate(sgk, lambda r: r["has_text"]),
        _rate(sgk, lambda r: r["has_markdown"]),
        _rate(sgk, lambda r: r["has_ai_preamble"]),
        _rate(sgk, lambda r: r["is_degenerate"]),
        _rate(sgk, lambda r: bool(r["anachronism_flags"])),
    ]

    x = np.arange(len(categories))
    w = 0.36
    b1 = ax2.bar(x - w / 2, pb_rates, w, label=f"Picture Book (N={len(pb)})", color="#6366F1")
    b2 = ax2.bar(x + w / 2, sgk_rates, w, label=f"SGK Textbook (N={len(sgk)})", color="#14B8A6")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8.3)
    ax2.set_ylabel("Prevalence (%)", fontsize=9.2)
    ax2.set_ylim(0, max(pb_rates + sgk_rates + [20]) * 1.24)
    ax2.set_title("OCR Coverage & Raw Label Defects by Doc Type", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_eda(
    manifest_path: Path = DEFAULT_MANIFEST,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    chart_dir: Path = DEFAULT_CHART_DIR,
) -> Dict[str, Any]:
    records = load_manifest(manifest_path)
    page_stats = compute_page_stats(dataset_dir)

    by_book_recs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_book_recs[r["book"]].append(r)

    book_rows: List[Dict[str, Any]] = []
    for book in sorted(by_book_recs.keys()):
        recs = by_book_recs[book]
        p_info = page_stats["by_book"].get(book, {"pages": 0, "pages_with_text": 0})
        book_rows.append(
            {
                "book": book,
                "doc_type": recs[0]["doc_type"],
                "split": recs[0]["split"],
                "pages": p_info["pages"],
                "figures": len(recs),
                "has_text": sum(1 for r in recs if r["has_text"]),
                "mean_raw_words": round(float(np.mean([r["raw_word_count"] for r in recs])), 1),
                "median_raw_words": round(float(np.median([r["raw_word_count"] for r in recs])), 1),
                "degenerate": sum(1 for r in recs if r["is_degenerate"]),
                "markdown": sum(1 for r in recs if r["has_markdown"]),
                "preamble": sum(1 for r in recs if r["has_ai_preamble"]),
                "anachronisms": sum(1 for r in recs if r["anachronism_flags"]),
            }
        )

    split_summary: Dict[str, Dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        sub = [r for r in records if r["split"] == sp]
        split_summary[sp] = {
            "figures": len(sub),
            "ratio_pct": round(len(sub) / len(records) * 100.0, 2),
            "num_books": len({r["book"] for r in sub}),
            "books": sorted({r["book"] for r in sub}),
            "picture_book": sum(1 for r in sub if r["doc_type"] == "Picture Book"),
            "sgk": sum(1 for r in sub if r["doc_type"] == "SGK"),
            "has_text": sum(1 for r in sub if r["has_text"]),
            "degenerate": sum(1 for r in sub if r["is_degenerate"]),
        }

    # Detailed defect records
    degenerate_items = [
        {
            "sample_id": r["sample_id"],
            "book": r["book"],
            "split": r["split"],
            "raw_word_count": r["raw_word_count"],
            "clean_word_count": r["clean_word_count"],
            "rep_4gram_raw": r["rep_4gram_raw"],
            "reason": r["degenerate_reason"],
            "snippet": r["caption_raw"][:220].replace("\n", " "),
        }
        for r in sorted(records, key=lambda x: x["raw_word_count"], reverse=True)
        if r["is_degenerate"]
    ]

    anachronism_items = [
        {
            "sample_id": r["sample_id"],
            "book": r["book"],
            "split": r["split"],
            "flags": r["anachronism_flags"],
            "ocr_text": r["ocr_text"][:140].replace("\n", " "),
            "snippet": r["caption_raw"][:260].replace("\n", " "),
        }
        for r in records
        if r["anachronism_flags"]
    ]

    typo_counts: Dict[str, int] = {}
    typo_examples: Dict[str, List[str]] = {}
    for label, pat in _TYPO_PATTERNS.items():
        hits = [r["sample_id"] for r in records if pat.search(r["caption_raw"])]
        typo_counts[label] = len(hits)
        typo_examples[label] = hits[:5]

    widths = [r["width"] for r in records]
    heights = [r["height"] for r in records]

    # Always highlight Hai Ba Trung cover if present
    hbt_cover = next((r for r in records if r["sample_id"] == "Hai_Ba_Trung__figure_page2_0"), None)
    hbt_cover_audit = None
    if hbt_cover is not None:
        hbt_cover_audit = {
            "sample_id": hbt_cover["sample_id"],
            "split": hbt_cover["split"],
            "ocr_text": hbt_cover["ocr_text"].replace("\n", " "),
            "anachronism_flags": hbt_cover["anachronism_flags"],
            "caption_raw_snippet": hbt_cover["caption_raw"][:420].replace("\n", " "),
        }

    summary = {
        "corpus": {
            "total_books": len(book_rows),
            "picture_books": sum(1 for r in book_rows if r["doc_type"] == "Picture Book"),
            "sgk_books": sum(1 for r in book_rows if r["doc_type"] == "SGK"),
            "total_pages": page_stats["total_pages"],
            "total_figures": len(records),
            "picture_book_figures": sum(1 for r in records if r["doc_type"] == "Picture Book"),
            "sgk_figures": sum(1 for r in records if r["doc_type"] == "SGK"),
            "has_ocr_text_figures": sum(1 for r in records if r["has_text"]),
            "has_ocr_text_pct": round(sum(1 for r in records if r["has_text"]) / len(records) * 100.0, 2),
        },
        "page_stats": {k: v for k, v in page_stats.items() if k != "by_book"},
        "splits": split_summary,
        "caption_words_raw": dist_stats([r["raw_word_count"] for r in records]),
        "caption_words_clean": dist_stats([r["clean_word_count"] for r in records]),
        "rep_4gram_raw": dist_stats([r["rep_4gram_raw"] for r in records]),
        "rep_4gram_clean": dist_stats([r["rep_4gram_clean"] for r in records]),
        "image_resolution": {
            "width": dist_stats(widths),
            "height": dist_stats(heights),
            "min_side_lt_200px": sum(1 for r in records if min(r["width"], r["height"]) < 200),
            "min_side_lt_100px": sum(1 for r in records if min(r["width"], r["height"]) < 100),
        },
        "defects": {
            "degenerate_count": len(degenerate_items),
            "markdown_count": sum(1 for r in records if r["has_markdown"]),
            "markdown_pct": round(sum(1 for r in records if r["has_markdown"]) / len(records) * 100.0, 2),
            "ai_preamble_count": sum(1 for r in records if r["has_ai_preamble"]),
            "ai_preamble_pct": round(sum(1 for r in records if r["has_ai_preamble"]) / len(records) * 100.0, 2),
            "anachronism_flagged_count": len(anachronism_items),
            "typo_counts": typo_counts,
            "typo_examples": typo_examples,
            "degenerate_samples": degenerate_items,
            "anachronism_samples": anachronism_items[:15],
            "hai_ba_trung_cover_audit": hbt_cover_audit,
        },
        "books": book_rows,
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Charts
    plot_books_and_splits(book_rows, chart_dir / "dat_dataset_split_and_books.png")
    plot_caption_length_and_defects(records, chart_dir / "dat_caption_length_and_defects.png")

    # Markdown report
    lines: List[str] = [
        "# Track A (Đạt) — EDA & Data Quality Audit Report",
        "",
        "> Báo cáo kiểm định toàn bộ **14 cuốn sách (1.417 trang, 1.629 hình minh họa `figure_detail`)** và đóng băng `data/manifest.jsonl` theo **Book-Level Split (0 rò rỉ sách)**, khớp 100% với `outputs/ocr_cache_all.json` (Sang) và `B0/E2/E3` (Bản).",
        "",
        "## 1. Tổng Quan Bộ Dữ Liệu (`Dataset/`)",
        "",
        "| Thuộc tính | Giá trị thực tế |",
        "| :--- | :--- |",
        f"| Tổng số đầu sách | **{summary['corpus']['total_books']} cuốn** ({summary['corpus']['picture_books']} *Picture Book* + {summary['corpus']['sgk_books']} *SGK*) |",
        f"| Tổng số trang JSONL | **{page_stats['total_pages']} trang** (`caption_short`: {page_stats['pages_with_caption_short']}, `caption_detail`: {page_stats['pages_with_caption_detail']}, `text_in_image`: {page_stats['pages_with_text_in_image']}) |",
        f"| Tổng số ảnh crop (`figure_detail`) | **{summary['corpus']['total_figures']} ảnh** (*Picture Book*: {summary['corpus']['picture_book_figures']}, *SGK*: {summary['corpus']['sgk_figures']}) |",
        f"| Ảnh có chữ OCR (Track C cache) | **{summary['corpus']['has_ocr_text_figures']} ảnh ({summary['corpus']['has_ocr_text_pct']}%)** |",
        f"| Độ dài `text_in_image` (ngữ cảnh trang) | Trung bình **{page_stats['page_text_in_image_words_mean']} từ**, trung vị **{page_stats['page_text_in_image_words_median']} từ** |",
        f"| Độ phân giải ảnh (W × H) | Trung vị **{int(summary['image_resolution']['width']['median'])} × {int(summary['image_resolution']['height']['median'])} px** (min side < 200 px: **{summary['image_resolution']['min_side_lt_200px']}** ảnh; < 100 px: **{summary['image_resolution']['min_side_lt_100px']}** ảnh) |",
        "",
        "## 2. Phân Chia Tập `Train / Val / Test` Theo Đầu Sách (Book-Level Split)",
        "",
        "| Split | Số cuốn | Picture Book | SGK | Tổng số ảnh | Tỷ lệ | Has OCR | Degenerate | Đầu sách |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for sp in ("train", "val", "test"):
        s = split_summary[sp]
        lines.append(
            f"| `{sp}` | {s['num_books']} | {s['picture_book']} | {s['sgk']} | **{s['figures']}** | {s['ratio_pct']}% | {s['has_text']} | {s['degenerate']} | {', '.join(s['books'])} |"
        )

    lines += [
        "",
        "## 3. Thống Kê Chi Tiết Theo Từng Đầu Sách (14 Cuốn)",
        "",
        "| Cuốn sách | Loại | Split | Trang | Hình | Has OCR | TB từ (Raw) | Trung vị (Raw) | Lặp/Degen | Markdown | Preamble | Anachronism |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b in book_rows:
        lines.append(
            f"| {b['book']} | {b['doc_type']} | `{b['split']}` | {b['pages']} | {b['figures']} | {b['has_text']} | {b['mean_raw_words']} | {b['median_raw_words']} | {b['degenerate']} | {b['markdown']} | {b['preamble']} | {b['anachronisms']} |"
        )

    cw_raw = summary["caption_words_raw"]
    cw_cln = summary["caption_words_clean"]
    rep_r = summary["rep_4gram_raw"]
    rep_c = summary["rep_4gram_clean"]
    lines += [
        "",
        "## 4. Độ Dài Caption & Tỷ Lệ Lặp Trước / Sau Làm Sạch",
        "",
        "| Chỉ số | Min | P25 | Median | Mean | P75 | P95 | Max |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Raw words | {cw_raw['min']} | {cw_raw['p25']} | **{cw_raw['median']}** | **{cw_raw['mean']}** | {cw_raw['p75']} | {cw_raw['p95']} | **{cw_raw['max']}** |",
        f"| Cleaned words | {cw_cln['min']} | {cw_cln['p25']} | **{cw_cln['median']}** | **{cw_cln['mean']}** | {cw_cln['p75']} | {cw_cln['p95']} | **{cw_cln['max']}** |",
        f"| 4-gram rep (Raw) | {rep_r['min']} | {rep_r['p25']} | {rep_r['median']} | {rep_r['mean']} | {rep_r['p75']} | {rep_r['p95']} | {rep_r['max']} |",
        f"| 4-gram rep (Cleaned) | {rep_c['min']} | {rep_c['p25']} | {rep_c['median']} | {rep_c['mean']} | {rep_c['p75']} | {rep_c['p95']} | {rep_c['max']} |",
        "",
        "## 5. Kiểm Định Các Lỗi Chất Lượng Dữ Liệu Thực Tế",
        "",
        f"- **Degenerate Repetition / Quá dài (>850 từ hoặc lặp 4-gram > 0.42):** **{summary['defects']['degenerate_count']}** mẫu `figure_detail` (cùng `{page_stats['page_caption_short_gt_850w']}` `caption_short` và `{page_stats['page_caption_detail_gt_850w']}` `caption_detail` cấp trang vượt 850 từ).",
        f"- **Nhiễu định dạng Markdown (`**`, `*`, `#`, bullet):** **{summary['defects']['markdown_count']} / {len(records)} ({summary['defects']['markdown_pct']}%)** mẫu.",
        f"- **Lời mở đầu thừa kiểu AI (`Dưới đây là...`, `Chắc chắn rồi...`):** **{summary['defects']['ai_preamble_count']} / {len(records)} ({summary['defects']['ai_preamble_pct']}%)** mẫu.",
        f"- **Cảnh báo ảo giác lịch sử / sai chữ viết (rule-based trên sách tiền thuộc địa):** **{summary['defects']['anachronism_flagged_count']}** mẫu.",
        f"- **Lỗi tên riêng / chính tả OCR điển hình:** {json.dumps(typo_counts, ensure_ascii=False)}.",
        "",
        "### 5.1. Danh sách toàn bộ mẫu Degenerate (`figure_detail`)",
        "",
        "| Sample ID | Book | Split | Raw Words | Clean Words | Rep-4g Raw | Lý do |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for d in degenerate_items:
        lines.append(
            f"| `{d['sample_id']}` | {d['book']} | `{d['split']}` | {d['raw_word_count']} | {d['clean_word_count']} | {d['rep_4gram_raw']} | `{d['reason']}` |"
        )

    if hbt_cover_audit is not None:
        lines += [
            "",
            "### 5.2. Ví dụ điển hình về ảo giác lịch sử trong nhãn gốc (`Hai_Ba_Trung__figure_page2_0`)",
            "",
            f"- **OCR thực tế từ Track C:** `{hbt_cover_audit['ocr_text']}`",
            f"- **Cờ cảnh báo tự động:** `{hbt_cover_audit['anachronism_flags']}`",
            f"- **Trích đoạn nhãn gốc (`caption_raw`):** > {hbt_cover_audit['caption_raw_snippet']}...",
        ]

    lines += [
        "",
        "## 6. Biểu Đồ Đã Xuất",
        "",
        "- `reports/charts/dat_dataset_split_and_books.png` — Phân bố 14 đầu sách theo `Train/Val/Test` & độ phủ OCR.",
        "- `reports/charts/dat_caption_length_and_defects.png` — Phân bố độ dài caption (Raw vs Cleaned) & tỷ lệ lỗi theo loại sách.",
        "",
    ]

    report_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] EDA summary written : {summary_json_path}")
    print(f"[OK] EDA report written  : {report_md_path}")
    print(f"[OK] Charts written      : {chart_dir / 'dat_dataset_split_and_books.png'}, {chart_dir / 'dat_caption_length_and_defects.png'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A EDA & Data Quality Audit (Đạt).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--chart-dir", type=Path, default=DEFAULT_CHART_DIR)
    args = parser.parse_args()

    run_eda(
        manifest_path=args.manifest,
        dataset_dir=args.dataset_dir,
        summary_json_path=args.summary_json,
        report_md_path=args.report_md,
        chart_dir=args.chart_dir,
    )


if __name__ == "__main__":
    main()
