"""Quantitative Benchmark & Visualization for Track A `QualityGatePlugin`.

Evaluates `modules/dat/quality_gate_plugin.py` across two suites:
  1. Suite 1 (Clean Real Figures): All 1,629 cropped historical figures in `data/manifest.jsonl`
     -> Measures False Reject Rate (FRR), adaptive-preprocess trigger rate, latency (p50/p95).
  2. Suite 2 (Controlled Degraded Stress Test): Stratified 100 real figures from `test`/`val`
     transformed into 6 hard-unusable conditions (600 samples) + 2 mild-degraded conditions
     (200 samples where `is_usable=True` and `needs_adaptive_preprocess=True` is expected).

Exports:
  - `reports/dat_quality_gate_eval.json`
  - `reports/dat_quality_gate_eval.md`
  - `reports/charts/dat_quality_gate_benchmark.png`

Usage:
    python modules/dat/eval_quality_gate.py
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dat.quality_gate_plugin import QualityGatePlugin

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.jsonl"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "dat_quality_gate_eval.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "dat_quality_gate_eval.md"
DEFAULT_CHART = PROJECT_ROOT / "reports" / "charts" / "dat_quality_gate_benchmark.png"


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _latency_summary(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=float)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _select_stratified_samples(records: List[Dict[str, Any]], n_total: int = 100) -> List[Dict[str, Any]]:
    """Select deterministic stratified samples from test+val (50 Picture Book + 50 SGK)."""
    pool = [r for r in records if r["split"] in ("test", "val")]
    pb = [r for r in pool if r["doc_type"] == "Picture Book"]
    sgk = [r for r in pool if r["doc_type"] == "SGK"]
    half = n_total // 2
    idx_pb = np.linspace(0, len(pb) - 1, half, dtype=int)
    idx_sgk = np.linspace(0, len(sgk) - 1, n_total - half, dtype=int)
    return [pb[i] for i in idx_pb] + [sgk[i] for i in idx_sgk]


def _make_degradations(img: Image.Image, rng: np.random.Generator) -> Dict[str, bytes]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)

    # 1. Low resolution (48px min side)
    scale = 48.0 / float(max(min(w, h), 1))
    low_res = rgb.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR)

    # 2. Too dark (brightness scaled x0.12)
    dark = Image.fromarray(np.clip(arr * 0.12, 0, 255).astype(np.uint8))

    # 3. Overexposed (washed out white glare)
    over = Image.fromarray(np.clip(246.0 + (arr / 255.0) * 9.0, 0, 255).astype(np.uint8))

    # 4. Heavy Gaussian blur
    blur = rgb.filter(ImageFilter.GaussianBlur(radius=6.0))

    # 5. Occluded / covered lens (uniform low-contrast gray + tiny noise)
    occ_arr = np.clip(90.0 + rng.normal(0.0, 2.0, size=arr.shape), 0, 255).astype(np.uint8)
    occ = Image.fromarray(occ_arr)

    # 6. Corrupted bytes
    bad_bytes = b"\x89PNG\r\n\x1a\nCORRUPTED_TRUNCATED_PAYLOAD"

    # 7. Mild low-light (gamma 2.6, matching Sang's blind robustness eval)
    mild_dark = Image.fromarray(np.clip(((arr / 255.0) ** 2.6) * 255.0, 0, 255).astype(np.uint8))

    # 8. Mild blur & reduced contrast (usable, should trigger adaptive preprocessing)
    mild_blur = rgb.filter(ImageFilter.GaussianBlur(radius=2.2))
    mb_arr = np.asarray(mild_blur, dtype=np.float32)
    mb_arr = 128.0 + (mb_arr - 128.0) * 0.28
    mild_bc = Image.fromarray(np.clip(mb_arr, 0, 255).astype(np.uint8))

    return {
        "low_resolution": _to_png_bytes(low_res),
        "too_dark": _to_png_bytes(dark),
        "overexposed": _to_png_bytes(over),
        "too_blurry": _to_png_bytes(blur),
        "occluded_low_contrast": _to_png_bytes(occ),
        "corrupted_bytes": bad_bytes,
        "mild_low_light": _to_png_bytes(mild_dark),
        "mild_blur_contrast": _to_png_bytes(mild_bc),
    }


def plot_benchmark(results: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    # Panel 1: Outcome rates across Clean + 6 Unusable + 2 Mild conditions
    labels = ["Clean\n(N=1629)"]
    pass_rates = [results["clean_suite"]["usable_pct"]]
    adaptive_rates = [results["clean_suite"]["adaptive_triggered_pct"]]
    reject_rates = [results["clean_suite"]["frr_pct"]]

    cond_order = [
        ("low_resolution", "Low Res\n(48px)"),
        ("too_dark", "Too Dark\n(x0.12)"),
        ("overexposed", "Overexp.\n(glare)"),
        ("too_blurry", "Blur\n(r=6)"),
        ("occluded_low_contrast", "Occluded\n(lens)"),
        ("corrupted_bytes", "Corrupt\nbytes"),
        ("mild_low_light", "Mild Dark\n(g=2.6)"),
        ("mild_blur_contrast", "Mild Blur\n+LowCtr"),
    ]
    for key, lbl in cond_order:
        c = results["degraded_suite"]["by_condition"][key]
        labels.append(lbl)
        pass_rates.append(c["usable_pct"] - c["adaptive_among_usable_pct"])
        adaptive_rates.append(c["adaptive_among_usable_pct"])
        reject_rates.append(c["reject_pct"])

    x = np.arange(len(labels))
    clean_pass = [p for p in pass_rates]
    adapt_arr = np.array(adaptive_rates)
    rej_arr = np.array(reject_rates)
    # For clean suite, usable_pct includes adaptive; split cleanly so stack == 100%
    clean_pass[0] = results["clean_suite"]["usable_pct"] - results["clean_suite"]["adaptive_triggered_pct"]

    ax1.bar(x, clean_pass, label="Usable (Direct)", color="#10B981")
    ax1.bar(x, adapt_arr, bottom=clean_pass, label="Usable (Adaptive Flag)", color="#F59E0B")
    ax1.bar(x, rej_arr, bottom=np.array(clean_pass) + adapt_arr, label="Rejected (Voice Guide)", color="#EF4444")

    ax1.axvline(0.5, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.axvline(6.5, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylabel("Share of Samples (%)", fontsize=9.2)
    ax1.set_ylim(0, 114)
    ax1.set_title("QualityGate Outcomes: Clean vs. Degraded Inputs", fontsize=10.3, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Latency distribution across all 1,629 real figures vs 30ms SLA
    lat = results["clean_suite"]["latency"]
    names = ["Mean", "p50\n(Median)", "p95", "Max"]
    vals = [lat["mean_ms"], lat["p50_ms"], lat["p95_ms"], lat["max_ms"]]
    bar_colors = ["#3B82F6", "#10B981", "#F59E0B", "#64748B"]
    bars = ax2.bar(names, vals, color=bar_colors, width=0.58)
    ax2.axhline(30.0, color="#EF4444", linestyle="--", linewidth=1.4, label="SLA Budget (30 ms/img)")
    for b, v in zip(bars, vals):
        ax2.annotate(
            f"{v:.2f} ms",
            xy=(b.get_x() + b.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax2.set_ylabel("Latency (ms / image)", fontsize=9.2)
    ax2.set_ylim(0, max(max(vals) * 1.25, 36.0))
    ax2.set_title("CPU Latency on 1,629 Real Figures (Pure PIL+NumPy)", fontsize=10.3, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_benchmark(
    manifest_path: Path = DEFAULT_MANIFEST,
    json_path: Path = DEFAULT_JSON,
    md_path: Path = DEFAULT_MD,
    chart_path: Path = DEFAULT_CHART,
) -> Dict[str, Any]:
    gate = QualityGatePlugin()
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Suite 1: All 1,629 real clean figures
    clean_latencies: List[float] = []
    clean_rejected: List[Dict[str, Any]] = []
    clean_adaptive = 0
    by_doc_type: Dict[str, Dict[str, int]] = {
        "Picture Book": {"total": 0, "rejected": 0, "adaptive": 0},
        "SGK": {"total": 0, "rejected": 0, "adaptive": 0},
    }

    for r in records:
        img_bytes = (PROJECT_ROOT / r["image_path"]).read_bytes()
        diag = gate.diagnose(img_bytes)
        clean_latencies.append(diag.latency_ms)
        dt = r["doc_type"]
        by_doc_type[dt]["total"] += 1
        if not diag.output.is_usable:
            by_doc_type[dt]["rejected"] += 1
            clean_rejected.append(
                {
                    "sample_id": r["sample_id"],
                    "doc_type": dt,
                    "issues": diag.output.issues,
                    "blur_score": diag.output.blur_score,
                    "brightness": diag.output.brightness,
                    "size": f"{diag.width}x{diag.height}",
                }
            )
        elif diag.needs_adaptive_preprocess:
            clean_adaptive += 1
            by_doc_type[dt]["adaptive"] += 1

    n_clean = len(records)
    n_clean_rej = len(clean_rejected)
    lat_stats = _latency_summary(clean_latencies)

    # Suite 2: Stratified 100 real figures x 8 degradations
    subset = _select_stratified_samples(records, n_total=100)
    rng = np.random.default_rng(42)
    unusable_keys = [
        "low_resolution",
        "too_dark",
        "overexposed",
        "too_blurry",
        "occluded_low_contrast",
        "corrupted_bytes",
    ]
    mild_keys = ["mild_low_light", "mild_blur_contrast"]

    by_cond: Dict[str, Dict[str, Any]] = {}
    for k in unusable_keys + mild_keys:
        by_cond[k] = {"total": 0, "rejected": 0, "usable": 0, "adaptive_among_usable": 0, "latencies": []}

    for r in subset:
        with Image.open(PROJECT_ROOT / r["image_path"]) as im:
            variants = _make_degradations(im, rng)
        for k, payload in variants.items():
            diag = gate.diagnose(payload)
            slot = by_cond[k]
            slot["total"] += 1
            slot["latencies"].append(diag.latency_ms)
            if not diag.output.is_usable:
                slot["rejected"] += 1
            else:
                slot["usable"] += 1
                if diag.needs_adaptive_preprocess:
                    slot["adaptive_among_usable"] += 1

    cond_summary: Dict[str, Dict[str, Any]] = {}
    for k, s in by_cond.items():
        tot = max(s["total"], 1)
        cond_summary[k] = {
            "total": s["total"],
            "rejected": s["rejected"],
            "usable": s["usable"],
            "adaptive_among_usable": s["adaptive_among_usable"],
            "reject_pct": round(s["rejected"] / tot * 100.0, 2),
            "usable_pct": round(s["usable"] / tot * 100.0, 2),
            "adaptive_among_usable_pct": round(s["adaptive_among_usable"] / tot * 100.0, 2),
            "latency_p50_ms": round(float(np.percentile(s["latencies"], 50)), 2),
        }

    # Binary metrics: Positive = Unusable (600 degraded), Negative = Clean (1,629 real)
    tp = sum(by_cond[k]["rejected"] for k in unusable_keys)
    fn = sum(by_cond[k]["usable"] for k in unusable_keys)
    fp = n_clean_rej
    tn = n_clean - fp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)

    mild_total = sum(by_cond[k]["total"] for k in mild_keys)
    mild_usable_adapt = sum(by_cond[k]["adaptive_among_usable"] for k in mild_keys)
    mild_usable_all = sum(by_cond[k]["usable"] for k in mild_keys)

    results = {
        "clean_suite": {
            "total": n_clean,
            "usable": tn,
            "usable_pct": round(tn / n_clean * 100.0, 2),
            "rejected": fp,
            "frr_pct": round(fp / n_clean * 100.0, 2),
            "adaptive_triggered": clean_adaptive,
            "adaptive_triggered_pct": round(clean_adaptive / n_clean * 100.0, 2),
            "by_doc_type": {
                dt: {
                    **vals,
                    "frr_pct": round(vals["rejected"] / max(vals["total"], 1) * 100.0, 2),
                    "adaptive_pct": round(vals["adaptive"] / max(vals["total"], 1) * 100.0, 2),
                }
                for dt, vals in by_doc_type.items()
            },
            "latency": lat_stats,
            "rejected_samples": clean_rejected[:20],
        },
        "degraded_suite": {
            "unusable_total": tp + fn,
            "mild_total": mild_total,
            "binary_gate": {
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                "precision_pct": round(prec * 100.0, 2),
                "recall_pct": round(rec * 100.0, 2),
                "f1_pct": round(f1 * 100.0, 2),
                "accuracy_pct": round(acc * 100.0, 2),
            },
            "mild_adaptive_summary": {
                "usable_pct": round(mild_usable_all / max(mild_total, 1) * 100.0, 2),
                "adaptive_triggered_pct": round(mild_usable_adapt / max(mild_total, 1) * 100.0, 2),
            },
            "by_condition": cond_summary,
        },
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_benchmark(results, chart_path)

    # Markdown report
    bg = results["degraded_suite"]["binary_gate"]
    lines = [
        "# Track A (Đạt) — `QualityGatePlugin` Quantitative Benchmark",
        "",
        "> Đánh giá trên toàn bộ **1.629 ảnh thật** (`Dataset/`) và **800 mẫu suy biến có kiểm soát** (100 ảnh phân tầng `val/test` × 6 lỗi nặng + 2 mức nhẹ kích hoạt Adaptive Preprocessing). Chạy thuần CPU (`PIL + NumPy`, không cần OpenCV).",
        "",
        "## 1. Tổng Kết Chỉ Số Chính",
        "",
        "| Chỉ số | Kết quả | Mục tiêu |",
        "| :--- | :---: | :---: |",
        f"| Clean False Reject Rate (`N=1.629`) | **{results['clean_suite']['frr_pct']}%** ({fp}/{n_clean}) | < 1.0% |",
        f"| Hard-Degraded Precision (`N=600` lỗi vs `1.629` sạch) | **{bg['precision_pct']}%** | ≥ 95% |",
        f"| Hard-Degraded Recall (`6` nhóm lỗi nặng) | **{bg['recall_pct']}%** ({tp}/{tp+fn}) | ≥ 95% |",
        f"| Hard-Degraded **F1 / Accuracy** | **{bg['f1_pct']}% / {bg['accuracy_pct']}%** | ≥ 95% |",
        f"| Mild-Degraded Adaptive Trigger (`N=200`) | **{results['degraded_suite']['mild_adaptive_summary']['adaptive_triggered_pct']}%** (usable {results['degraded_suite']['mild_adaptive_summary']['usable_pct']}%) | Cao |",
        f"| CPU Latency (`mean / p50 / p95 / max`) | **{lat_stats['mean_ms']} / {lat_stats['p50_ms']} / {lat_stats['p95_ms']} / {lat_stats['max_ms']} ms** | p50 < 30 ms |",
        "",
        "## 2. Kết Quả Chi Tiết Theo Loại Ảnh & Điều Kiện Suy Biến",
        "",
        "| Tập / Điều kiện | N | Rejected (%) | Usable Direct (%) | Usable + Adaptive (%) | p50 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Clean — `Picture Book` | {by_doc_type['Picture Book']['total']} | {results['clean_suite']['by_doc_type']['Picture Book']['frr_pct']}% | {round(100 - results['clean_suite']['by_doc_type']['Picture Book']['frr_pct'] - results['clean_suite']['by_doc_type']['Picture Book']['adaptive_pct'], 2)}% | {results['clean_suite']['by_doc_type']['Picture Book']['adaptive_pct']}% | — |",
        f"| Clean — `SGK` | {by_doc_type['SGK']['total']} | {results['clean_suite']['by_doc_type']['SGK']['frr_pct']}% | {round(100 - results['clean_suite']['by_doc_type']['SGK']['frr_pct'] - results['clean_suite']['by_doc_type']['SGK']['adaptive_pct'], 2)}% | {results['clean_suite']['by_doc_type']['SGK']['adaptive_pct']}% | — |",
    ]
    for k in unusable_keys + mild_keys:
        c = cond_summary[k]
        direct = round(c["usable_pct"] - c["adaptive_among_usable_pct"], 2)
        lines.append(
            f"| `{k}` | {c['total']} | **{c['reject_pct']}%** | {direct}% | {c['adaptive_among_usable_pct']}% | {c['latency_p50_ms']} |"
        )

    lines += [
        "",
        "## 3. Biểu Đồ Đã Xuất",
        "",
        "- `reports/charts/dat_quality_gate_benchmark.png`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[OK] QualityGate benchmark JSON : {json_path}")
    print(f"[OK] QualityGate benchmark MD   : {md_path}")
    print(f"[OK] QualityGate chart          : {chart_path}")
    print(f"     Clean FRR (N={n_clean})      : {results['clean_suite']['frr_pct']}% ({fp}/{n_clean}), adaptive={results['clean_suite']['adaptive_triggered_pct']}%")
    print(f"     Hard Gate P/R/F1/Acc       : {bg['precision_pct']}% / {bg['recall_pct']}% / {bg['f1_pct']}% / {bg['accuracy_pct']}%")
    print(f"     Latency mean/p50/p95/max   : {lat_stats['mean_ms']} / {lat_stats['p50_ms']} / {lat_stats['p95_ms']} / {lat_stats['max_ms']} ms")
    for k in unusable_keys + mild_keys:
        c = cond_summary[k]
        print(f"       - {k:22s}: reject={c['reject_pct']:6.2f}% | usable_direct={c['usable_pct'] - c['adaptive_among_usable_pct']:6.2f}% | adaptive={c['adaptive_among_usable_pct']:6.2f}%")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Track A QualityGatePlugin (Đạt).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--chart", type=Path, default=DEFAULT_CHART)
    args = parser.parse_args()

    run_benchmark(
        manifest_path=args.manifest,
        json_path=args.json,
        md_path=args.md,
        chart_path=args.chart,
    )


if __name__ == "__main__":
    main()
