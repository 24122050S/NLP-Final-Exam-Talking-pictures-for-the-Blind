"""End-to-End Pipeline Latency Benchmark for Track D (Tài).

Measures per-stage latency (`QualityGate`, `OCR + XY-Cut`, `Grounded VLM`, `TTS`)
and Total End-to-End Latency (`mean`, `p50`, `p95`, `min`, `max`) across all 3
verbosity modes (`concise`, `medium`, `detailed`) in either Mock or Real Plugin mode.

Exports:
- `reports/tai_e2e_latency.json`
- `reports/tai_e2e_latency.md`
- `reports/charts/tai_e2e_latency.png`

Usage:
    python -m modules.tai.benchmark_e2e --runs 15 --output-dir reports
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageDraw

from modules.tai.app.registry import PluginRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"


def _make_benchmark_image(width: int = 512, height: int = 384) -> bytes:
    img = Image.new("RGB", (width, height), color=(248, 245, 236))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, width - 16, height - 16], outline=(30, 41, 59), width=4)
    draw.line([(48, height // 2), (width - 48, height // 2)], fill=(37, 99, 235), width=5)
    for idx, x in enumerate((100, 256, 412)):
        draw.ellipse([x - 18, height // 2 - 18, x + 18, height // 2 + 18], fill=(220, 38, 38))
        draw.text((x - 24, height // 2 + 28), f"19{45 + idx * 5}", fill=(15, 23, 42))
    draw.text((110, 40), "LICH SU VIET NAM — BENCHMARK FIGURE", fill=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def run_latency_benchmark(
    runs: int = 15,
    use_real_plugins: bool | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    registry = PluginRegistry(use_real_plugins=use_real_plugins)
    img_bytes = _make_benchmark_image()

    # Warm-up run
    warm_res = registry.run_pipeline(img_bytes, mode="medium", lang="vi", speech_rate=1.0)
    effective_mode = warm_res.plugin_mode

    by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("concise", "medium", "detailed"):
        qg_list: List[float] = []
        ocr_list: List[float] = []
        vlm_list: List[float] = []
        tts_list: List[float] = []
        tot_list: List[float] = []

        for _ in range(runs):
            res = registry.run_pipeline(
                img_bytes,
                mode=mode,
                lang="vi",
                speech_rate=1.0,
                page_context="Kháng chiến chống Pháp 1945–1954.",
            )
            qg_list.append(res.latency.quality_ms)
            ocr_list.append(res.latency.ocr_ms)
            vlm_list.append(res.latency.caption_ms)
            tts_list.append(res.latency.tts_ms)
            tot_list.append(res.latency.total_e2e_ms)

        by_mode[mode] = {
            "runs": runs,
            "quality_ms": _stats(qg_list),
            "ocr_ms": _stats(ocr_list),
            "caption_ms": _stats(vlm_list),
            "tts_ms": _stats(tts_list),
            "total_e2e_ms": _stats(tot_list),
        }

    report = {
        "plugin_mode": effective_mode,
        "active_plugins": registry.active_plugins,
        "runs_per_mode": runs,
        "by_mode": by_mode,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tai_e2e_latency.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Track D (Tài) — End-to-End Pipeline Latency Benchmark",
        "",
        f"- **Plugin Mode:** `{report['plugin_mode']}`",
        f"- **Active Plugins:** `{report['active_plugins']}`",
        f"- **Runs per Verbosity Mode:** `{runs}` (after 1 warm-up run)",
        "",
        "| Mode | QualityGate p50 (ms) | OCR p50 (ms) | VLM p50 (ms) | TTS p50 (ms) | Total E2E p50 (ms) | Total E2E p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode, data in by_mode.items():
        md_lines.append(
            f"| `{mode}` | {data['quality_ms']['p50']:.2f} | {data['ocr_ms']['p50']:.2f} | "
            f"{data['caption_ms']['p50']:.2f} | {data['tts_ms']['p50']:.2f} | "
            f"**{data['total_e2e_ms']['p50']:.2f}** | {data['total_e2e_ms']['p95']:.2f} |"
        )
    (output_dir / "tai_e2e_latency.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _try_plot_latency_chart(report, output_dir / "charts" / "tai_e2e_latency.png")
    return report


def _try_plot_latency_chart(report: Dict[str, Any], chart_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    modes = ["concise", "medium", "detailed"]
    by_mode = report["by_mode"]

    qg = [by_mode[m]["quality_ms"]["p50"] for m in modes]
    ocr = [by_mode[m]["ocr_ms"]["p50"] for m in modes]
    vlm = [by_mode[m]["caption_ms"]["p50"] for m in modes]
    tts = [by_mode[m]["tts_ms"]["p50"] for m in modes]

    x = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    b1 = np.array(qg)
    b2 = b1 + np.array(ocr)
    b3 = b2 + np.array(vlm)

    ax.bar(x, qg, label="QualityGate (Đạt)", color="#64748b")
    ax.bar(x, ocr, bottom=b1, label="OCR + XY-Cut (Sang)", color="#0ea5e9")
    ax.bar(x, vlm, bottom=b2, label="Grounded VLM (Bản)", color="#2563eb")
    ax.bar(x, tts, bottom=b3, label="Multi-Level TTS (Sang)", color="#10b981")

    ax.set_xticks(x)
    ax.set_xticklabels(["Concise (≤38w)", "Medium (≤90w)", "Detailed (≤220w)"])
    ax.set_ylabel("Median Latency p50 (ms)")
    ax.set_title(f"End-to-End Pipeline Latency Breakdown ({report['plugin_mode'].upper()} mode)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark End-to-End Pipeline Latency (Tài)")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--real", action="store_true", help="Enable USE_REAL_PLUGINS=true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_latency_benchmark(
        runs=args.runs,
        use_real_plugins=True if args.real else None,
        output_dir=args.output_dir,
    )
    med = report["by_mode"]["medium"]["total_e2e_ms"]
    print(
        f"[benchmark_e2e] mode={report['plugin_mode']} | "
        f"medium p50={med['p50']} ms, p95={med['p95']} ms -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
