"""One-Command Reproducibility & Verification Script for Talking Pictures for the Blind.

Designed so instructors / reviewers can verify ALL reported numbers across all 4 tracks
directly from the submitted code, frozen manifest (`data/manifest.jsonl`), human-verified
gold subset (`data/gold_test_subset.jsonl`), and saved prediction files (`outputs/preds_*.json`)
on standard CPU hardware without needing GPU or paid API keys.

Usage:
    # Full CPU verification (~2-3 minutes): 4 track self-tests + E2 TTS + live 6-model recomputation
    python reproduce_metrics.py

    # Fast smoke check (~30 seconds): skips full 236-sample recomputation, runs all track checks
    python reproduce_metrics.py --quick

    # Optional: include GPU BERTScore recomputation (requires CUDA + bert-score)
    python reproduce_metrics.py --with-bertscore
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_cmd(label: str, cmd: List[str]) -> Tuple[str, bool, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    if ok and out_lines:
        summary = next((ln for ln in reversed(out_lines) if ln not in ("}", "]", "{", "[")), out_lines[-1])
    elif err_lines:
        summary = err_lines[-1]
    else:
        summary = "(no output)"
    return label, ok, dt, summary


def verify_unified_ablation(with_bertscore: bool = False) -> Tuple[bool, str]:
    """Recompute 6-model ablation from outputs/preds_*.json and cross-check saved report."""
    from modules.ban.evaluator import run_evaluation

    pred_files = [
        PROJECT_ROOT / "outputs" / "preds_b0_qwen25vl_zeroshot.json",
        PROJECT_ROOT / "outputs" / "preds_b0_tai.json",
        PROJECT_ROOT / "outputs" / "preds_b1_dat.json",
        PROJECT_ROOT / "outputs" / "preds_e1_dat.json",
        PROJECT_ROOT / "outputs" / "preds_e2_ban.json",
        PROJECT_ROOT / "outputs" / "preds_e3_ban.json",
    ]
    missing = [str(p.name) for p in pred_files if not p.exists()]
    if missing:
        return False, f"Missing prediction files: {missing}"

    gold_all = [
        json.loads(l)
        for l in (PROJECT_ROOT / "data" / "gold_test_subset.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gold_ver30 = [r for r in gold_all if r.get("review_status") == "verified"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ver30_path = tmp_p / "gold_verified_30.jsonl"
        ver30_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in gold_ver30) + "\n",
            encoding="utf-8",
        )
        res_full = run_evaluation(
            pred_paths=pred_files,
            manifest_path=PROJECT_ROOT / "data" / "manifest.jsonl",
            gold_manifest_path=ver30_path,
            with_bertscore=with_bertscore,
            out_dir=tmp_p / "repro_reports",
        )

    n_ver = len(gold_ver30)
    print(f"\n=== Live Recomputed 6-Model Ablation (Test N=236 & Verified Gold-{n_ver}) ===")
    print(
        f"{'Experiment':34s} | {'R-L':>6s} | {'B-4':>6s} | {'MET':>6s} | "
        f"{'CIDEr':>6s} | {'EntF1':>6s} | {'OCR-R':>6s} | {f'G{n_ver}-MET':>7s} | {f'G{n_ver}-OCR':>7s}"
    )
    print("-" * 112)
    for exp_name, payload in res_full["experiments"].items():
        m = payload["overall"]
        g = payload.get("slices", {}).get("gold_test", {})
        print(
            f"{exp_name[:34]:34s} | {m['rouge_l']:6.2f} | {m['bleu_4']:6.2f} | {m['meteor']:6.2f} | "
            f"{m['cider']:6.3f} | {m['entity_f1']:6.2f} | {(m.get('ocr_recall') or 0):6.2f} | "
            f"{(g.get('meteor') or 0):7.2f} | {(g.get('ocr_recall') or 0):7.2f}"
        )

    # Cross-check against saved reports/unified_team_ablation.json
    saved_path = PROJECT_ROOT / "reports" / "unified_team_ablation.json"
    if not saved_path.exists():
        return True, "Recomputed all 6 models cleanly (no saved baseline JSON to diff)."

    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    mismatches: List[str] = []
    for exp_name, payload in res_full["experiments"].items():
        if exp_name not in saved["experiments"]:
            mismatches.append(f"Missing {exp_name} in saved JSON")
            continue
        cur_m = payload["overall"]
        sav_m = saved["experiments"][exp_name]["overall"]
        for metric in ("rouge_l", "bleu_4", "meteor", "cider", "entity_f1", "ocr_recall"):
            if abs(float(cur_m.get(metric) or 0) - float(sav_m.get(metric) or 0)) > 0.02:
                mismatches.append(f"{exp_name}.{metric}: got {cur_m.get(metric)} vs saved {sav_m.get(metric)}")

    if mismatches:
        return False, "Mismatches vs saved report: " + "; ".join(mismatches[:5])
    return True, f"Exact match (<=0.02 tol) across all 6 models vs reports/unified_team_ablation.json (Gold verified={len(gold_ver30)})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & reproduce all reported NLP project metrics.")
    parser.add_argument("--quick", action="store_true", help="Skip 236-sample recomputation (fast smoke check).")
    parser.add_argument("--with-bertscore", action="store_true", help="Recompute BERTScore (recommended on GPU).")
    args = parser.parse_args()

    py = sys.executable
    results: List[Tuple[str, bool, float, str]] = []

    # 1. Track A (Dat): manifest 1,629, QualityGate, B1/E1 dry-run + 236-sample parity
    results.append(
        _run_cmd(
            "Track A (Dat) self_test --check-gpu-preds",
            [py, "-X", "utf8", "modules/dat/self_test.py", "--check-gpu-preds"],
        )
    )

    # 2. Track B (Ban): data cleaning, FactualityFilter, CaptionPlugin, evaluator, E2/E3 parity
    results.append(
        _run_cmd(
            "Track B (Ban) self_test --check-gpu-preds",
            [py, "-X", "utf8", "modules/ban/self_test.py", "--check-gpu-preds"],
        )
    )

    # 3. Track C (Sang): offline TTS benchmark on all 236 real E2 predictions + formatter unit rules
    with tempfile.TemporaryDirectory() as tmp:
        results.append(
            _run_cmd(
                "Track C (Sang) E2 TTS benchmark (N=236 offline)",
                [
                    py,
                    "-X",
                    "utf8",
                    "modules/sang/eval_tts_on_e2.py",
                    "--skip-tts-network",
                    "--out-dir",
                    tmp,
                ],
            )
        )

    # 4. Track D (Tai): PluginRegistry, FastAPI Web Demo, B0 mock, judge_eval, E2E benchmark
    results.append(
        _run_cmd(
            "Track D (Tai) self_test (API + Judge + E2E)",
            [py, "-X", "utf8", "modules/tai/self_test.py"],
        )
    )

    # 5. Live 6-Model Ablation Recomputation & Cross-Check
    if not args.quick:
        t0 = time.perf_counter()
        ok, detail = verify_unified_ablation(with_bertscore=args.with_bertscore)
        results.append(("Unified 6-Model Ablation Cross-Check", ok, time.perf_counter() - t0, detail))

    passed = sum(1 for _, ok, _, _ in results if ok)
    total = len(results)
    print(f"\n================ REPRODUCIBILITY SUMMARY: {passed}/{total} PASSED ================")
    for label, ok, dt, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] ({dt:5.1f}s) {label} -> {detail}")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
