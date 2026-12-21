"""Independent Self-Test Suite for Track D (Tài — `modules/tai/self_test.py`).

Verifies all Track D deliverables from TEAM_ROLES.md:
1. Plugin Registry & 4 Mock Plugins (`shared/interfaces.py` contract compliance)
2. QualityGate rejection short-circuit flow (dark/tiny image -> spoken warning)
3. FastAPI Orchestrator endpoints (`/`, `/api/health`, `/api/demo-samples`, `/api/describe`, `/api/describe-sample/...`)
4. B0 Zero-Shot runner (`outputs/preds_b0_tai.json` generation & schema validation)
5. Historical Entity F1 & LLM-as-a-Judge evaluator (`judge_eval.py`)
6. End-to-End Latency Benchmark (`benchmark_e2e.py`)

Run:
    python modules/tai/self_test.py
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

os.environ["DISABLE_GEMINI_VISION"] = "1"
os.environ["USE_REAL_PLUGINS"] = "false"

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.tai.app.registry import PluginRegistry
from modules.tai.benchmark_e2e import run_latency_benchmark
from modules.tai.judge_eval import compute_entity_metrics, evaluate_predictions
from modules.tai.run_b0_zeroshot import _MOCK_FALLBACK_RECORDS, run_b0_experiment
from shared.interfaces import (
    CaptionOutput,
    OCRSafetyOutput,
    QualityOutput,
    SpeechOutput,
)


def _make_clean_png() -> bytes:
    img = Image.new("RGB", (480, 320), color=(248, 245, 236))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 460, 300], outline=(20, 40, 80), width=5)
    draw.line([(40, 160), (440, 160)], fill=(180, 30, 30), width=5)
    draw.text((80, 60), "LICH SU VIET NAM 1945 - 1954", fill=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_bad_dark_tiny_png() -> bytes:
    img = Image.new("RGB", (64, 64), color=(5, 5, 5))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_registry_and_contracts() -> None:
    reg = PluginRegistry(use_real_plugins=False)
    assert reg.mode_label == "mock"

    # 1. Clean image -> full 4-stage pipeline
    res = reg.run_pipeline(
        _make_clean_png(),
        mode="medium",
        lang="vi",
        speech_rate=1.1,
        page_context="Chiến thắng Điện Biên Phủ năm 1954.",
    )
    assert res.status == "ok"
    assert isinstance(res.quality, QualityOutput) and res.quality.is_usable
    assert isinstance(res.ocr, OCRSafetyOutput) and len(res.ocr.ocr_text) > 0
    assert isinstance(res.caption, CaptionOutput) and len(res.caption.caption) > 0
    assert isinstance(res.speech, SpeechOutput) and res.speech.audio_base64
    # Verify WAV base64 decodes cleanly
    audio_raw = base64.b64decode(res.speech.audio_base64)
    assert audio_raw[:4] == b"RIFF"
    assert res.latency.total_e2e_ms > 0

    # 2. Dark + tiny image -> QualityGate short-circuit warning
    bad_res = reg.run_pipeline(_make_bad_dark_tiny_png(), mode="concise")
    assert bad_res.status == "quality_rejected"
    assert not bad_res.quality.is_usable
    assert "low_resolution" in bad_res.quality.issues
    assert "too_dark" in bad_res.quality.issues
    assert bad_res.ocr is None and bad_res.caption is None
    assert len(bad_res.speech.spoken_text) > 0

    # 3. Graceful fallback when USE_REAL_PLUGINS=true on a machine without GPU plugins
    missing = {f"modules.{name}": None for name in ("dat", "ban", "sang")}
    with patch.dict(sys.modules, missing), patch.dict(os.environ, BAN_ADAPTER_PATH=""):
        hybrid_reg = PluginRegistry(use_real_plugins=True)
    assert hybrid_reg.mode_label == "mock"
    hybrid_res = hybrid_reg.run_pipeline(_make_clean_png(), mode="concise")
    assert hybrid_res.status == "ok"
    print("[PASS] 1. PluginRegistry & shared/interfaces.py contracts (OK + QualityGate reject + fallback)")


def test_fastapi_endpoints() -> None:
    try:
        from fastapi.testclient import TestClient
        from modules.tai.app.main import app
    except ImportError as exc:
        print(f"[SKIP] 2. FastAPI TestClient skipped (install fastapi & httpx): {exc}")
        return

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Talking Pictures for the Blind" in r_root.text
    assert 'aria-live="polite"' in r_root.text
    assert client.get("/static/app.js").status_code == 200
    r_img = client.get("/api/sample-image/hai_ba_trung_cover")
    assert r_img.status_code == 200 and r_img.headers["content-type"] == "image/png"
    assert client.get("/api/sample-image/nope").status_code == 404

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_samples = client.get("/api/demo-samples")
    assert r_samples.status_code == 200
    assert len(r_samples.json()["samples"]) >= 2

    r_sample_run = client.post(
        "/api/describe-sample/hai_ba_trung_cover",
        data={"mode": "concise", "speech_rate": "1.2", "lang": "vi"},
    )
    assert r_sample_run.status_code == 200
    body = r_sample_run.json()
    assert body["status"] == "ok"
    assert body["speech"]["audio_base64"]

    r_upload = client.post(
        "/api/describe",
        files={"file": ("figure.png", _make_clean_png(), "image/png")},
        data={"mode": "detailed", "speech_rate": "1.0", "lang": "vi"},
    )
    assert r_upload.status_code == 200
    assert r_upload.json()["latency"]["total_e2e_ms"] > 0

    r_bad = client.post(
        "/api/describe",
        files={"file": ("dark.png", _make_bad_dark_tiny_png(), "image/png")},
        data={"mode": "medium", "speech_rate": "1.0", "lang": "vi"},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["status"] == "quality_rejected"
    print("[PASS] 2. FastAPI Orchestrator & Accessible Web UI endpoints")


def test_b0_and_judge_eval() -> None:
    # Verify Vietnamese Historical Entity extractor directly
    ent = compute_entity_metrics(
        prediction="Hình minh họa cuộc khởi nghĩa Hai Bà Trưng năm 40 tại Mê Linh thế kỉ I.",
        reference="Tranh vẽ Hai Bà Trưng khởi nghĩa năm 40 SCN ở Mê Linh đầu thế kỷ I.",
    )
    assert ent["entity_f1"] >= 80.0, f"Unexpectedly low entity F1: {ent}"
    assert ent["hallucinated_entity_rate"] == 0.0

    # Verify hallucination penalty
    ent_hal = compute_entity_metrics(
        prediction="Hình ảnh về cuộc kháng chiến chống Pháp năm 1954 tại Điện Biên Phủ.",
        reference="Bìa cuốn Hai Bà Trưng năm 40 tại Mê Linh.",
    )
    assert ent_hal["hallucinated_entity_rate"] > 50.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        b0_path = tmp_dir / "preds_b0_tai.json"
        manifest = tmp_dir / "fixture.jsonl"
        manifest.write_text("\n".join(json.dumps(r) for r in _MOCK_FALLBACK_RECORDS), encoding="utf-8")
        preds = run_b0_experiment(
            manifest_path=manifest,
            output_path=b0_path,
            backbone="mock",
            resume=False,
        )
        assert len(preds) >= 4
        required_keys = {
            "sample_id",
            "book",
            "doc_type",
            "prediction",
            "confidence",
            "is_uncertain",
            "latency_ms",
        }
        for item in preds:
            assert required_keys.issubset(item.keys()), f"Missing keys in {item}"

        try:
            evaluate_predictions([b0_path], manifest_path=None, output_dir=tmp_dir)
        except ValueError as exc:
            assert "Missing reference" in str(exc)
        else:
            raise AssertionError("Missing references must not produce self-comparison scores")

        rep = evaluate_predictions(
            pred_files=[b0_path],
            manifest_path=manifest,
            backend="heuristic",
            judge_samples=10,
            output_dir=tmp_dir / "reports",
        )
        assert len(rep["summary"]) == 1
        assert (tmp_dir / "reports" / "tai_judge_eval.json").exists()
        assert (tmp_dir / "reports" / "tai_judge_eval.md").exists()
        assert (tmp_dir / "reports" / "tai_judge_eval.tex").exists()
        assert (tmp_dir / "reports" / "tai_judge_rubric_appendix.md").exists()
    print("[PASS] 3. B0 Zero-Shot runner + Historical Entity F1 & LLM-as-a-Judge evaluator")


def test_e2e_latency_benchmark() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rep = run_latency_benchmark(runs=3, use_real_plugins=False, output_dir=Path(tmp))
        assert set(rep["by_mode"].keys()) == {"concise", "medium", "detailed"}
        assert rep["by_mode"]["medium"]["total_e2e_ms"]["p50"] > 0
        assert (Path(tmp) / "tai_e2e_latency.json").exists()
        assert (Path(tmp) / "tai_e2e_latency.md").exists()
    print("[PASS] 4. End-to-End Pipeline Latency Benchmark")


def main() -> None:
    test_registry_and_contracts()
    test_fastapi_endpoints()
    test_b0_and_judge_eval()
    test_e2e_latency_benchmark()
    print("\nALL TRACK D (TÀI) SELF-TESTS PASSED!")


if __name__ == "__main__":
    main()
