"""FastAPI Orchestrator & Accessible Web Demo Backend for Track D (Tài).

Run locally:
    # Mock mode (default, zero GPU needed):
    uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000 --reload

    # Real plugins mode (after merging Dat, Ban, Sang):
    USE_REAL_PLUGINS=true uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

from modules.tai.app.gemini_vision import load_env_gemini_key
from modules.tai.app.registry import PluginRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Talking Pictures for the Blind — Vietnamese History Assistive API",
    description=(
        "4-Plugin Assistive Pipeline (QualityGate -> OCR/XY-Cut -> Grounded VLM -> Multi-Level TTS) "
        "for Vietnamese Historical Illustrated Books & Textbooks."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class NoCacheStaticFiles(StaticFiles):
    """Avoid stale JS/CSS in the browser while developing."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store"
        return resp


if STATIC_DIR.exists():
    app.mount("/static", NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")

_registry: PluginRegistry | None = None


def get_registry() -> PluginRegistry:
    global _registry
    if _registry is None:
        _registry = PluginRegistry()
    return _registry


def _make_demo_sample_image(sample_id: str) -> bytes:
    """Create crisp synthetic historical textbook figures for 1-click demo testing."""
    if sample_id == "timeline_1945_1954":
        img = Image.new("RGB", (640, 320), color=(248, 246, 238))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 620, 300], outline=(40, 55, 85), width=4)
        draw.line([(80, 175), (560, 175)], fill=(30, 64, 175), width=6)
        draw.ellipse([110, 155, 150, 195], fill=(220, 38, 38), outline=(20, 20, 20), width=3)
        draw.ellipse([480, 155, 520, 195], fill=(22, 163, 74), outline=(20, 20, 20), width=3)
        draw.text((165, 45), "DONG THOI GIAN LICH SU 1945 - 1954", fill=(15, 23, 42))
        draw.text((85, 210), "1945: Cach mang thang Tam", fill=(15, 23, 42))
        draw.text((400, 210), "1954: Dien Bien Phu", fill=(15, 23, 42))
    elif sample_id == "hai_ba_trung_cover":
        img = Image.new("RGB", (440, 460), color=(250, 244, 224))
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, 424, 444], outline=(153, 27, 27), width=5)
        draw.ellipse([90, 120, 350, 380], fill=(254, 226, 226), outline=(153, 27, 27), width=4)
        draw.ellipse([130, 160, 310, 340], outline=(180, 83, 9), width=3)
        draw.text((85, 42), "LICH SU VIET NAM BANG TRANH", fill=(127, 29, 29))
        draw.text((120, 74), "TAP 6: HAI BA TRUNG (40 SCN)", fill=(30, 41, 59))
        draw.text((155, 240), "TRUNG TRAC - TRUNG NHI", fill=(127, 29, 29))
    else:
        raise KeyError(sample_id)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


DEMO_SAMPLES: List[Dict[str, str]] = [
    {
        "id": "hai_ba_trung_cover",
        "title": "Bìa sách: Lịch sử Việt Nam bằng tranh — Tập 6: Hai Bà Trưng",
        "doc_type": "Picture Book",
        "page_context": "Cuộc khởi nghĩa Hai Bà Trưng năm 40 sau Công nguyên tại Mê Linh chống ách đô hộ nhà Đông Hán.",
    },
    {
        "id": "timeline_1945_1954",
        "title": "SGK Lịch sử 9: Dòng thời gian kháng chiến 1945–1954",
        "doc_type": "SGK",
        "page_context": "Tiến trình kháng chiến chống thực dân Pháp từ Cách mạng tháng Tám (1945) đến chiến thắng Điện Biên Phủ (1954).",
    },
]


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(str(index_path), headers={"Cache-Control": "no-store"})


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    reg = get_registry()
    gemini_ready = bool(load_env_gemini_key())
    mode_display = "gemini" if (gemini_ready and reg.active_plugins["caption_vlm"] != "real") else reg.mode_label
    return {
        "status": "ok",
        "plugin_mode": mode_display,
        "gemini_configured": gemini_ready,
        "use_real_plugins_env": reg.use_real_plugins,
        "active_plugins": reg.active_plugins,
    }


@app.get("/api/sample-image/{sample_id}")
async def sample_image(sample_id: str) -> Response:
    try:
        data = _make_demo_sample_image(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown demo sample '{sample_id}'.")
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/demo-samples")
async def list_demo_samples() -> Dict[str, Any]:
    return {"samples": DEMO_SAMPLES}


@app.post("/api/describe")
async def describe_image(
    file: UploadFile = File(...),
    mode: str = Form("medium"),
    speech_rate: float = Form(1.0),
    lang: str = Form("vi"),
    page_context: str = Form(""),
    bypass_quality_gate: bool = Form(False),
    gemini_api_key: str = Form(""),
) -> JSONResponse:
    if mode not in {"concise", "medium", "detailed"}:
        raise HTTPException(status_code=400, detail="mode must be one of: concise, medium, detailed")
    if not (0.5 <= speech_rate <= 2.0):
        raise HTTPException(status_code=400, detail="speech_rate must be between 0.5 and 2.0")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    reg = get_registry()
    try:
        result = reg.run_pipeline(
            image_bytes=image_bytes,
            mode=mode,
            lang=lang,
            speech_rate=speech_rate,
            page_context=page_context,
            bypass_quality_gate=bypass_quality_gate,
            gemini_api_key=gemini_api_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse(content=result.to_dict())


@app.post("/api/describe-sample/{sample_id}")
async def describe_demo_sample(
    sample_id: str,
    mode: str = Form("medium"),
    speech_rate: float = Form(1.0),
    lang: str = Form("vi"),
    gemini_api_key: str = Form(""),
) -> JSONResponse:
    sample_meta = next((s for s in DEMO_SAMPLES if s["id"] == sample_id), None)
    if sample_meta is None:
        raise HTTPException(status_code=404, detail=f"Unknown demo sample '{sample_id}'.")

    image_bytes = _make_demo_sample_image(sample_id)
    reg = get_registry()
    try:
        result = reg.run_pipeline(
            image_bytes=image_bytes,
            mode=mode,
            lang=lang,
            speech_rate=speech_rate,
            page_context=sample_meta["page_context"],
            gemini_api_key=gemini_api_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = result.to_dict()
    payload["sample"] = sample_meta
    return JSONResponse(content=payload)
