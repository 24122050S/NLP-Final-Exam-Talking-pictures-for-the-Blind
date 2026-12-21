"""FastAPI Orchestrator & Accessible Web Demo Backend for Track D (Tài).

Run locally:
    # Mock mode (default, zero GPU needed):
    uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000 --reload

    # Real plugins mode (after merging Dat, Ban, Sang):
    USE_REAL_PLUGINS=true uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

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


@app.post("/api/describe")
async def describe_image(
    file: UploadFile = File(...),
    mode: str = Form("medium"),
    speech_rate: float = Form(1.0),
    lang: str = Form("vi"),
    page_context: str = Form(""),
    bypass_quality_gate: bool = Form(False),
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
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse(content=result.to_dict())
