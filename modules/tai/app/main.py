"""FastAPI Orchestrator & Accessible Web Demo Backend for Track D (Tài).

Run locally:
    # Mock mode (default, zero GPU needed):
    uvicorn modules.tai.app.main:app --host 127.0.0.1 --port 8000 --reload

    # Real plugins mode (after merging Dat, Ban, Sang):
    USE_REAL_PLUGINS=true uvicorn modules.tai.app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from modules.tai.app.gemini_vision import load_env_gemini_key
from modules.tai.app.registry import PipelineCancelledError, PluginRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "Dataset"

_CURATED_SAMPLE_SPECS = [
    {
        "id": "hai_ba_trung",
        "folder": "Hai Ba Trung",
        "title": "Hai Bà Trưng",
        "subtitle": "Tập 6 · Năm 40 SCN",
        "category": "Sách tranh",
        "page_context": "Lịch sử Việt Nam bằng tranh, Tập 6: Hai Bà Trưng — Cuộc khởi nghĩa năm 40 sau Công nguyên tại Mê Linh.",
    },
    {
        "id": "ly_thuong_kiet",
        "folder": "Ly Thuong Kiet",
        "title": "Lý Thường Kiệt",
        "subtitle": "Như Nguyệt · 1077",
        "category": "Sách tranh",
        "page_context": "Lịch sử Việt Nam bằng tranh: Lý Thường Kiệt lãnh đạo cuộc kháng chiến chống Tống trên phòng tuyến sông Như Nguyệt năm 1077.",
    },
    {
        "id": "ba_trieu",
        "folder": "Nhuy Kieu Tuong Quan Ba Trieu",
        "title": "Bà Triệu",
        "subtitle": "Khởi nghĩa · 248 SCN",
        "category": "Sách tranh",
        "page_context": "Lịch sử Việt Nam bằng tranh: Nhụy Kiều Tướng Quân Bà Triệu khởi nghĩa năm 248 tại núi Nưa, Thanh Hóa.",
    },
    {
        "id": "sgk_ls8",
        "folder": "Lich Su va Dia Li 8",
        "title": "SGK Lịch sử & Địa lí 8",
        "subtitle": "Hình minh họa bài học",
        "category": "SGK lớp 8",
        "page_context": "Sách giáo khoa Lịch sử và Địa lí lớp 8 — hình minh họa tư liệu lịch sử phục vụ học tập.",
    },
]

_PREFERRED_FIGURES = ("figure_page12_0.png", "figure_page14_0.png", "figure_page10_0.png", "figure_page2_0.png")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _resolve_sample_image(folder_name: str) -> Path | None:
    base = DATASET_DIR / folder_name
    if not base.exists():
        return None
    search_dirs = [base / f"{folder_name}_Crop", base]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for pref in _PREFERRED_FIGURES:
            candidate = directory / pref
            if candidate.is_file():
                return candidate
        files = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if files:
            return files[0]
    return None


def _build_sample_catalog() -> tuple[list[dict[str, Any]], dict[str, Path]]:
    samples: list[dict[str, Any]] = []
    paths: dict[str, Path] = {}
    for spec in _CURATED_SAMPLE_SPECS:
        img_path = _resolve_sample_image(spec["folder"])
        if img_path is None:
            continue
        sid = spec["id"]
        paths[sid] = img_path
        samples.append({
            "id": sid,
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "category": spec["category"],
            "page_context": spec["page_context"],
            "image_url": f"/api/samples/{sid}/image?v=2",
        })
    return samples, paths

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


def _clean_stream_preview(raw: str) -> str:
    """Lightly strip raw markdown stars while streaming tokens to keep live preview tidy."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", raw or "")
    text = text.replace("```", "").strip()
    return text


class _JobStore:
    """Thread-safe in-memory async job store immune to Cloudflare Tunnel SSE buffering & 100s timeout."""

    def __init__(self, max_jobs: int = 32, ttl_seconds: float = 1800.0) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._max_jobs = max_jobs
        self._ttl_seconds = ttl_seconds

    def _prune_locked(self, now: float) -> None:
        expired = [
            jid for jid, rec in self._jobs.items()
            if rec["status"] != "running" and (now - rec["updated_at"]) > self._ttl_seconds
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        while len(self._jobs) > self._max_jobs:
            oldest = min(self._jobs.items(), key=lambda kv: kv[1]["created_at"])[0]
            self._jobs.pop(oldest, None)

    def create(self) -> tuple[str, threading.Event]:
        now = time.perf_counter()
        job_id = uuid.uuid4().hex[:12]
        cancel_ev = threading.Event()
        with self._lock:
            self._prune_locked(now)
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "current_step": "quality",
                "created_at": now,
                "updated_at": now,
                "step_started_at": now,
                "finished_at": None,
                "stages": {
                    "quality": {"state": "running", "ms": None},
                    "ocr": {"state": "idle", "ms": None},
                    "vlm": {"state": "idle", "ms": None},
                    "tts": {"state": "idle", "ms": None},
                },
                "ocr_preview": "",
                "ocr_text": "",
                "spatial_hint": "",
                "partial_caption": "",
                "partial_words": 0,
                "result": None,
                "error": None,
                "cancel_event": cancel_ev,
            }
        return job_id, cancel_ev

    def on_stage(self, job_id: str, step: str, state: str, payload: Dict[str, Any]) -> None:
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec["updated_at"] = now
            if step in rec["stages"]:
                rec["stages"][step]["state"] = state
                if "ms" in payload and payload["ms"] is not None:
                    rec["stages"][step]["ms"] = payload["ms"]
            if state == "running":
                rec["current_step"] = step
                rec["step_started_at"] = now
            if step == "ocr" and state == "done":
                rec["ocr_preview"] = str(payload.get("ocr_preview") or "")
                rec["ocr_text"] = str(payload.get("ocr_text") or rec["ocr_preview"])
                rec["spatial_hint"] = str(payload.get("spatial_hint") or "")
            if step == "vlm" and state == "done":
                cap = str(payload.get("caption_preview") or "").strip()
                if cap:
                    rec["partial_caption"] = cap
                    rec["partial_words"] = len(cap.split())

    def on_token(self, job_id: str, text: str) -> None:
        cleaned = _clean_stream_preview(text)
        if not cleaned:
            return
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec["status"] != "running":
                return
            rec["updated_at"] = now
            rec["partial_caption"] = cleaned
            rec["partial_words"] = len(cleaned.split())

    def finish(self, job_id: str, result_dict: Dict[str, Any]) -> None:
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec["status"] = "done"
            rec["updated_at"] = now
            rec["finished_at"] = now
            rec["result"] = result_dict

    def fail(self, job_id: str, detail: str) -> None:
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec["status"] = "error"
            rec["updated_at"] = now
            rec["finished_at"] = now
            rec["error"] = detail

    def mark_cancelled(self, job_id: str) -> None:
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec["status"] = "cancelled"
            rec["updated_at"] = now
            rec["finished_at"] = now

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return False
            rec["cancel_event"].set()
            if rec["status"] == "running":
                rec["status"] = "cancelling"
            rec["updated_at"] = time.perf_counter()
            return True

    def snapshot(self, job_id: str) -> Dict[str, Any] | None:
        now = time.perf_counter()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            end_t = rec["finished_at"] if rec["finished_at"] is not None else now
            return {
                "job_id": rec["job_id"],
                "status": rec["status"],
                "current_step": rec["current_step"],
                "elapsed_ms": round((end_t - rec["created_at"]) * 1000.0, 1),
                "step_elapsed_ms": round(max(0.0, now - rec["step_started_at"]) * 1000.0, 1),
                "stages": {k: dict(v) for k, v in rec["stages"].items()},
                "ocr_preview": rec["ocr_preview"],
                "ocr_text": rec["ocr_text"],
                "spatial_hint": rec["spatial_hint"],
                "partial_caption": rec["partial_caption"],
                "partial_words": rec["partial_words"],
                "result": rec["result"],
                "error": rec["error"],
            }


_job_store = _JobStore()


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
        "adapter_name": reg.adapter_name,
    }


@app.get("/api/samples")
async def list_samples() -> Dict[str, Any]:
    samples, _ = _build_sample_catalog()
    return {"samples": samples}


@app.get("/api/samples/{sample_id}/image")
async def get_sample_image(sample_id: str) -> FileResponse:
    _, paths = _build_sample_catalog()
    img_path = paths.get(sample_id)
    if img_path is None or not img_path.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(str(img_path), headers={"Cache-Control": "no-store"})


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


@app.post("/api/describe-stream")
async def describe_image_stream(
    file: UploadFile = File(...),
    mode: str = Form("medium"),
    speech_rate: float = Form(1.0),
    lang: str = Form("vi"),
    page_context: str = Form(""),
    bypass_quality_gate: bool = Form(False),
) -> StreamingResponse:
    """Server-Sent Events endpoint emitting real-time 4-stage pipeline telemetry + final JSON result."""
    if mode not in {"concise", "medium", "detailed"}:
        raise HTTPException(status_code=400, detail="mode must be one of: concise, medium, detailed")
    if not (0.5 <= speech_rate <= 2.0):
        raise HTTPException(status_code=400, detail="speech_rate must be between 0.5 and 2.0")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    reg = get_registry()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Dict[str, Any]] | None] = asyncio.Queue()

    def _on_stage(step: str, status: str, payload: Dict[str, Any]) -> None:
        event_data = {"step": step, "state": status, **payload}
        loop.call_soon_threadsafe(queue.put_nowait, ("stage", event_data))

    def _worker() -> None:
        try:
            result = reg.run_pipeline(
                image_bytes=image_bytes,
                mode=mode,
                lang=lang,
                speech_rate=speech_rate,
                page_context=page_context,
                bypass_quality_gate=bypass_quality_gate,
                on_stage=_on_stage,
            )
            loop.call_soon_threadsafe(queue.put_nowait, ("result", result.to_dict()))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": str(exc)}))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def _event_gen() -> AsyncIterator[str]:
        # Initial 2KB SSE comment helps flush proxy buffers on Cloudflare / nginx
        yield ":" + (" " * 2048) + "\n\n"
        fut = loop.run_in_executor(None, _worker)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, ev_data = item
                yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
        finally:
            if not fut.done():
                pass

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/jobs")
async def create_describe_job(
    file: UploadFile = File(...),
    mode: str = Form("medium"),
    speech_rate: float = Form(1.0),
    lang: str = Form("vi"),
    page_context: str = Form(""),
    bypass_quality_gate: bool = Form(False),
) -> JSONResponse:
    """Start an asynchronous 4-stage pipeline job (immune to Cloudflare SSE buffering & 100s timeout)."""
    if mode not in {"concise", "medium", "detailed"}:
        raise HTTPException(status_code=400, detail="mode must be one of: concise, medium, detailed")
    if not (0.5 <= speech_rate <= 2.0):
        raise HTTPException(status_code=400, detail="speech_rate must be between 0.5 and 2.0")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    reg = get_registry()
    job_id, cancel_ev = _job_store.create()

    def _run_job() -> None:
        try:
            result = reg.run_pipeline(
                image_bytes=image_bytes,
                mode=mode,
                lang=lang,
                speech_rate=speech_rate,
                page_context=page_context,
                bypass_quality_gate=bypass_quality_gate,
                on_stage=lambda step, st, payload: _job_store.on_stage(job_id, step, st, payload),
                on_token=lambda txt: _job_store.on_token(job_id, txt),
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                _job_store.mark_cancelled(job_id)
            else:
                _job_store.finish(job_id, result.to_dict())
        except PipelineCancelledError:
            _job_store.mark_cancelled(job_id)
        except Exception as exc:
            if cancel_ev.is_set():
                _job_store.mark_cancelled(job_id)
            else:
                _job_store.fail(job_id, str(exc))

    threading.Thread(target=_run_job, daemon=True).start()
    return JSONResponse(
        content={"job_id": job_id, "status": "running"},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}")
async def get_describe_job(job_id: str) -> JSONResponse:
    snap = _job_store.snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return JSONResponse(content=snap, headers={"Cache-Control": "no-store"})


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_describe_job(job_id: str) -> JSONResponse:
    ok = _job_store.request_cancel(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return JSONResponse(
        content={"job_id": job_id, "status": "cancelling"},
        headers={"Cache-Control": "no-store"},
    )
