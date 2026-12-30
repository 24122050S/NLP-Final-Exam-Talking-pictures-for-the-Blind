"""Plugin Registry & Pipeline Orchestrator for Track D (Tài).

Connects all 4 independent plugins following `shared/interfaces.py`:
  1. QualityGatePlugin  (Đạt  — `modules.dat.quality_gate_plugin`)
  2. OCRSafetyPlugin    (Sang — `modules.sang.ocr_safety_plugin`)
  3. CaptionPlugin      (Bản  — `modules.ban.caption_plugin`)
  4. TTSPlugin          (Sang — `modules.sang.tts_plugin`)

Switch between Mock and Real plugins via environment variable:
    USE_REAL_PLUGINS=false  (default — runs offline with deterministic Mock plugins)
    USE_REAL_PLUGINS=true   (dynamically imports real plugins, with graceful per-plugin fallback)
    BAN_ADAPTER_PATH=...    (optional extracted E2 or E3 adapter directory)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Optional

from modules.tai.app.gemini_vision import (
    describe_with_gemini_vision,
    load_env_gemini_key,
)
from modules.tai.app.mock_plugins import (
    mock_analyze_text_and_safety,
    mock_check_quality,
    mock_format_and_speak,
    mock_predict_caption,
)
from shared.interfaces import (
    CaptionOutput,
    OCRSafetyOutput,
    QualityOutput,
    SpeechOutput,
)

logger = logging.getLogger(__name__)


class PipelineCancelledError(RuntimeError):
    """Raised when an active pipeline run is cancelled via cancel_event."""


@dataclass
class LatencyBreakdown:
    quality_ms: float
    ocr_ms: float
    caption_ms: float
    tts_ms: float
    total_e2e_ms: float


@dataclass
class PipelineResult:
    status: str  # "ok" | "quality_rejected"
    plugin_mode: str  # "mock" | "real" | "hybrid"
    quality: QualityOutput
    ocr: Optional[OCRSafetyOutput]
    caption: Optional[CaptionOutput]
    speech: SpeechOutput
    audio_mime_type: str  # "audio/mpeg" (Edge-TTS) or "audio/wav" (Mock)
    latency: LatencyBreakdown

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "plugin_mode": self.plugin_mode,
            "quality": asdict(self.quality),
            "ocr": asdict(self.ocr) if self.ocr else None,
            "caption": asdict(self.caption) if self.caption else None,
            "speech": asdict(self.speech),
            "audio_mime_type": self.audio_mime_type,
            "latency": asdict(self.latency),
        }


class PluginRegistry:
    """Lazy-loading orchestrator for the 4 assistive pipeline plugins."""

    def __init__(self, use_real_plugins: Optional[bool] = None) -> None:
        if use_real_plugins is None:
            env_val = os.getenv("USE_REAL_PLUGINS", "false").strip().lower()
            use_real_plugins = env_val in {"1", "true", "yes", "on"}
        self.use_real_plugins = use_real_plugins

        self._quality_fn: Callable[..., QualityOutput] = mock_check_quality
        self._ocr_fn: Callable[..., OCRSafetyOutput] = mock_analyze_text_and_safety
        self._caption_fn: Callable[..., CaptionOutput] = mock_predict_caption
        self._tts_fn: Callable[..., SpeechOutput] = mock_format_and_speak

        self.active_plugins: Dict[str, str] = {
            "quality_gate": "mock",
            "ocr_safety": "mock",
            "caption_vlm": "mock",
            "tts": "mock",
        }
        self.adapter_name: Optional[str] = None

        if self.use_real_plugins:
            self._load_real_plugins()

    def _load_real_plugins(self) -> None:
        # 1. QualityGatePlugin (Đạt)
        try:
            from modules.dat import quality_gate_plugin as dat_mod

            if hasattr(dat_mod, "check_quality"):
                self._quality_fn = dat_mod.check_quality
                self.active_plugins["quality_gate"] = "real"
            elif hasattr(dat_mod, "QualityGatePlugin"):
                inst = dat_mod.QualityGatePlugin()
                self._quality_fn = inst.check_quality
                self.active_plugins["quality_gate"] = "real"
        except Exception as exc:
            logger.warning("Falling back to mock QualityGatePlugin: %s", exc)

        # 2. OCRSafetyPlugin (Sang) — disable street-obstacle YOLO by default for historical books
        try:
            from modules.sang import ocr_safety_plugin as sang_ocr

            enable_spatial = os.getenv("ENABLE_SPATIAL_SAFETY", "false").strip().lower() in {
                "1", "true", "yes", "on",
            }
            if hasattr(sang_ocr, "OCRSafetyPlugin"):
                inst = sang_ocr.OCRSafetyPlugin(enable_spatial=enable_spatial)
                self._ocr_fn = inst.analyze_text_and_safety
                self.active_plugins["ocr_safety"] = "real"
            elif hasattr(sang_ocr, "analyze_text_and_safety"):
                self._ocr_fn = sang_ocr.analyze_text_and_safety
                self.active_plugins["ocr_safety"] = "real"
        except Exception as exc:
            logger.warning("Falling back to mock OCRSafetyPlugin: %s", exc)

        # 3. CaptionPlugin (Bản). Never silently substitute a base model for a requested adapter.
        adapter = os.getenv("BAN_ADAPTER_PATH", "").strip()
        options: Dict[str, Any] = {"decoding_preset": "prompt_exempt"}
        if adapter:
            folder = Path(adapter).expanduser()
            config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
            model_id = config["base_model_name_or_path"]
            backbones = {"Qwen/Qwen2.5-VL-3B-Instruct": "qwen25vl", "Qwen/Qwen2-VL-2B-Instruct": "qwen2vl"}
            if model_id not in backbones or not (folder / "adapter_model.safetensors").is_file():
                raise ValueError("BAN_ADAPTER_PATH must point to a complete E2 or E3 adapter")
            self.adapter_name = folder.name
            options.update({"backend": backbones[model_id], "adapter_path": str(folder.resolve())})
        try:
            from modules.ban import caption_plugin as ban_mod

            if hasattr(ban_mod, "CaptionPlugin"):
                inst = ban_mod.CaptionPlugin(**options)
                self._caption_fn = inst.predict_caption
                self.active_plugins["caption_vlm"] = "real"
            elif hasattr(ban_mod, "predict_caption"):
                self._caption_fn = ban_mod.predict_caption
                self.active_plugins["caption_vlm"] = "real"
        except Exception as exc:
            if adapter:
                raise
            logger.warning("Falling back to mock CaptionPlugin: %s", exc)

        # 4. TTSPlugin (Sang)
        try:
            from modules.sang import tts_plugin as sang_tts

            if hasattr(sang_tts, "format_and_speak"):
                self._tts_fn = sang_tts.format_and_speak
                self.active_plugins["tts"] = "real"
        except Exception as exc:
            logger.warning("Falling back to mock TTSPlugin: %s", exc)

    @property
    def mode_label(self) -> str:
        vals = set(self.active_plugins.values())
        if vals == {"real"}:
            return "real"
        if vals == {"mock"}:
            return "mock"
        return "hybrid"

    def _call_tts(
        self,
        caption_out: CaptionOutput,
        ocr_out: Optional[OCRSafetyOutput],
        lang: str,
        speech_rate: float,
        verbosity_mode: str,
    ) -> SpeechOutput:
        """Call TTS plugin while staying backward-compatible with signatures with/without verbosity_mode."""
        sig = inspect.signature(self._tts_fn)
        kwargs: Dict[str, Any] = {
            "caption_out": caption_out,
            "ocr_out": ocr_out,
            "lang": lang,
            "speech_rate": speech_rate,
        }
        if "verbosity_mode" in sig.parameters:
            kwargs["verbosity_mode"] = verbosity_mode
        elif "mode" in sig.parameters:
            kwargs["mode"] = verbosity_mode
        return self._tts_fn(**kwargs)

    def _call_caption(
        self,
        image_bytes: bytes,
        mode: str,
        ocr_context: str,
        page_context: str,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> CaptionOutput:
        """Call Caption plugin while staying backward-compatible with older signatures."""
        sig = inspect.signature(self._caption_fn)
        if self.active_plugins["caption_vlm"] == "real":
            mode = {"concise": "fast", "detailed": "detail"}.get(mode, mode)
        kwargs: Dict[str, Any] = {"image_bytes": image_bytes, "mode": mode}
        if "ocr_context" in sig.parameters:
            kwargs["ocr_context"] = ocr_context
        if "page_context" in sig.parameters:
            kwargs["page_context"] = page_context
        if "on_token" in sig.parameters and on_token is not None:
            kwargs["on_token"] = on_token
        if "cancel_event" in sig.parameters and cancel_event is not None:
            kwargs["cancel_event"] = cancel_event
        return self._caption_fn(**kwargs)

    def run_pipeline(
        self,
        image_bytes: bytes,
        mode: str = "medium",
        lang: str = "vi",
        speech_rate: float = 1.0,
        page_context: str = "",
        bypass_quality_gate: bool = False,
        gemini_api_key: str = "",
        on_stage: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> PipelineResult:
        """Execute full 4-stage pipeline: QualityGate -> OCR -> Grounded VLM -> TTS."""
        def _emit(step: str, status: str, payload: Optional[Dict[str, Any]] = None) -> None:
            if on_stage is not None:
                try:
                    on_stage(step, status, payload or {})
                except Exception:
                    pass

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelledError("Pipeline execution cancelled by user.")

        _check_cancel()
        t_start = time.perf_counter()
        audio_mime = "audio/mpeg" if self.active_plugins["tts"] == "real" else "audio/wav"
        effective_gemini_key = (gemini_api_key or "").strip() or load_env_gemini_key()
        use_gemini = bool(effective_gemini_key) and self.active_plugins["caption_vlm"] != "real"
        effective_mode = "gemini" if use_gemini else self.mode_label

        # Stage 1: Quality Gate
        _emit("quality", "running")
        t_q0 = time.perf_counter()
        quality_out = self._quality_fn(image_bytes)
        quality_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)

        if not quality_out.is_usable and not bypass_quality_gate:
            _emit("quality", "rejected", {"ms": quality_ms})
            # Short-circuit directly to voice warning guidance (ROADMAP Section 1.2)
            warn_caption = CaptionOutput(
                caption=quality_out.guidance_text,
                confidence=1.0,
                is_uncertain=False,
                latency_ms=0.0,
            )
            _emit("tts", "running")
            t_s0 = time.perf_counter()
            speech_out = self._call_tts(
                caption_out=warn_caption,
                ocr_out=None,
                lang=lang,
                speech_rate=speech_rate,
                verbosity_mode="concise",
            )
            tts_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
            _emit("tts", "done", {"ms": tts_ms})
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return PipelineResult(
                status="quality_rejected",
                plugin_mode=effective_mode,
                quality=quality_out,
                ocr=None,
                caption=None,
                speech=speech_out,
                audio_mime_type=audio_mime,
                latency=LatencyBreakdown(
                    quality_ms=quality_ms,
                    ocr_ms=0.0,
                    caption_ms=0.0,
                    tts_ms=tts_ms,
                    total_e2e_ms=total_ms,
                ),
            )

        _emit("quality", "done", {"ms": quality_ms})
        _check_cancel()

        if use_gemini:
            # Real cloud vision OCR + Captioning via Gemini Vision API
            _emit("ocr", "running")
            _emit("vlm", "running")
            ocr_out, caption_out = describe_with_gemini_vision(
                image_bytes=image_bytes,
                api_key=effective_gemini_key,
                mode=mode,
                page_context=page_context,
            )
            _check_cancel()
            ocr_ms = ocr_out.latency_ms
            caption_ms = caption_out.latency_ms
            _emit(
                "ocr",
                "done",
                {
                    "ms": ocr_ms,
                    "ocr_preview": (ocr_out.ocr_text or "")[:180],
                    "ocr_text": ocr_out.ocr_text or "",
                    "spatial_hint": ocr_out.spatial_hint or "",
                },
            )
            _emit("vlm", "done", {"ms": caption_ms, "caption_preview": caption_out.caption or ""})
        else:
            # Stage 2: OCR & Reading Order (XY-Cut)
            _emit("ocr", "running")
            t_o0 = time.perf_counter()
            ocr_out = self._ocr_fn(image_bytes, lang=lang)
            ocr_ms = round((time.perf_counter() - t_o0) * 1000.0, 2)
            _emit(
                "ocr",
                "done",
                {
                    "ms": ocr_ms,
                    "ocr_preview": (ocr_out.ocr_text or "")[:180],
                    "ocr_text": ocr_out.ocr_text or "",
                    "spatial_hint": ocr_out.spatial_hint or "",
                },
            )
            _check_cancel()

            # Stage 3: OCR & Context Grounded VLM Captioning
            _emit("vlm", "running")
            t_c0 = time.perf_counter()
            try:
                caption_out = self._call_caption(
                    image_bytes=image_bytes,
                    mode=mode,
                    ocr_context=ocr_out.ocr_text,
                    page_context=page_context,
                    on_token=on_token,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                if (cancel_event is not None and cancel_event.is_set()) or type(exc).__name__ == "GenerationCancelledError":
                    raise PipelineCancelledError("Pipeline cancelled during VLM generation.") from exc
                raise
            caption_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
            _emit("vlm", "done", {"ms": caption_ms, "caption_preview": caption_out.caption or ""})

        _check_cancel()
        # Stage 4: Assistive Narration Formatter & Edge-TTS
        _emit("tts", "running")
        t_s0 = time.perf_counter()
        speech_out = self._call_tts(
            caption_out=caption_out,
            ocr_out=ocr_out,
            lang=lang,
            speech_rate=speech_rate,
            verbosity_mode=mode,
        )
        tts_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        _emit("tts", "done", {"ms": tts_ms})

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return PipelineResult(
            status="ok",
            plugin_mode=effective_mode,
            quality=quality_out,
            ocr=ocr_out,
            caption=caption_out,
            speech=speech_out,
            audio_mime_type=audio_mime,
            latency=LatencyBreakdown(
                quality_ms=quality_ms,
                ocr_ms=ocr_ms,
                caption_ms=caption_ms,
                tts_ms=tts_ms,
                total_e2e_ms=total_ms,
            ),
        )
