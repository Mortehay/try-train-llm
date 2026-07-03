"""FastAPI app for the SmolVLM describe service.

``create_app`` builds the real describer by default; tests inject a fake so no
model download or torch is needed. ``/describe`` accepts a JPEG upload.

The model loads on a background thread so the service binds its port immediately
(no connection-refused window) and reports readiness; ``/describe`` returns 503
until the model is loaded.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile

from vlm.describer import Describer, SmolVLMDescriber


def _configure_telemetry() -> None:
    from common import telemetry
    from common.config import load_config

    cfg = load_config()
    telemetry.configure("vlm", cfg.web_ingest_url, cfg.telemetry_enabled)


def create_app(describer: Optional[Describer] = None) -> FastAPI:
    describer = describer or SmolVLMDescriber()

    app = FastAPI(title="recognize-me vlm")
    _configure_telemetry()
    app.state.describer = describer

    # A real describer must load its model before it can serve; a fake is ready
    # immediately. Loading happens off-thread so the port binds right away.
    ensure = getattr(describer, "_ensure_loaded", None)
    app.state.model_ready = not callable(ensure)
    app.state.load_error = None

    if callable(ensure):
        @app.on_event("startup")
        def _warmup() -> None:
            def _load() -> None:
                try:
                    ensure()
                    app.state.model_ready = True
                    logging.getLogger("vlm").info("[*] SmolVLM loaded and ready.")
                except Exception as exc:  # keep serving 503 + surface in logs
                    app.state.load_error = str(exc)
                    logging.getLogger("vlm").warning(f"[!] model load failed: {exc}")

            threading.Thread(target=_load, name="vlm-warmup", daemon=True).start()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "model_ready": app.state.model_ready,
                "load_error": app.state.load_error}

    @app.post("/describe")
    async def describe(file: UploadFile) -> dict:
        import cv2

        if not app.state.model_ready:
            detail = app.state.load_error or "model still loading"
            raise HTTPException(status_code=503, detail=detail)

        data = await file.read()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="could not decode image")
        return {"description": app.state.describer.describe(frame)}

    return app


def _default_app():  # pragma: no cover - used by the server process
    return create_app()
