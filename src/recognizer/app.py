"""FastAPI app for the recognizer service.

``create_app`` builds everything from env/artifact by default, but accepts an
injected recognizer and frame source so tests run without a camera or model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI

from common.artifact import load_artifact
from common.config import Config, load_config
from common.embedder import InsightFaceEmbedder
from common.frames import FrameSource, WebcamFrameSource
from recognizer.capture_loop import CaptureLoop
from recognizer.core import Recognizer
from recognizer.describe_trigger import DescribeTrigger
from recognizer.vlm_client import VLMClient


def create_app(recognizer: Optional[Recognizer] = None,
               frame_source: Optional[FrameSource] = None,
               config: Optional[Config] = None,
               start_loop: bool = True) -> FastAPI:
    config = config or load_config()

    from common import telemetry
    telemetry.configure("recognizer", config.web_ingest_url, config.telemetry_enabled)

    if recognizer is None:
        npz = Path(config.models_dir) / f"{config.artifact_version}.npz"
        if not npz.exists():
            raise SystemExit(
                f"[!] No enrolled artifact at {npz}.\n"
                f"    Run `make enroll` (from images in ./workspace/enroll) or "
                f"`make enroll-webcam` to create it before serving."
            )
        artifact = load_artifact(config.models_dir, config.artifact_version)
        embedder = InsightFaceEmbedder(model_name=config.model_name,
                                       det_size=config.det_size,
                                       root=config.models_dir)
        recognizer = Recognizer(embedder, artifact.reference, artifact.threshold)

    app = FastAPI(title="recognize-me recognizer")
    app.state.recognizer = recognizer
    app.state.loop = None

    if start_loop:
        source = frame_source or WebcamFrameSource(index=config.camera_index)
        trigger = None
        if config.vlm_enabled:
            trigger = DescribeTrigger(
                client=VLMClient(config.vlm_url),
                on_result=recognizer.set_description,
                interval=config.describe_interval,
            )
        loop = CaptureLoop(recognizer, source, fps=config.fps, trigger=trigger,
                           reconnect=True)
        app.state.loop = loop

        @app.on_event("startup")
        def _startup() -> None:
            loop.start()

        @app.on_event("shutdown")
        def _shutdown() -> None:
            loop.stop()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict:
        return app.state.recognizer.status()

    @app.get("/predict")
    def predict_endpoint() -> dict:
        """Latest prediction from the live loop (computed continuously)."""
        return app.state.recognizer.status()

    @app.get("/description")
    def description() -> dict:
        """Latest VLM description (event-driven; None until the first 'me' detection)."""
        return {"description": app.state.recognizer.description}

    @app.get("/metrics")
    def metrics() -> dict:
        return app.state.recognizer.metrics()

    return app


# uvicorn entrypoint: `uvicorn recognizer.app:app`
def _default_app() -> FastAPI:  # pragma: no cover - only used by the server process
    return create_app()
