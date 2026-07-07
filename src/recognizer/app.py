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
from common.frames import FrameSource, create_frame_source
from common.object_detector import YoloObjectDetector
from recognizer.capture_loop import CaptureLoop
from recognizer.core import Recognizer
from recognizer.describe_trigger import DescribeTrigger
from recognizer.learning import SampleCollector, load_learned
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

    learned_path = str(Path(config.models_dir) / f"{config.artifact_version}.learned.npz")
    learned_embs, learned_model = load_learned(learned_path)
    if learned_embs.size and learned_embs.shape[1] == recognizer.reference.dim:
        recognizer.reference.extend(learned_embs)
        pre_learned = [e for e in learned_embs]
    else:
        learned_model = None
        pre_learned = None
    collector = SampleCollector(
        recognizer.reference,
        gallery_threshold=config.learn_gallery_threshold,
        novelty_threshold=config.learn_novelty_threshold,
        negative_threshold=config.learn_negative_threshold,
        learned_path=learned_path,
        learned_embeddings=pre_learned,
        model=learned_model,
    )
    app.state.collector = collector

    # The loop is always built (so /control and /status can report its flags); the
    # background thread only starts when start_loop is set. Initial flags come from
    # config so `make serve` auto-starts and the dashboard can start OFF.
    if frame_source is not None:
        source = frame_source
    elif config.camera_url:
        source = create_frame_source(
            "http", url=config.camera_url, http_mode=config.camera_http_mode,
            tls_verify=config.camera_tls_verify,
            tls_ca=config.camera_tls_ca or None,
            auth=config.camera_auth or None)
    else:
        source = create_frame_source("webcam", camera_index=config.camera_index)
    trigger = None
    if config.vlm_enabled:
        trigger = DescribeTrigger(
            client=VLMClient(config.vlm_url),
            on_result=recognizer.set_description,
            interval=config.describe_interval,
        )
    detector = YoloObjectDetector(Path(config.models_dir) / "yolov8n.onnx")
    loop = CaptureLoop(recognizer, source, fps=config.fps, trigger=trigger,
                       reconnect=True,
                       capture_enabled=config.capture_autostart,
                       recognize_enabled=config.recognize_autostart,
                       detector=detector,
                       detect_enabled=config.detect_autostart,
                       learn_enabled=config.learn_autostart,
                       collector=collector)
    app.state.loop = loop

    if start_loop:
        @app.on_event("startup")
        def _startup() -> None:
            loop.start()

        @app.on_event("shutdown")
        def _shutdown() -> None:
            loop.stop()

    def _control_state() -> dict:
        lp = app.state.loop
        if lp is None:
            return {"capture": False, "recognize": False, "detect": False,
                    "learn": False}
        return {"capture": lp.capture_enabled, "recognize": lp.recognize_enabled,
                "detect": lp.detect_enabled, "learn": lp.learn_enabled}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict:
        return {**app.state.recognizer.status(), **_control_state()}

    @app.post("/control")
    def control(patch: dict) -> dict:
        lp = app.state.loop
        if lp is not None:
            if "capture" in patch:
                lp.capture_enabled = bool(patch["capture"])
            if "recognize" in patch:
                lp.recognize_enabled = bool(patch["recognize"])
            if "detect" in patch:
                lp.detect_enabled = bool(patch["detect"])
            if "learn" in patch:
                lp.learn_enabled = bool(patch["learn"])
        return _control_state()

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

    @app.post("/learn/commit")
    def learn_commit(body: dict) -> dict:
        collector.commit(list(body.get("accept", [])))
        return collector.snapshot(learn_enabled=app.state.loop.learn_enabled)

    @app.post("/learn/discard")
    def learn_discard(body: dict) -> dict:
        ids = body.get("ids")
        if ids is None:
            collector.discard_all()
        else:
            collector.discard(list(ids))
        return collector.snapshot(learn_enabled=app.state.loop.learn_enabled)

    return app


# uvicorn entrypoint: `uvicorn recognizer.app:app`
def _default_app() -> FastAPI:  # pragma: no cover - only used by the server process
    return create_app()
