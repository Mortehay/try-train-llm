"""Runtime configuration, sourced from environment variables with sane defaults.

Every setting is overridable via env so the same code runs in a container, in a
test, or on the host without edits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    # Model / matching
    model_name: str = os.environ.get("EMBEDDER_MODEL", "buffalo_l")
    # Cosine-distance match threshold; lower = stricter. Calibrated in Slice 2.
    default_threshold: float = _float("MATCH_THRESHOLD", 0.35)
    det_size: int = _int("DET_SIZE", 640)

    # Artifact / storage
    models_dir: str = os.environ.get("MODELS_DIR", "models")
    artifact_version: str = os.environ.get("ARTIFACT_VERSION", "me-v1")

    # Capture
    camera_index: int = _int("CAMERA_INDEX", 0)
    fps: float = _float("CAPTURE_FPS", 2.0)
    # External HTTP camera (ESP32-CAM). camera_url is the FULL endpoint URL
    # (e.g. https://esp32cam.local/capture or http://192.168.1.50/stream);
    # empty -> local webcam. camera_http_mode says how the response is consumed.
    camera_url: str = os.environ.get("CAMERA_URL", "")
    camera_http_mode: str = os.environ.get("CAMERA_HTTP_MODE", "snapshot")
    camera_tls_verify: bool = _bool("CAMERA_TLS_VERIFY", True)
    camera_tls_ca: str = os.environ.get("CAMERA_TLS_CA", "")
    camera_auth: str = os.environ.get("CAMERA_AUTH", "")

    # Runtime capture/recognition auto-start. The dashboard sets these to 0 so the
    # UI toggles start OFF; `make serve` leaves them on.
    capture_autostart: bool = _bool("CAPTURE_AUTOSTART", True)
    recognize_autostart: bool = _bool("RECOGNIZE_AUTOSTART", True)
    detect_autostart: bool = _bool("DETECT_AUTOSTART", False)
    learn_autostart: bool = _bool("LEARN_AUTOSTART", False)
    learn_gallery_threshold: float = _float("LEARN_GALLERY_THRESHOLD", 0.25)
    learn_novelty_threshold: float = _float("LEARN_NOVELTY_THRESHOLD", 0.10)
    learn_negative_threshold: float = _float("LEARN_NEGATIVE_THRESHOLD", 0.6)

    # Serving
    host: str = os.environ.get("HOST", "0.0.0.0")
    port: int = _int("PORT", 8950)

    # VLM "describe" stage (Slice 3). Event-driven: fires on a "me" detection,
    # at most once per describe_interval seconds, and never blocks the capture loop.
    vlm_enabled: bool = _bool("VLM_ENABLED", False)
    vlm_url: str = os.environ.get("VLM_URL", "http://localhost:8951/describe")
    vlm_port: int = _int("VLM_PORT", 8951)
    describe_interval: float = _float("DESCRIBE_INTERVAL", 10.0)

    # Telemetry / dashboard (Slice: live dashboard)
    telemetry_enabled: bool = _bool("TELEMETRY_ENABLED", False)
    web_ingest_url: str = os.environ.get("WEB_INGEST_URL",
                                         "http://localhost:8960/ingest")
    web_port: int = _int("WEB_PORT", 8960)


def load_config() -> Config:
    return Config()
