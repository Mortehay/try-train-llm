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

    # Serving
    host: str = os.environ.get("HOST", "0.0.0.0")
    port: int = _int("PORT", 8950)


def load_config() -> Config:
    return Config()
