"""Versioned model artifacts.

An artifact is the *only* thing that crosses the enroll -> serve seam: enroll
writes it, the recognizer loads it and never trains. Each version is two files:

    models/<version>.npz            embeddings + held-out embeddings (for eval)
    models/<version>.manifest.json  metadata: threshold, counts, model, timestamp
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .matching import Reference


@dataclass
class Artifact:
    version: str
    reference: Reference
    holdout: np.ndarray  # (n, dim) held-out "me" embeddings for eval (may be empty)
    manifest: dict

    @property
    def threshold(self) -> float:
        return float(self.manifest["threshold"])


def _stem(models_dir: str | Path, version: str) -> Path:
    return Path(models_dir) / version


def save_artifact(models_dir: str | Path, version: str, embeddings: np.ndarray,
                  holdout: Optional[np.ndarray], model_name: str, threshold: float,
                  created_at: Optional[str] = None, extra: Optional[dict] = None) -> Path:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    holdout = np.zeros((0, embeddings.shape[1]), dtype=np.float32) if holdout is None \
        else np.asarray(holdout, dtype=np.float32)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    stem = _stem(models_dir, version)

    np.savez(stem.with_suffix(".npz"), embeddings=embeddings, holdout=holdout)

    manifest = {
        "version": version,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "metric": "cosine",
        "embedding_dim": int(embeddings.shape[1]),
        "n_enrolled": int(embeddings.shape[0]),
        "n_holdout": int(holdout.shape[0]),
        "threshold": float(threshold),
    }
    if extra:
        manifest.update(extra)
    stem.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return stem.with_suffix(".npz")


def load_artifact(models_dir: str | Path, version: str) -> Artifact:
    stem = _stem(models_dir, version)
    with np.load(stem.with_suffix(".npz")) as data:
        embeddings = data["embeddings"]
        holdout = data["holdout"]
    manifest = json.loads(stem.with_suffix(".manifest.json").read_text())
    return Artifact(
        version=version,
        reference=Reference(embeddings),
        holdout=np.asarray(holdout, dtype=np.float32),
        manifest=manifest,
    )


def update_threshold(models_dir: str | Path, version: str, threshold: float) -> None:
    """Persist a recalibrated threshold (used by the Slice 2 eval step)."""
    path = _stem(models_dir, version).with_suffix(".manifest.json")
    manifest = json.loads(path.read_text())
    manifest["threshold"] = float(threshold)
    manifest["threshold_calibrated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(manifest, indent=2))
