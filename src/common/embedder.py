"""Face embedders.

An embedder turns a frame into a single L2-normalized face embedding (the largest
detected face) or ``None`` when no face is found. The interface is intentionally
tiny so a fake can stand in during tests and the InsightFace model only loads in
production.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Return the normalized embedding of the largest face, or None."""
        ...


class InsightFaceEmbedder:
    """InsightFace (ONNX Runtime, CPU) embedder. Model loads lazily on first use."""

    def __init__(self, model_name: str = "buffalo_l", det_size: int = 640,
                 root: Optional[str] = None):
        self.model_name = model_name
        self.det_size = det_size
        self.root = root
        self._app = None

    def _ensure_loaded(self):
        if self._app is None:
            from insightface.app import FaceAnalysis  # lazy heavy import

            kwargs = {"name": self.model_name, "providers": ["CPUExecutionProvider"]}
            if self.root:
                kwargs["root"] = self.root
            app = FaceAnalysis(**kwargs)
            app.prepare(ctx_id=-1, det_size=(self.det_size, self.det_size))
            self._app = app
        return self._app

    def embed(self, frame: np.ndarray) -> Optional[np.ndarray]:
        app = self._ensure_loaded()
        faces = app.get(frame)
        if not faces:
            return None
        # Largest face by bounding-box area.
        largest = max(faces, key=lambda f: _bbox_area(f.bbox))
        emb = np.asarray(largest.normed_embedding, dtype=np.float32)
        return emb


def _bbox_area(bbox) -> float:
    x1, y1, x2, y2 = bbox
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))
