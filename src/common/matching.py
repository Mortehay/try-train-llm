"""Distance + decision logic for "is this me?".

Embeddings are assumed L2-normalized, so cosine distance is ``1 - dot``. A probe
matches the reference when its *minimum* distance to any enrolled embedding is at
or below the threshold (min is more robust to pose/lighting than distance-to-mean).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance for (near-)unit vectors, clamped to [0, 2]."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    # Normalize defensively in case inputs are not exactly unit length.
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.clip(1.0 - float(np.dot(a, b)), 0.0, 2.0))


@dataclass
class Prediction:
    is_me: bool
    distance: float
    confidence: float
    has_face: bool


class Reference:
    """The enrolled identity: a set of reference embeddings."""

    def __init__(self, embeddings: np.ndarray):
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2-D array (n_samples, dim)")
        self.embeddings = embeddings

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def min_distance(self, emb: np.ndarray) -> float:
        return min(cosine_distance(emb, ref) for ref in self.embeddings)

    def extend(self, embeddings: np.ndarray) -> None:
        """Append reference embeddings in place (Tier-A gallery augmentation)."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embeddings.shape[1]:
            raise ValueError("embeddings must be 2-D matching the reference dim")
        self.embeddings = np.vstack([self.embeddings, embeddings])


def predict(emb, reference: Reference, threshold: float) -> Prediction:
    """Decide me/not-me for a probe embedding (or ``None`` for no face)."""
    if emb is None:
        return Prediction(is_me=False, distance=1.0, confidence=0.0, has_face=False)
    distance = reference.min_distance(emb)
    return Prediction(
        is_me=distance <= threshold,
        distance=distance,
        confidence=round(1.0 - distance, 4),  # cosine similarity
        has_face=True,
    )
