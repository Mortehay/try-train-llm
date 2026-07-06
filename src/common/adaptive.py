"""Tier-B adaptive classifier (display-only).

Fits a positive centroid + a separating cosine-distance threshold from collected
embeddings, and reports a quality metric (fraction of collected samples correctly
classified). Pure and deterministic; never used to decide recognition in v1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.matching import cosine_distance


@dataclass
class AdaptiveModel:
    centroid: np.ndarray  # (dim,) unit vector, or empty when no positives
    threshold: float
    metric: float
    n_pos: int
    n_neg: int


def fit_adaptive(positives: np.ndarray, negatives: np.ndarray) -> AdaptiveModel:
    P = np.asarray(positives, dtype=np.float32)
    N = np.asarray(negatives, dtype=np.float32)
    n_pos = int(P.shape[0]) if P.ndim == 2 else 0
    n_neg = int(N.shape[0]) if N.ndim == 2 else 0
    if n_pos == 0:
        return AdaptiveModel(np.zeros(0, np.float32), 0.0, 0.0, 0, n_neg)
    centroid = P.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    pos_d = np.array([cosine_distance(p, centroid) for p in P], dtype=np.float32)
    if n_neg == 0:
        return AdaptiveModel(centroid, float(pos_d.mean()), 0.0, n_pos, 0)
    neg_d = np.array([cosine_distance(n, centroid) for n in N], dtype=np.float32)
    threshold = float(np.clip((pos_d.mean() + neg_d.mean()) / 2.0, 0.0, 2.0))
    correct = int((pos_d <= threshold).sum() + (neg_d > threshold).sum())
    metric = round(correct / float(n_pos + n_neg), 4)
    return AdaptiveModel(centroid, threshold, metric, n_pos, n_neg)
