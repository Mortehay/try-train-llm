"""Eval logic (pure, no I/O).

Uses the held-out "me" embeddings stored in the artifact to measure the
**false-reject rate** (FRR) at candidate thresholds and recommend one.

A held-out probe is *false-rejected* when its minimum cosine distance to the
enrolled references exceeds the threshold (i.e. genuine "me" scored as not-me).
Because enrollment stored no "not-me" data, this measures recall only — it says
nothing about false-accepts. The recommender therefore also caps the threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from common.matching import Reference


def holdout_min_distances(reference: Reference, holdout: np.ndarray) -> np.ndarray:
    holdout = np.asarray(holdout, dtype=np.float32)
    if holdout.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    return np.array([reference.min_distance(h) for h in holdout], dtype=np.float32)


def frr_at(distances: np.ndarray, threshold: float) -> float:
    """Fraction of held-out probes rejected at ``threshold``."""
    if len(distances) == 0:
        return 0.0
    return float(np.mean(np.asarray(distances) > threshold))


def frr_table(distances: np.ndarray,
              thresholds: Sequence[float]) -> List[Tuple[float, float]]:
    return [(float(t), frr_at(distances, t)) for t in thresholds]


def default_thresholds() -> List[float]:
    return [round(0.20 + 0.05 * i, 2) for i in range(9)]  # 0.20 .. 0.60


@dataclass
class Recommendation:
    threshold: float
    frr_at_threshold: float
    max_holdout_distance: float
    capped: bool


def recommend_threshold(distances: np.ndarray, margin: float = 0.02,
                        max_cap: float = 0.55, min_floor: float = 0.20) -> Recommendation:
    """Smallest threshold that accepts every held-out probe, plus a margin,
    clamped to ``[min_floor, max_cap]``. Capping can leave residual FRR > 0 — a
    deliberate guard against an over-loose threshold given no false-accept data.
    """
    if len(distances) == 0:
        return Recommendation(threshold=min_floor, frr_at_threshold=0.0,
                              max_holdout_distance=0.0, capped=False)
    max_d = float(np.max(distances))
    raw = max_d + margin
    clamped = min(max(raw, min_floor), max_cap)
    return Recommendation(
        threshold=round(clamped, 4),
        frr_at_threshold=frr_at(distances, clamped),
        max_holdout_distance=round(max_d, 4),
        capped=clamped < raw,
    )
