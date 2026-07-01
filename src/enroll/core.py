"""Core enrollment logic (no I/O side effects) so it is unit-testable.

Given frames and an embedder, produce the enrolled embeddings and a held-out set.
The held-out split is deterministic (last ``holdout_fraction`` of face-bearing
frames) so runs are reproducible without any RNG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from common.embedder import Embedder


@dataclass
class EnrollResult:
    embeddings: np.ndarray   # (n_enrolled, dim)
    holdout: np.ndarray      # (n_holdout, dim)
    n_frames: int            # total frames seen
    n_faces: int             # frames with a detected face


def run_enroll(frames: Iterable[np.ndarray], embedder: Embedder,
               holdout_fraction: float = 0.2) -> EnrollResult:
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in [0, 1)")

    vectors: List[np.ndarray] = []
    n_frames = 0
    for frame in frames:
        n_frames += 1
        emb = embedder.embed(frame)
        if emb is not None:
            vectors.append(np.asarray(emb, dtype=np.float32))

    n_faces = len(vectors)
    if n_faces == 0:
        raise ValueError("No faces detected in any enrollment frame")

    n_holdout = int(round(n_faces * holdout_fraction))
    # Never hold out everything; always keep at least one enrolled embedding.
    n_holdout = min(n_holdout, n_faces - 1)

    stack = np.stack(vectors)
    if n_holdout > 0:
        enrolled = stack[:-n_holdout]
        holdout = stack[-n_holdout:]
    else:
        enrolled = stack
        holdout = np.zeros((0, stack.shape[1]), dtype=np.float32)

    return EnrollResult(embeddings=enrolled, holdout=holdout,
                        n_frames=n_frames, n_faces=n_faces)
