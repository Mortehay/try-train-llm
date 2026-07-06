"""Online-learning sample collector (auto-capture, manual-commit) + persistence.

Captures high-confidence, novel "me" embeddings from the stream into a pending
tray and confident "not-me" embeddings into a negatives ring. Commit extends the
reference gallery (Tier A), refits the adaptive classifier (Tier B, display-only),
and persists ONLY the learned additions to a separate file so deleting it reverts.
Thread-safe: a lock guards all mutable state (mirrors Recognizer).
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from common.adaptive import AdaptiveModel, fit_adaptive
from common.matching import Reference, cosine_distance


@dataclass
class PendingSample:
    id: str
    emb: np.ndarray
    thumb: str
    confidence: float
    novelty: float


class SampleCollector:
    def __init__(self, reference: Reference, *, gallery_threshold: float = 0.25,
                 novelty_threshold: float = 0.10, negative_threshold: float = 0.6,
                 pending_cap: int = 50, negatives_cap: int = 200,
                 learned_path: Optional[str] = None, learned_embeddings=None,
                 model: Optional[AdaptiveModel] = None):
        """Initialize the sample collector.

        Args:
            learned_embeddings: List of previously-committed additions, used for committed
                count and persistence. The CALLER must have already merged these into the
                `reference` (via reference.extend) before constructing the collector, so
                `reference` reflects base + learned embeddings consistently.
        """
        self.reference = reference
        self.gallery_threshold = gallery_threshold
        self.novelty_threshold = novelty_threshold
        self.negative_threshold = negative_threshold
        self.pending_cap = pending_cap
        self.learned_path = learned_path
        self._learned = [np.asarray(e, dtype=np.float32)
                         for e in (learned_embeddings or [])]
        self._model = model
        self._pending: "OrderedDict[str, PendingSample]" = OrderedDict()
        self._negatives = deque(maxlen=negatives_cap)
        self._counter = 0
        self._lock = threading.Lock()

    def _novelty(self, emb: np.ndarray) -> float:
        dists = [self.reference.min_distance(emb)]
        dists.extend(cosine_distance(emb, ps.emb) for ps in self._pending.values())
        return float(min(dists))

    def consider(self, pred, emb, thumb: str) -> bool:
        if emb is None or not pred.has_face:
            return False
        emb = np.asarray(emb, dtype=np.float32)
        with self._lock:
            if pred.is_me and pred.distance <= self.gallery_threshold:
                novelty = self._novelty(emb)
                if novelty >= self.novelty_threshold:
                    self._counter += 1
                    sid = f"s{self._counter}"
                    self._pending[sid] = PendingSample(
                        sid, emb, thumb, float(pred.confidence), round(novelty, 4))
                    while len(self._pending) > self.pending_cap:
                        self._pending.popitem(last=False)  # drop oldest
                    return True
                return False
            if (not pred.is_me) and pred.distance >= self.negative_threshold:
                self._negatives.append(emb)
            return False

    def pending(self) -> list:
        with self._lock:
            return list(self._pending.values())

    def discard(self, ids) -> None:
        with self._lock:
            for i in ids:
                self._pending.pop(i, None)

    def discard_all(self) -> None:
        with self._lock:
            self._pending.clear()

    def commit(self, accept_ids) -> None:
        with self._lock:
            accepted = [self._pending.pop(i) for i in accept_ids if i in self._pending]
            for ps in accepted:
                self._learned.append(ps.emb)
            if accepted:
                self.reference.extend(np.stack([ps.emb for ps in accepted]))
                self._refit_locked()
                self._persist_locked()

    def _refit_locked(self) -> None:
        positives = self.reference.embeddings
        negatives = (np.stack(list(self._negatives)) if self._negatives
                     else np.zeros((0, positives.shape[1]), np.float32))
        self._model = fit_adaptive(positives, negatives)

    def _persist_locked(self) -> None:
        if self.learned_path is None:
            return
        embs = (np.stack(self._learned) if self._learned
                else np.zeros((0, self.reference.dim), np.float32))
        save_learned(self.learned_path, embs, self._model)

    def snapshot(self, studying: bool = False, learn_enabled: bool = True) -> dict:
        with self._lock:
            pending = [{"id": ps.id, "thumb": ps.thumb, "confidence": ps.confidence,
                        "novelty": ps.novelty} for ps in self._pending.values()]
            metric = float(self._model.metric) if self._model is not None else 0.0
            learned = {
                "gallery_size": int(self.reference.embeddings.shape[0]),
                "committed": len(self._learned),
                "metric": metric,
                "has_learned_file": bool(self.learned_path
                                         and os.path.exists(self.learned_path)),
            }
            return {"learn_enabled": bool(learn_enabled), "studying": bool(studying),
                    "pending": pending, "negatives": len(self._negatives),
                    "learned": learned}


def save_learned(path: str, embeddings: np.ndarray, model: Optional[AdaptiveModel]) -> None:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    np.savez(
        path,
        embeddings=embeddings,
        centroid=(model.centroid if model is not None else np.zeros(0, np.float32)),
        threshold=np.float32(model.threshold if model is not None else 0.0),
        metric=np.float32(model.metric if model is not None else 0.0),
    )


def load_learned(path: str):
    """Return (embeddings, AdaptiveModel|None). Missing/corrupt -> (empty, None)."""
    if not path or not os.path.exists(path):
        return np.zeros((0, 0), np.float32), None
    try:
        with np.load(path) as d:
            embs = np.asarray(d["embeddings"], dtype=np.float32)
            model = AdaptiveModel(
                centroid=np.asarray(d["centroid"], np.float32),
                threshold=float(d["threshold"]), metric=float(d["metric"]),
                n_pos=int(embs.shape[0]), n_neg=0)
        return embs, model
    except Exception:
        return np.zeros((0, 0), np.float32), None
