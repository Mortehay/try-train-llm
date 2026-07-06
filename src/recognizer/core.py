"""Recognizer engine.

Holds the loaded reference + embedder and turns a frame into a prediction while
tracking simple counters. Deliberately free of FastAPI and threading so it can be
driven synchronously in tests (``process_frame``) and by the capture loop in prod.
"""
from __future__ import annotations

import threading
from dataclasses import asdict
from typing import Optional

import numpy as np

from common.embedder import Embedder
from common.matching import Prediction, Reference, predict


class Recognizer:
    def __init__(self, embedder: Embedder, reference: Reference, threshold: float):
        self.embedder = embedder
        self.reference = reference
        self.threshold = threshold
        self._lock = threading.Lock()
        self._latest: Optional[Prediction] = None
        self._description: Optional[str] = None
        self.frames_processed = 0
        self.me_detections = 0
        self.no_face_frames = 0
        self.describe_count = 0

    def embed_and_predict(self, frame: np.ndarray):
        """Return (Prediction, embedding). The embedding is None when no face."""
        emb = self.embedder.embed(frame)
        pred = predict(emb, self.reference, self.threshold)
        with self._lock:
            self._latest = pred
            self.frames_processed += 1
            if not pred.has_face:
                self.no_face_frames += 1
            elif pred.is_me:
                self.me_detections += 1
        return pred, emb

    def process_frame(self, frame: np.ndarray) -> Prediction:
        pred, _ = self.embed_and_predict(frame)
        return pred

    @property
    def latest(self) -> Optional[Prediction]:
        with self._lock:
            return self._latest

    def set_description(self, text: str) -> None:
        with self._lock:
            self._description = text
            self.describe_count += 1

    @property
    def description(self) -> Optional[str]:
        with self._lock:
            return self._description

    def status(self) -> dict:
        with self._lock:
            pred = self._latest
            description = self._description
        if pred is None:
            return {"ready": False, "message": "no frame processed yet"}
        return {"ready": True, **asdict(pred), "description": description}

    def metrics(self) -> dict:
        with self._lock:
            return {
                "frames_processed": self.frames_processed,
                "me_detections": self.me_detections,
                "no_face_frames": self.no_face_frames,
                "describe_count": self.describe_count,
                "threshold": self.threshold,
            }
