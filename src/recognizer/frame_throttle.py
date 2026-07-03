"""Rate-limit thumbnails and encode them as base64 JPEG for telemetry."""
from __future__ import annotations

import base64
import time
from typing import Callable, Optional

import numpy as np


class FrameThrottle:
    def __init__(self, interval: float, clock: Callable[[], float] = time.monotonic):
        self.interval = interval
        self.clock = clock
        self._last: Optional[float] = None

    def due(self) -> bool:
        now = self.clock()
        if self._last is None or (now - self._last) >= self.interval:
            self._last = now
            return True
        return False


def encode_thumbnail(frame: np.ndarray, width: int = 240) -> str:
    import cv2

    h, w = frame.shape[:2]
    scale = width / float(w)
    small = cv2.resize(frame, (width, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", small)
    if not ok:
        raise RuntimeError("failed to encode thumbnail")
    return base64.b64encode(buf.tobytes()).decode("ascii")
