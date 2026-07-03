"""Client the recognizer uses to call the vlm 'describe' service over HTTP."""
from __future__ import annotations

import numpy as np


class VLMClient:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def describe(self, frame_bgr: np.ndarray) -> str:
        import cv2
        import httpx

        ok, buf = cv2.imencode(".jpg", frame_bgr)
        if not ok:
            raise RuntimeError("failed to JPEG-encode frame")
        files = {"file": ("frame.jpg", buf.tobytes(), "image/jpeg")}
        resp = httpx.post(self.url, files=files, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("description", "")


class NullVLMClient:
    """Used when the VLM stage is disabled; never calls out."""

    def describe(self, frame_bgr: np.ndarray) -> str:  # pragma: no cover - trivial
        return ""
