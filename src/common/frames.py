"""Frame sources.

A frame source yields BGR uint8 ``numpy`` arrays shaped ``(H, W, 3)`` — the same
layout OpenCV produces. Keeping this behind a small interface is what lets the
enroll job and the recognizer run against a live webcam in production and against
in-memory arrays or image files in tests (no camera required).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List

import numpy as np


class FrameSource:
    """Base interface: iterate to get frames, ``close`` to release resources."""

    def __iter__(self) -> Iterator[np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - default no-op
        pass


class ArrayFrameSource(FrameSource):
    """In-memory frames. Used by tests and by callers that already hold images."""

    def __init__(self, frames: Iterable[np.ndarray]):
        self._frames: List[np.ndarray] = list(frames)

    def __iter__(self) -> Iterator[np.ndarray]:
        yield from self._frames


class FileFrameSource(FrameSource):
    """Decode image files from a directory (lazy OpenCV import)."""

    _EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2  # lazy: keep tests free of the OpenCV dependency

        for path in sorted(self.directory.iterdir()):
            if path.suffix.lower() not in self._EXTS:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                yield img


class WebcamFrameSource(FrameSource):
    """Live capture via V4L2 (lazy OpenCV import). Infinite unless ``max_frames``."""

    def __init__(self, index: int = 0, max_frames: int | None = None):
        self.index = index
        self.max_frames = max_frames
        self._cap = None

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2

        self._cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.index}")
        count = 0
        while self.max_frames is None or count < self.max_frames:
            ok, frame = self._cap.read()
            if not ok:
                break
            count += 1
            yield frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
