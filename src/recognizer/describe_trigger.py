"""Debounced, non-blocking trigger for the VLM describe stage.

Fires ``client.describe(frame)`` on a background executor when a frame is
classified as "me", but at most once per ``interval`` seconds and never while a
previous describe is still running. The capture loop calls ``maybe_trigger``
after every prediction; the heavy VLM call happens off-thread so capture keeps
running. ``clock`` and ``executor`` are injectable for deterministic tests.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np

from common.matching import Prediction

_log = logging.getLogger("recognizer")


class DescribeTrigger:
    def __init__(self, client, on_result: Callable[[str], None],
                 interval: float = 10.0,
                 clock: Callable[[], float] = time.monotonic,
                 executor=None):
        self.client = client
        self.on_result = on_result
        self.interval = interval
        self.clock = clock
        self.executor = executor or ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._last: Optional[float] = None
        self._in_flight = False

    def maybe_trigger(self, frame: np.ndarray, pred: Prediction) -> bool:
        if not (pred.has_face and pred.is_me):
            return False
        now = self.clock()
        with self._lock:
            if self._in_flight:
                return False
            if self._last is not None and (now - self._last) < self.interval:
                return False
            self._last = now
            self._in_flight = True
        self.executor.submit(self._run, frame)
        return True

    def _run(self, frame: np.ndarray) -> None:
        try:
            text = self.client.describe(frame)
            if text:
                self.on_result(text)
                _log.info("describe: %s", text)
        except Exception as exc:  # never let a describe failure kill the loop
            _log.warning("describe failed: %s", exc)
        finally:
            with self._lock:
                self._in_flight = False

    def close(self) -> None:
        self.executor.shutdown(wait=False)
