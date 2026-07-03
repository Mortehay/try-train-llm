"""Background capture loop: pull frames from a source and feed the recognizer.

Runs on a daemon thread so the FastAPI server stays responsive. Throttled to the
configured fps; stops cleanly on ``stop()``.
"""
from __future__ import annotations

import logging
import threading
import time

from common import telemetry
from common.frames import FrameSource
from recognizer.core import Recognizer
from recognizer.frame_throttle import FrameThrottle, encode_thumbnail

_log = logging.getLogger("recognizer")


class CaptureLoop:
    def __init__(self, recognizer: Recognizer, source: FrameSource, fps: float = 2.0,
                 trigger=None, reconnect: bool = False,
                 backoff=(1.0, 2.0, 5.0, 10.0)):
        self.recognizer = recognizer
        self.source = source
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.trigger = trigger  # optional DescribeTrigger; fires on "me" detections
        # When ``reconnect`` is set, a failed open or a dropped stream is retried
        # with backoff instead of killing the loop — so a camera that is busy at
        # startup no longer leaves the service permanently blind.
        self.reconnect = reconnect
        self.backoff = tuple(backoff) or (1.0,)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thumb = FrameThrottle(interval=1.0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="capture-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        attempt = 0
        try:
            while not self._stop.is_set():
                produced = False
                try:
                    produced = self._consume()
                except Exception as exc:  # open failure or read error
                    _log.warning("capture loop error: %s", exc)
                finally:
                    self.source.close()  # release the camera before retrying
                if self._stop.is_set() or not self.reconnect:
                    break
                # A healthy run that ended (stream drop) reconnects fast; repeated
                # open failures back off progressively.
                attempt = 0 if produced else attempt + 1
                delay = self.backoff[min(attempt, len(self.backoff) - 1)]
                _log.warning("camera unavailable; reconnecting in %.1fs", delay)
                self._stop.wait(delay)  # interruptible: stop() wakes it immediately
        finally:
            if self.trigger is not None:
                self.trigger.close()

    def _consume(self) -> bool:
        """Iterate the source once. Returns True if at least one frame was processed."""
        produced = False
        for frame in self.source:
            if self._stop.is_set():
                break
            pred = self.recognizer.process_frame(frame)
            telemetry.push_event(pred)
            produced = True
            if self._thumb.due():
                try:
                    telemetry.push_frame(encode_thumbnail(frame))
                except Exception:
                    pass  # skip a bad frame; never break the loop
            if self.trigger is not None:
                self.trigger.maybe_trigger(frame, pred)
            if self.interval:
                time.sleep(self.interval)
        return produced

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
