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
                 trigger=None):
        self.recognizer = recognizer
        self.source = source
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.trigger = trigger  # optional DescribeTrigger; fires on "me" detections
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thumb = FrameThrottle(interval=1.0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="capture-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for frame in self.source:
                if self._stop.is_set():
                    break
                pred = self.recognizer.process_frame(frame)
                telemetry.push_event(pred)
                if self._thumb.due():
                    try:
                        telemetry.push_frame(encode_thumbnail(frame))
                    except Exception:
                        pass  # skip a bad frame; never break the loop
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
                if self.interval:
                    time.sleep(self.interval)
        except Exception as exc:  # keep the service alive; surface via logs
            _log.warning("capture loop stopped: %s", exc)
        finally:
            self.source.close()
            if self.trigger is not None:
                self.trigger.close()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
