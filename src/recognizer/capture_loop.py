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
from common.object_detector import summarize_detections
from recognizer.core import Recognizer
from recognizer.frame_throttle import FrameThrottle, encode_thumbnail

_log = logging.getLogger("recognizer")


class CaptureLoop:
    def __init__(self, recognizer: Recognizer, source: FrameSource, fps: float = 2.0,
                 trigger=None, reconnect: bool = False,
                 backoff=(1.0, 2.0, 5.0, 10.0),
                 capture_enabled: bool = True, recognize_enabled: bool = True,
                 detector=None, detect_enabled: bool = False,
                 learn_enabled: bool = False, collector=None):
        self.recognizer = recognizer
        self.source = source
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.trigger = trigger  # optional DescribeTrigger; fires on "me" detections
        # When ``reconnect`` is set, a failed open or a dropped stream is retried
        # with backoff instead of killing the loop.
        self.reconnect = reconnect
        self.backoff = tuple(backoff) or (1.0,)
        # Runtime toggles (set from the request thread, read at the frame boundary;
        # plain bools are atomic under CPython). ``capture_enabled`` owns the camera
        # (outer loop); ``recognize_enabled`` gates per-frame recognition (inner).
        self.capture_enabled = capture_enabled
        self.recognize_enabled = recognize_enabled
        self.detector = detector
        self.detect_enabled = detect_enabled
        self.learn_enabled = learn_enabled
        self.collector = collector
        self._idle_poll = 0.2
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thumb = FrameThrottle(interval=1.0)
        self._gallery = FrameThrottle(interval=5.0)  # detection gallery entries

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="capture-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        attempt = 0
        try:
            while not self._stop.is_set():
                if not self.capture_enabled:
                    self.source.close()               # release the camera while paused
                    self._stop.wait(self._idle_poll)  # idle; wakes on stop()
                    attempt = 0
                    continue
                produced = False
                try:
                    produced = self._consume()
                except Exception as exc:  # open failure or read error
                    _log.warning("capture loop error: %s", exc)
                finally:
                    self.source.close()  # release the camera before retry/idle
                if self._stop.is_set():
                    break
                if not self.capture_enabled:
                    continue                          # toggled off mid-run -> idle
                if not self.reconnect:
                    break
                # A healthy run that ended reconnects fast; repeated open failures back off.
                attempt = 0 if produced else attempt + 1
                delay = self.backoff[min(attempt, len(self.backoff) - 1)]
                _log.warning("camera unavailable; reconnecting in %.1fs", delay)
                self._stop.wait(delay)
        finally:
            if self.trigger is not None:
                self.trigger.close()

    def _consume(self) -> bool:
        """Iterate the source once. Returns True if any frame was consumed."""
        produced = False
        for frame in self.source:
            if self._stop.is_set() or not self.capture_enabled:
                break
            produced = True
            if self._thumb.due():
                try:
                    boxes = None
                    if self.detect_enabled and self.detector is not None:
                        boxes = self.detector.detect(frame)
                        _log.info("objects: %s", summarize_detections(boxes))
                    telemetry.push_frame(encode_thumbnail(frame), boxes)
                except Exception:
                    pass  # skip a bad frame; never break the loop
            if self.recognize_enabled:
                if self.learn_enabled and self.collector is not None:
                    pred, emb = self.recognizer.embed_and_predict(frame)
                else:
                    pred = self.recognizer.process_frame(frame)
                    emb = None
                telemetry.push_event(pred)
                if pred.has_face and pred.is_me:
                    _log.info("me ✓ conf=%.2f dist=%.2f", pred.confidence, pred.distance)
                elif pred.has_face:
                    _log.info("not-me dist=%.2f", pred.distance)
                else:
                    _log.info("no face")
                if self.learn_enabled and self.collector is not None and emb is not None:
                    try:
                        studying = self.collector.consider(pred, emb,
                                                           encode_thumbnail(frame))
                        telemetry.push_learning(self.collector.snapshot(
                            studying=studying, learn_enabled=self.learn_enabled))
                    except Exception:
                        pass  # learning must never break the loop
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
                if pred.has_face and pred.is_me and self._gallery.due():
                    try:
                        telemetry.push_detection(encode_thumbnail(frame),
                                                 self.recognizer.description,
                                                 pred.confidence)
                    except Exception:
                        pass  # a bad frame must never break the loop
            if self.interval:
                time.sleep(self.interval)
        return produced

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
