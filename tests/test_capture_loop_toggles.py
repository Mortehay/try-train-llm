import numpy as np

from common.frames import ArrayFrameSource, FrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Rec:
    def __init__(self):
        self.calls = 0

    def process_frame(self, frame):
        self.calls += 1
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def _patch(monkeypatch):
    events, frames = [], []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", events.append)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda jpeg, boxes=None: frames.append(jpeg))
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda frame: "thumb")
    return events, frames


def test_preview_mode_thumbnails_but_no_recognition(monkeypatch):
    events, frames = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME, FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False)
    loop._consume()
    assert events == []          # recognition gated off
    assert rec.calls == 0        # process_frame never called
    assert len(frames) >= 1      # thumbnails still stream in preview


def test_full_mode_pushes_events(monkeypatch):
    events, _ = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert rec.calls == 1 and len(events) == 1


def test_consume_no_op_when_capture_disabled(monkeypatch):
    events, frames = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME, FRAME]), fps=0,
                       capture_enabled=False)
    assert loop._consume() is False
    assert rec.calls == 0 and events == [] and frames == []


class _ClosingSource(FrameSource):
    def __init__(self):
        self.closed = 0

    def __iter__(self):
        return iter(())

    def close(self):
        self.closed += 1


class _OneShotStop:
    """A stand-in for the loop's stop Event: the first wait() ends the loop."""

    def __init__(self):
        self._s = False
        self.waits = 0

    def is_set(self):
        return self._s

    def set(self):
        self._s = True

    def wait(self, t):
        self.waits += 1
        self._s = True
        return True


def test_run_idles_and_releases_source_when_capture_off():
    src = _ClosingSource()
    loop = CaptureLoop(_Rec(), src, fps=0, capture_enabled=False)
    loop._stop = _OneShotStop()
    loop._run()
    assert src.closed >= 1        # camera released while paused
    assert loop._stop.waits == 1  # idled once, then stopped
