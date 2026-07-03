import numpy as np

from common.frames import FrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Rec:
    def process_frame(self, frame):
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


class FlakySource(FrameSource):
    """Fails to open the first ``fail_times`` iterations, then yields one frame."""

    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.attempts = 0
        self.closed = 0

    def __iter__(self):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RuntimeError("Could not open camera index 0")
        yield FRAME

    def close(self):
        self.closed += 1


def _run_until_first_event(loop, monkeypatch):
    """Stop the loop as soon as one prediction is pushed, so reconnect terminates."""
    pushed = []

    def _capture(pred):
        pushed.append(pred)
        loop._stop.set()

    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", _capture)
    loop._run()
    return pushed


def test_reconnect_recovers_after_transient_open_failure(monkeypatch):
    src = FlakySource(fail_times=2)
    loop = CaptureLoop(_Rec(), src, fps=0, reconnect=True, backoff=(0.0,))
    pushed = _run_until_first_event(loop, monkeypatch)
    assert len(pushed) == 1 and pushed[0].is_me is True
    assert src.attempts == 3          # two failures, then success
    assert src.closed == 3            # source released after every attempt


def test_no_reconnect_by_default_stops_after_open_failure(monkeypatch):
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    src = FlakySource(fail_times=1)
    loop = CaptureLoop(_Rec(), src, fps=0)   # reconnect defaults to False
    loop._run()                              # must return, not retry
    assert src.attempts == 1


def test_stop_during_backoff_ends_loop_promptly(monkeypatch):
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    src = FlakySource(fail_times=99)          # never succeeds
    loop = CaptureLoop(_Rec(), src, fps=0, reconnect=True, backoff=(0.0,))
    loop._stop.set()                          # already asked to stop
    loop._run()                               # must not spin forever
    assert src.attempts <= 1
