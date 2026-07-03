import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop


class _Rec:
    def process_frame(self, frame):
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def test_capture_loop_pushes_event(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event",
                        lambda pred: pushed.append(pred))
    src = ArrayFrameSource([np.zeros((4, 4, 3), np.uint8)])
    loop = CaptureLoop(_Rec(), src, fps=0)
    loop._run()  # finite source: runs once then returns
    assert len(pushed) == 1 and pushed[0].is_me is True
