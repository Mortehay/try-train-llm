import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from common.object_detector import FakeObjectDetector
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)
BOXES = [{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}]


class _Rec:
    description = None

    def process_frame(self, frame):
        return Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)


def _patch(monkeypatch):
    frames = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda jpeg, boxes=None: frames.append((jpeg, boxes)))
    return frames


def test_detect_on_pushes_frame_with_boxes(monkeypatch):
    frames = _patch(monkeypatch)
    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=FakeObjectDetector(BOXES), detect_enabled=True)
    loop._consume()
    assert frames == [("thumb", BOXES)]


def test_detect_off_pushes_frame_without_boxes(monkeypatch):
    frames = _patch(monkeypatch)
    called = []
    detector = FakeObjectDetector(BOXES)
    orig = detector.detect
    detector.detect = lambda f: (called.append(1), orig(f))[1]
    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=detector, detect_enabled=False)
    loop._consume()
    assert frames == [("thumb", None)]
    assert called == []            # detector not invoked when detect is off


def test_detector_error_never_breaks_the_loop(monkeypatch):
    frames = _patch(monkeypatch)

    class _Boom:
        def detect(self, frame):
            raise RuntimeError("bad frame")

    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=_Boom(), detect_enabled=True)
    loop._consume()  # must not raise; frame push is skipped by the try/except
