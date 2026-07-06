import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _RecMe:
    description = "a person at a desk"

    def process_frame(self, frame):
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


class _RecNotMe:
    description = None

    def process_frame(self, frame):
        return Prediction(is_me=False, distance=0.8, confidence=0.2, has_face=True)


def _patch(monkeypatch):
    detections = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda f, boxes=None: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_detection",
                        lambda jpeg, desc, conf: detections.append((jpeg, desc, conf)))
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda frame: "thumb")
    return detections


def test_me_frame_emits_gallery_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert detections == [("thumb", "a person at a desk", 0.9)]


def test_not_me_frame_emits_no_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecNotMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert detections == []


def test_preview_mode_emits_no_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False)
    loop._consume()
    assert detections == []   # recognition gated off -> no me-detection -> no gallery item
