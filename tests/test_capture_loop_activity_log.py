import logging

import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from common.object_detector import FakeObjectDetector
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Rec:
    description = None

    def __init__(self, pred):
        self._pred = pred

    def process_frame(self, frame):
        return self._pred


def _silence_telemetry(monkeypatch):
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda jpeg, boxes=None: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")


def test_recognition_logs_me(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    loop = CaptureLoop(_Rec(Prediction(is_me=True, distance=0.18, confidence=0.82, has_face=True)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    assert "me ✓ conf=0.82 dist=0.18" in caplog.messages


def test_recognition_logs_not_me_and_no_face(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    for pred, expected in [
        (Prediction(is_me=False, distance=0.55, confidence=0.45, has_face=True), "not-me dist=0.55"),
        (Prediction(is_me=False, distance=1.0, confidence=0.0, has_face=False), "no face"),
    ]:
        caplog.clear()
        loop = CaptureLoop(_Rec(pred), ArrayFrameSource([FRAME]), fps=0,
                           capture_enabled=True, recognize_enabled=True)
        with caplog.at_level(logging.INFO, logger="recognizer"):
            loop._consume()
        assert expected in caplog.messages


def test_detection_logs_summary(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    boxes = [
        {"bbox": [0.1, 0.1, 0.2, 0.2], "label": "person", "confidence": 0.9},
        {"bbox": [0.3, 0.3, 0.4, 0.4], "label": "person", "confidence": 0.8},
        {"bbox": [0.5, 0.5, 0.6, 0.6], "label": "bus", "confidence": 0.7},
    ]
    loop = CaptureLoop(_Rec(Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=FakeObjectDetector(boxes), detect_enabled=True)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    assert "objects: 2× person, 1× bus" in caplog.messages


def test_no_activity_logs_when_flags_off(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    loop = CaptureLoop(_Rec(Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False, detect_enabled=False)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    activity = [m for m in caplog.messages
                if m.startswith(("me ", "not-me", "no face", "objects:"))]
    assert activity == []
