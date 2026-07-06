import numpy as np

from common.matching import Prediction, Reference
from recognizer.capture_loop import CaptureLoop


class _OneShotSource:
    """Yields a single frame then stops so _consume returns."""
    def __init__(self):
        self._frames = [np.zeros((8, 8, 3), np.uint8)]

    def __iter__(self):
        return iter(self._frames)

    def close(self):
        pass


class _FakeRecognizer:
    reference = Reference(np.eye(4, dtype=np.float32))
    description = None

    def embed_and_predict(self, frame):
        return Prediction(True, 0.05, 0.95, True), np.zeros(4, np.float32)

    def process_frame(self, frame):
        return Prediction(True, 0.05, 0.95, True)


class _FakeCollector:
    def __init__(self):
        self.considered = 0

    def consider(self, pred, emb, thumb):
        self.considered += 1
        return True

    def snapshot(self, studying=False, learn_enabled=True):
        return {"learn_enabled": learn_enabled, "studying": studying,
                "pending": [], "negatives": 0,
                "learned": {"gallery_size": 4, "committed": 0, "metric": 0.0,
                            "has_learned_file": False}}


def test_learn_enabled_pushes_learning(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_learning",
                        lambda state: pushed.append(state))
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda *a, **k: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")
    col = _FakeCollector()
    loop = CaptureLoop(_FakeRecognizer(), _OneShotSource(), fps=0.0,
                       recognize_enabled=True, learn_enabled=True, collector=col)
    loop._consume()
    assert col.considered == 1 and len(pushed) == 1
    assert pushed[0]["studying"] is True


def test_learn_disabled_pushes_nothing(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_learning",
                        lambda state: pushed.append(state))
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda *a, **k: None)
    loop = CaptureLoop(_FakeRecognizer(), _OneShotSource(), fps=0.0,
                       recognize_enabled=True, learn_enabled=False,
                       collector=_FakeCollector())
    loop._consume()
    assert pushed == []
