import cv2
import numpy as np
from fastapi.testclient import TestClient

from vlm.app import create_app


class FakeDescriber:
    def describe(self, frame):
        return f"a person, frame {frame.shape[1]}x{frame.shape[0]}"


def _client():
    return TestClient(create_app(describer=FakeDescriber()))


def _jpeg_bytes(w=8, h=8):
    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_healthz():
    body = _client().get("/healthz").json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True  # fake describer is ready immediately


def test_describe_returns_text():
    resp = _client().post("/describe",
                          files={"file": ("f.jpg", _jpeg_bytes(8, 8), "image/jpeg")})
    assert resp.status_code == 200
    assert resp.json()["description"] == "a person, frame 8x8"


def test_describe_rejects_bad_image():
    resp = _client().post("/describe",
                          files={"file": ("f.jpg", b"not an image", "image/jpeg")})
    assert resp.status_code == 400


def test_vlm_configures_telemetry(monkeypatch):
    calls = {}
    import vlm.app as vlmapp
    monkeypatch.setattr(vlmapp, "_configure_telemetry",
                        lambda: calls.setdefault("configured", True))
    _client()  # building the app should configure telemetry
    assert calls.get("configured") is True
