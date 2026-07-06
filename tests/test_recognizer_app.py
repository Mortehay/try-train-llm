from fastapi.testclient import TestClient

from recognizer.app import create_app
from recognizer.core import Recognizer


def _client(fake_embedder, reference):
    rec = Recognizer(fake_embedder, reference, threshold=0.35)
    app = create_app(recognizer=rec, start_loop=False)
    return TestClient(app), rec


def test_healthz(fake_embedder, reference):
    client, _ = _client(fake_embedder, reference)
    assert client.get("/healthz").json() == {"status": "ok"}


def test_status_before_any_frame(fake_embedder, reference):
    client, _ = _client(fake_embedder, reference)
    body = client.get("/status").json()
    assert body["ready"] is False


def test_predict_me(fake_embedder, reference, me_frame):
    client, rec = _client(fake_embedder, reference)
    rec.process_frame(me_frame)
    body = client.get("/predict").json()
    assert body["ready"] is True
    assert body["is_me"] is True
    assert body["has_face"] is True


def test_predict_not_me(fake_embedder, reference, other_frame):
    client, rec = _client(fake_embedder, reference)
    rec.process_frame(other_frame)
    body = client.get("/predict").json()
    assert body["is_me"] is False
    assert body["has_face"] is True


def test_predict_no_face(fake_embedder, reference, noface_frame):
    client, rec = _client(fake_embedder, reference)
    rec.process_frame(noface_frame)
    body = client.get("/status").json()
    assert body["has_face"] is False
    assert body["is_me"] is False


def test_metrics_counts(fake_embedder, reference, me_frame, other_frame, noface_frame):
    client, rec = _client(fake_embedder, reference)
    rec.process_frame(me_frame)
    rec.process_frame(other_frame)
    rec.process_frame(noface_frame)
    m = client.get("/metrics").json()
    assert m["frames_processed"] == 3
    assert m["me_detections"] == 1
    assert m["no_face_frames"] == 1


def test_control_toggles_and_status_reports(fake_embedder, reference):
    client, _ = _client(fake_embedder, reference)
    r = client.post("/control", json={"capture": False, "recognize": False})
    assert r.json() == {"capture": False, "recognize": False, "detect": False}
    assert client.get("/status").json()["capture"] is False
    r2 = client.post("/control", json={"capture": True})  # recognize left unchanged
    body = r2.json()
    assert body["capture"] is True and body["recognize"] is False
    assert client.get("/status").json()["recognize"] is False


def test_control_toggles_detect(fake_embedder, reference):
    client, _ = _client(fake_embedder, reference)
    assert client.post("/control", json={"detect": True}).json()["detect"] is True
    assert client.get("/status").json()["detect"] is True
    assert client.post("/control", json={"detect": False}).json()["detect"] is False
