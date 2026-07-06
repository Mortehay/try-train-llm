import numpy as np
from fastapi.testclient import TestClient

from common.config import Config
from common.matching import Reference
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
    assert r.json() == {"capture": False, "recognize": False, "detect": False,
                        "learn": False}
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


class _FakeEmbedder:
    def embed(self, frame):
        return None


def _app(tmp_path):
    rec = Recognizer(_FakeEmbedder(), Reference(np.eye(4, dtype=np.float32)),
                     threshold=0.35)

    class _Src:
        def __iter__(self):
            return iter(())

        def close(self):
            pass

    cfg = Config()
    object.__setattr__(cfg, "models_dir", str(tmp_path))
    return create_app(recognizer=rec, frame_source=_Src(), config=cfg,
                      start_loop=False)


def test_control_toggles_learn(tmp_path):
    client = TestClient(_app(tmp_path))
    body = client.post("/control", json={"learn": True}).json()
    assert body["learn"] is True
    assert client.get("/status").json()["learn"] is True


def test_learn_discard_all_returns_snapshot(tmp_path):
    client = TestClient(_app(tmp_path))
    snap = client.post("/learn/discard", json={}).json()
    assert snap["pending"] == []
    assert "learned" in snap and "gallery_size" in snap["learned"]


def test_learn_commit_empty_ok(tmp_path):
    client = TestClient(_app(tmp_path))
    snap = client.post("/learn/commit", json={"accept": []}).json()
    assert snap["learned"]["committed"] == 0
