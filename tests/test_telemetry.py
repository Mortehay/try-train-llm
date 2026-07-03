import time

from common.telemetry import (TelemetryClient, event_envelope, frame_envelope,
                              log_envelope)


def test_log_envelope_shape():
    env = log_envelope("recognizer", "INFO", "hi", ts=1.0)
    assert env == {"type": "log", "ts": 1.0, "source": "recognizer",
                   "level": "INFO", "message": "hi"}


def test_event_envelope_shape():
    env = event_envelope("recognizer", is_me=True, confidence=0.9, distance=0.1,
                         has_face=True, description="at a desk", ts=2.0)
    assert env["type"] == "event" and env["is_me"] is True
    assert env["description"] == "at a desk" and env["ts"] == 2.0


def test_frame_envelope_shape():
    env = frame_envelope("recognizer", "AABB", ts=3.0)
    assert env == {"type": "frame", "ts": 3.0, "source": "recognizer",
                   "jpeg_b64": "AABB"}


def test_client_drains_to_transport():
    seen = []
    c = TelemetryClient(transport=seen.append, max_queue=4)
    c.send({"type": "log", "message": "x"})
    assert c._drain_once(timeout=0.1) is True
    assert seen == [{"type": "log", "message": "x"}]


def test_client_drops_when_queue_full():
    c = TelemetryClient(transport=lambda e: None, max_queue=1)
    c.send({"n": 1})   # fills queue
    c.send({"n": 2})   # dropped
    assert c.dropped == 1


def test_client_swallows_transport_errors():
    def boom(env):
        raise RuntimeError("web down")
    c = TelemetryClient(transport=boom, max_queue=4)
    c.send({"n": 1})
    assert c._drain_once(timeout=0.1) is True   # error swallowed, returns True
