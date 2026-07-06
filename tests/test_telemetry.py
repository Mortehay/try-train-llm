import logging
import time

from common.matching import Prediction
from common import telemetry as tel
from common.telemetry import (TelemetryClient, event_envelope, frame_envelope,
                              log_envelope)
from common.telemetry import learning_envelope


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


def _pred():
    return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def test_log_handler_sends_log_envelope():
    seen = []
    client = tel.TelemetryClient(transport=seen.append, max_queue=8)
    handler = tel.TelemetryLogHandler(client, source="vlm", clock=lambda: 5.0)
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", None, None)
    handler.emit(rec)
    assert client._drain_once(0.1)
    assert seen[0]["type"] == "log" and seen[0]["message"] == "hello"
    assert seen[0]["source"] == "vlm" and seen[0]["ts"] == 5.0


def test_push_helpers_noop_when_unconfigured():
    tel.reset()
    tel.push_event(_pred())          # must not raise
    tel.push_frame("AABB")           # must not raise


def test_configure_enables_push_event():
    seen = []
    tel.reset()
    tel.configure("recognizer", ingest_url="http://x/ingest", enabled=True,
                  clock=lambda: 7.0)
    tel._client.stop()                    # stop the worker so draining is deterministic
    tel._client.transport = seen.append   # swap in a capturing transport
    tel.push_event(_pred())
    assert tel._client._drain_once(0.1)
    assert seen[0]["type"] == "event" and seen[0]["ts"] == 7.0
    tel.reset()


def test_configure_disabled_is_noop():
    tel.reset()
    tel.configure("recognizer", ingest_url="http://x/ingest", enabled=False)
    assert tel._client is None
    tel.push_event(_pred())          # no-op, must not raise


def test_handler_skips_feedback_loop_loggers():
    seen = []
    client = tel.TelemetryClient(transport=seen.append, max_queue=8)
    handler = tel.TelemetryLogHandler(client, source="web", clock=lambda: 1.0)
    rec = logging.LogRecord("httpx", logging.INFO, __file__, 1, "POST", None, None)
    handler.emit(rec)
    assert client._drain_once(0.05) is False   # nothing enqueued
    assert seen == []


def test_frame_envelope_includes_boxes_only_when_present():
    from common.telemetry import frame_envelope
    plain = frame_envelope("recognizer", "AABB", ts=1.0)
    assert plain == {"type": "frame", "ts": 1.0, "source": "recognizer", "jpeg_b64": "AABB"}
    boxed = frame_envelope("recognizer", "AABB", ts=1.0,
                           boxes=[{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}])
    assert boxed["boxes"] == [{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}]


def test_detection_envelope_shape():
    from common.telemetry import detection_envelope
    env = detection_envelope("recognizer", "AABB", "at a desk", 0.82, ts=4.0)
    assert env == {"type": "detection", "ts": 4.0, "source": "recognizer",
                   "jpeg_b64": "AABB", "description": "at a desk", "confidence": 0.82}


def test_push_detection_noop_when_unconfigured():
    tel.reset()
    tel.push_detection("AABB", None, 0.5)   # must not raise


def test_configure_enables_push_detection():
    seen = []
    tel.reset()
    tel.configure("recognizer", ingest_url="http://x/ingest", enabled=True,
                  clock=lambda: 9.0)
    tel._client.stop()
    tel._client.transport = seen.append
    tel.push_detection("AABB", "hi", 0.7)
    assert tel._client._drain_once(0.1)
    assert seen[0] == {"type": "detection", "ts": 9.0, "source": "recognizer",
                       "jpeg_b64": "AABB", "description": "hi", "confidence": 0.7}
    tel.reset()


def test_learning_envelope_shape():
    state = {"learn_enabled": True, "studying": True, "pending": [],
             "negatives": 3, "learned": {"gallery_size": 5, "committed": 2,
                                         "metric": 0.9, "has_learned_file": True}}
    env = learning_envelope("recognizer", state, 12.0)
    assert env["type"] == "learning" and env["ts"] == 12.0
    assert env["source"] == "recognizer"
    assert env["studying"] is True and env["negatives"] == 3
