"""Best-effort telemetry: envelopes + a non-blocking client that drops on failure."""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Optional

from common.matching import Prediction


def log_envelope(source: str, level: str, message: str, ts: float) -> dict:
    return {"type": "log", "ts": ts, "source": source, "level": level,
            "message": message}


def event_envelope(source: str, *, is_me: bool, confidence: float, distance: float,
                   has_face: bool, description: Optional[str], ts: float) -> dict:
    return {"type": "event", "ts": ts, "source": source, "is_me": is_me,
            "confidence": confidence, "distance": distance, "has_face": has_face,
            "description": description}


def frame_envelope(source: str, jpeg_b64: str, ts: float, boxes=None) -> dict:
    env = {"type": "frame", "ts": ts, "source": source, "jpeg_b64": jpeg_b64}
    if boxes:
        env["boxes"] = boxes
    return env


def detection_envelope(source: str, jpeg_b64: str, description: Optional[str],
                       confidence: float, ts: float) -> dict:
    return {"type": "detection", "ts": ts, "source": source, "jpeg_b64": jpeg_b64,
            "description": description, "confidence": confidence}


def learning_envelope(source: str, state: dict, ts: float) -> dict:
    return {"type": "learning", "ts": ts, "source": source, **state}


class TelemetryClient:
    def __init__(self, transport: Callable[[dict], None], max_queue: int = 256):
        self.transport = transport
        self._q: "queue.Queue[dict]" = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.dropped = 0

    def send(self, env: dict) -> None:
        try:
            self._q.put_nowait(env)
        except queue.Full:
            self.dropped += 1

    def _drain_once(self, timeout: float) -> bool:
        try:
            env = self._q.get(timeout=timeout)
        except queue.Empty:
            return False
        try:
            self.transport(env)
        except Exception:
            pass  # best-effort: never propagate telemetry failures
        return True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="telemetry",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._drain_once(timeout=0.2)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


_client: Optional[TelemetryClient] = None
_handler: Optional[logging.Handler] = None
_source: str = "unknown"
_clock: Callable[[], float] = time.time
_prev_root_level: Optional[int] = None


class TelemetryLogHandler(logging.Handler):
    def __init__(self, client: TelemetryClient, source: str,
                 clock: Callable[[], float] = time.time):
        super().__init__()
        self.client = client
        self.source = source
        self.clock = clock

    def emit(self, record: logging.LogRecord) -> None:
        # Avoid feedback loops from the HTTP client's own logging.
        if record.name.startswith(("httpx", "httpcore", "urllib3")):
            return
        self.client.send(log_envelope(self.source, record.levelname,
                                      record.getMessage(), self.clock()))


def _http_transport(url: str) -> Callable[[dict], None]:
    import httpx

    def send(env: dict) -> None:
        httpx.post(url, json=env, timeout=2.0)

    return send


def configure(source: str, ingest_url: str, enabled: bool,
              clock: Callable[[], float] = time.time) -> None:
    global _client, _handler, _source, _clock, _prev_root_level
    reset()  # tear down any previous client/handler first (idempotent)
    if not enabled:
        return
    _source, _clock = source, clock
    _client = TelemetryClient(transport=_http_transport(ingest_url))
    _client.start()
    _handler = TelemetryLogHandler(_client, source, clock)
    _handler.setLevel(logging.INFO)
    _prev_root_level = logging.getLogger().level
    logging.getLogger().addHandler(_handler)
    logging.getLogger().setLevel(logging.INFO)


def push_event(pred: Prediction) -> None:
    if _client is None:
        return
    _client.send(event_envelope(_source, is_me=pred.is_me, confidence=pred.confidence,
                                distance=pred.distance, has_face=pred.has_face,
                                description=getattr(pred, "description", None),
                                ts=_clock()))


def push_frame(jpeg_b64: str, boxes=None) -> None:
    if _client is None:
        return
    _client.send(frame_envelope(_source, jpeg_b64, _clock(), boxes))


def push_detection(jpeg_b64: str, description: Optional[str], confidence: float) -> None:
    if _client is None:
        return
    _client.send(detection_envelope(_source, jpeg_b64, description, confidence, _clock()))


def push_learning(state: dict) -> None:
    if _client is None:
        return
    _client.send(learning_envelope(_source, state, _clock()))


def reset() -> None:
    global _client, _handler, _prev_root_level
    if _handler is not None:
        logging.getLogger().removeHandler(_handler)
        _handler = None
    if _prev_root_level is not None:
        logging.getLogger().setLevel(_prev_root_level)
        _prev_root_level = None
    if _client is not None:
        _client.stop()
    _client = None
