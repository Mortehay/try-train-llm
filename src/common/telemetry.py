"""Best-effort telemetry: envelopes + a non-blocking client that drops on failure."""
from __future__ import annotations

import queue
import threading
from typing import Callable, Optional


def log_envelope(source: str, level: str, message: str, ts: float) -> dict:
    return {"type": "log", "ts": ts, "source": source, "level": level,
            "message": message}


def event_envelope(source: str, *, is_me: bool, confidence: float, distance: float,
                   has_face: bool, description: Optional[str], ts: float) -> dict:
    return {"type": "event", "ts": ts, "source": source, "is_me": is_me,
            "confidence": confidence, "distance": distance, "has_face": has_face,
            "description": description}


def frame_envelope(source: str, jpeg_b64: str, ts: float) -> dict:
    return {"type": "frame", "ts": ts, "source": source, "jpeg_b64": jpeg_b64}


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
