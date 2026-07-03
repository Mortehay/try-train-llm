"""In-memory ring buffers for telemetry, plus a snapshot for new browser clients."""
from __future__ import annotations

from collections import deque


class Collector:
    def __init__(self, max_events: int = 200, max_logs: int = 500):
        self._events = deque(maxlen=max_events)
        self._logs = deque(maxlen=max_logs)
        self._frame = None

    def record(self, item: dict) -> None:
        kind = item.get("type")
        if kind == "log":
            self._logs.append(item)
        elif kind == "event":
            self._events.append(item)
        elif kind == "frame":
            self._frame = item
        # unknown types are ignored

    def snapshot(self) -> dict:
        return {"type": "snapshot", "events": list(self._events),
                "logs": list(self._logs), "frame": self._frame}
