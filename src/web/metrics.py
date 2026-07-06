"""Server-side sampling of recognizer metrics into a bounded time-series.

A background task reads the recognizer's cumulative counters (/metrics) and
latest prediction (/status) on a steady cadence, converts consecutive reads into
per-interval rates, and retains them in a ring buffer for the dashboard's
historical charts. Every read is best-effort: a failed read skips the tick, and a
counter reset (recognizer restart) yields a zeroed interval, not a negative spike.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT = 2.0
_COUNTERS = ("frames_processed", "me_detections", "no_face_frames", "describe_count")


class MetricsSampler:
    def __init__(self, recognizer_url: str, client: Optional[Any] = None,
                 history_size: int = 720, interval: float = 5.0,
                 clock=time.time):
        self.recognizer_url = recognizer_url.rstrip("/")
        self.interval = interval
        self._client = client  # injected for tests; else one is created per read
        self._clock = clock
        self._history: deque = deque(maxlen=history_size)
        self._prev: Optional[dict] = None
        self._prev_ts: Optional[float] = None

    def samples(self) -> list:
        return list(self._history)

    async def _get_json(self, url: str) -> Any:
        if self._client is not None:
            resp = await self._client.get(url, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def tick(self) -> None:
        now = self._clock()
        try:
            metrics = await self._get_json(f"{self.recognizer_url}/metrics")
            status = await self._get_json(f"{self.recognizer_url}/status")
        except Exception:
            logger.warning("metrics tick skipped: recognizer fetch failed", exc_info=True)
            return  # transient outage: skip, keep baseline (leaves a gap)
        cur = {k: metrics.get(k, 0) for k in _COUNTERS}
        if self._prev is None or self._prev_ts is None:
            self._prev, self._prev_ts = cur, now
            return
        interval = now - self._prev_ts
        if interval <= 0:
            self._prev, self._prev_ts = cur, now
            return
        confidence = status.get("confidence") if status.get("ready") else None
        self._history.append({
            "ts": now,
            "fps": self._rate(cur, "frames_processed", interval),
            "me_per_min": self._rate(cur, "me_detections", interval) * 60,
            "noface_per_min": self._rate(cur, "no_face_frames", interval) * 60,
            "describe_per_min": self._rate(cur, "describe_count", interval) * 60,
            "confidence": confidence,
        })
        self._prev, self._prev_ts = cur, now

    def _rate(self, cur: dict, key: str, interval: float) -> float:
        delta = cur[key] - self._prev[key]
        if delta < 0:  # counter reset (recognizer restart) -> no negative spike
            delta = 0
        return delta / interval
