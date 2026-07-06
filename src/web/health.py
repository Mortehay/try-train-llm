"""Best-effort health aggregation for the dashboard.

Fans out to the recognizer and vlm services and combines their health into one
payload. Every downstream call is bounded by a timeout and wrapped so a slow or
dead service degrades to ``up: false`` — the aggregate never raises and the
/health endpoint always returns 200.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

import httpx

_TIMEOUT = 2.0


class HealthAggregator:
    def __init__(self, recognizer_url: str, vlm_url: str,
                 client: Optional[Any] = None):
        self.recognizer_url = recognizer_url.rstrip("/")
        self.vlm_url = vlm_url.rstrip("/")
        self._client = client  # injected for tests; else one is created per gather

    async def gather(self, client_count: int) -> dict:
        recognizer, vlm = await asyncio.gather(self._recognizer(), self._vlm())
        web = {"name": "web", "up": True, "clients": client_count}
        return {"ts": time.time(), "services": [recognizer, vlm, web]}

    async def _get_json(self, url: str) -> Any:
        if self._client is not None:
            resp = await self._client.get(url, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def post_control(self, patch: dict) -> dict:
        """Forward a control patch to the recognizer's POST /control and return its state."""
        url = f"{self.recognizer_url}/control"
        if self._client is not None:
            resp = await self._client.post(url, json=patch, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(url, json=patch)
            resp.raise_for_status()
            return resp.json()

    async def forward_post(self, path: str, body: dict) -> dict:
        """Forward a POST to the recognizer (used by /learn/*) and return its JSON."""
        url = f"{self.recognizer_url}{path}"
        if self._client is not None:
            resp = await self._client.post(url, json=body, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            return resp.json()

    async def _recognizer(self) -> dict:
        try:
            status = await self._get_json(f"{self.recognizer_url}/status")
            metrics = await self._get_json(f"{self.recognizer_url}/metrics")
            return {
                "name": "recognizer",
                "up": True,
                "ready": bool(status.get("ready", False)),
                "capture": bool(status.get("capture", False)),
                "recognize": bool(status.get("recognize", False)),
                "detect": bool(status.get("detect", False)),
                "learn": bool(status.get("learn", False)),
                "frames_processed": metrics.get("frames_processed", 0),
                "me_detections": metrics.get("me_detections", 0),
                "threshold": metrics.get("threshold"),
            }
        except Exception:
            return {"name": "recognizer", "up": False}

    async def _vlm(self) -> dict:
        try:
            health = await self._get_json(f"{self.vlm_url}/healthz")
            return {
                "name": "vlm",
                "up": True,
                "model_ready": bool(health.get("model_ready", False)),
            }
        except Exception:
            return {"name": "vlm", "up": False}
