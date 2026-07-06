"""FastAPI collector: ingest telemetry, broadcast to browser websockets, serve the SPA."""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from web.collector import Collector
from web.health import HealthAggregator
from web.metrics import MetricsSampler

_FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"
_ALLOWED = {"log", "event", "frame", "detection", "learning"}

# Served only when no built bundle is present (local pytest / `make web-dev`).
# The real UI lives in React; keep this a bare shell so it can never drift.
_PLACEHOLDER_SHELL = (
    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
    "<title>recognize-me dashboard</title></head><body>"
    "<div id=\"root\"></div>"
    "<p>Dashboard bundle not built. Run <code>make build-web</code> "
    "(production) or <code>make web-dev</code> (development).</p>"
    "</body></html>"
)


class ConnectionManager:
    def __init__(self):
        self._sockets: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._sockets.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._sockets.discard(ws)

    def count(self) -> int:
        return len(self._sockets)

    async def broadcast(self, item: dict) -> None:
        dead = []
        for ws in list(self._sockets):
            try:
                await ws.send_json(item)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


async def _sampler_loop(sampler: MetricsSampler) -> None:
    while True:
        await asyncio.sleep(sampler.interval)
        try:
            await sampler.tick()
        except Exception:
            logging.getLogger(__name__).warning("metrics sampler tick failed", exc_info=True)


def create_app(collector: Optional[Collector] = None,
               frontend_dist: Optional[Path] = None,
               aggregator: Optional[HealthAggregator] = None,
               sampler: Optional[MetricsSampler] = None) -> FastAPI:
    collector = collector or Collector()
    manager = ConnectionManager()
    if aggregator is None:
        aggregator = HealthAggregator(
            os.getenv("RECOGNIZER_URL", "http://localhost:8950"),
            os.getenv("VLM_URL", "http://localhost:8951"),
        )
    if sampler is None:
        sampler = MetricsSampler(
            os.getenv("RECOGNIZER_URL", "http://localhost:8950"),
            history_size=int(os.getenv("METRICS_HISTORY_SIZE", "720")),
            interval=max(float(os.getenv("METRICS_SAMPLE_INTERVAL", "5.0")), 0.5),
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(_sampler_loop(sampler))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="recognize-me web", lifespan=lifespan)
    app.state.collector = collector
    app.state.manager = manager
    app.state.aggregator = aggregator
    app.state.sampler = sampler

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/health")
    async def health() -> dict:
        return await aggregator.gather(manager.count())

    @app.get("/metrics/history")
    def metrics_history() -> dict:
        return {"samples": sampler.samples()}

    @app.post("/control")
    async def control(patch: dict) -> dict:
        try:
            return await aggregator.post_control(patch)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")

    @app.post("/learn/commit")
    async def learn_commit(body: dict) -> dict:
        try:
            return await aggregator.forward_post("/learn/commit", body)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")

    @app.post("/learn/discard")
    async def learn_discard(body: dict) -> dict:
        try:
            return await aggregator.forward_post("/learn/discard", body)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")

    @app.post("/ingest")
    async def ingest(request: Request) -> dict:
        try:
            item = await request.json()
        except Exception:
            return {"ok": True}  # malformed body: ignore, never fail the sender
        if isinstance(item, dict) and item.get("type") in _ALLOWED:
            collector.record(item)
            await manager.broadcast(item)
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await manager.connect(websocket)
        await websocket.send_json(collector.snapshot())
        try:
            while True:
                await websocket.receive_text()  # keepalive; ignore client msgs
        except WebSocketDisconnect:
            manager.disconnect(websocket)

    _mount_frontend(app, frontend_dist if frontend_dist is not None else _FRONTEND_DIST)
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built SPA when present; otherwise a placeholder shell.

    Called last so /healthz, /ingest, /ws take precedence over the SPA mount.
    """
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="spa")
    else:
        @app.get("/")
        def index_placeholder() -> HTMLResponse:
            return HTMLResponse(_PLACEHOLDER_SHELL)


def _default_app():  # pragma: no cover - server entrypoint
    return create_app()
