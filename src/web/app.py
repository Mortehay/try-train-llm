"""FastAPI collector: ingest telemetry, broadcast to browser websockets, serve the page."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from web.collector import Collector

_STATIC = Path(__file__).parent / "static"
_ALLOWED = {"log", "event", "frame"}


class ConnectionManager:
    def __init__(self):
        self._sockets: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._sockets.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._sockets.discard(ws)

    async def broadcast(self, item: dict) -> None:
        dead = []
        for ws in list(self._sockets):
            try:
                await ws.send_json(item)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


def create_app(collector: Optional[Collector] = None) -> FastAPI:
    collector = collector or Collector()
    manager = ConnectionManager()
    app = FastAPI(title="recognize-me web")
    app.state.collector = collector
    app.state.manager = manager

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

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

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await manager.connect(websocket)
        await websocket.send_json(collector.snapshot())
        try:
            while True:
                await websocket.receive_text()  # keepalive; ignore client msgs
        except WebSocketDisconnect:
            manager.disconnect(websocket)

    return app


def _default_app():  # pragma: no cover - server entrypoint
    return create_app()
