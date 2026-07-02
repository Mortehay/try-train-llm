# Live Dashboard WebSocket Telemetry Viewer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A separate `web` service that collects telemetry (recognition events, a live camera thumbnail, and logs from all three services) pushed by the pipeline and streams it to a browser dashboard over a websocket.

**Architecture:** Every service pushes telemetry (best-effort, non-blocking) to the `web` collector's `POST /ingest`. The collector keeps short in-memory ring buffers and broadcasts each item to connected browsers over `WS /ws`. The dashboard is a best-effort observer — if it is down or slow, recognition is unaffected.

**Tech Stack:** Python 3.12, FastAPI, `uvicorn[standard]` (websockets), httpx, OpenCV (JPEG encode), vanilla HTML/JS, Docker Compose.

## Global Constraints

- Python 3.12; deps managed with `uv`; CPU-only.
- Follow existing repo patterns: package under `src/`, pytest config `pythonpath = ["src","tests"]`, tests use fakes/injection (no camera, no torch, no network).
- Heavy/optional imports stay lazy; config comes from env via `src/common/config.py` helpers (`_int/_float/_bool`).
- Telemetry is **best-effort and non-blocking**: never block the capture loop or inference; drop on failure.
- Ports: recognizer `:8950`, vlm `:8951`, **web `:8960`**.
- Ingest envelope types are exactly `log`, `event`, `frame`; browser snapshot type is `snapshot`.
- Deps already present in `pyproject.toml` base: `fastapi`, `uvicorn[standard]`, `httpx`, `opencv-python`, `numpy`. No new deps required.
- Every commit message uses Conventional Commits (`feat:`, `test:`, `chore:`).

---

## File Structure

- Create `src/common/telemetry.py` — envelopes, `TelemetryClient` (bounded queue + worker + drop), logging handler, module API (`configure`, `push_event`, `push_frame`).
- Create `src/web/__init__.py`, `src/web/collector.py` (ring buffers + snapshot), `src/web/app.py` (FastAPI: `/ingest`, `/ws`, `/`), `src/web/static/index.html` (dashboard).
- Create `compose/web.Dockerfile`.
- Modify `src/common/config.py` — add telemetry settings.
- Modify `src/recognizer/capture_loop.py` — push events + throttled thumbnails.
- Modify `src/recognizer/app.py` and `src/vlm/app.py` — configure telemetry logging.
- Modify `compose/docker-compose.yml`, `Makefile`.
- Tests: `tests/test_telemetry.py`, `tests/test_web_collector.py`, `tests/test_web_app.py`, `tests/test_frame_throttle.py`.

Run tests throughout with:
`uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`

---

## Phase A — Telemetry pipe + collector + logs-only page

### Task 1: Telemetry envelopes + client (queue, drop, worker)

**Files:**
- Create: `src/common/telemetry.py`
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Produces:
  - `log_envelope(source: str, level: str, message: str, ts: float) -> dict`
  - `event_envelope(source: str, *, is_me: bool, confidence: float, distance: float, has_face: bool, description: str | None, ts: float) -> dict`
  - `frame_envelope(source: str, jpeg_b64: str, ts: float) -> dict`
  - `class TelemetryClient(transport: Callable[[dict], None], max_queue: int = 256)` with `send(env: dict) -> None`, `_drain_once(timeout: float) -> bool`, `start()`, `stop()`, attribute `dropped: int`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_telemetry.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.telemetry'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/common/telemetry.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add src/common/telemetry.py tests/test_telemetry.py
git commit -m "feat: telemetry envelopes and non-blocking drop-on-full client"
```

---

### Task 2: Logging handler + module API (configure / push_event / push_frame)

**Files:**
- Modify: `src/common/telemetry.py`
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Consumes: `TelemetryClient`, envelope builders (Task 1); `Prediction` from `common.matching`.
- Produces:
  - `configure(source: str, ingest_url: str, enabled: bool, clock=time.time) -> None` — sets a module-global client (httpx transport) and installs a root-logger handler. No-op when `enabled` is False.
  - `push_event(pred: Prediction) -> None`, `push_frame(jpeg_b64: str) -> None` — no-op when unconfigured.
  - `class TelemetryLogHandler(logging.Handler)` using a given client + source + clock.
  - `reset() -> None` — clears the global client (for tests).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_telemetry.py
import logging

from common.matching import Prediction
from common import telemetry as tel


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: FAIL with `AttributeError: module 'common.telemetry' has no attribute 'TelemetryLogHandler'`

- [ ] **Step 3: Write minimal implementation**

```python
# append to src/common/telemetry.py
import logging
import time

from common.matching import Prediction

_client: Optional[TelemetryClient] = None
_handler: Optional[logging.Handler] = None
_source: str = "unknown"
_clock: Callable[[], float] = time.time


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
    global _client, _handler, _source, _clock
    _source, _clock = source, clock
    reset()  # tear down any previous client/handler first (idempotent)
    if not enabled:
        return
    _client = TelemetryClient(transport=_http_transport(ingest_url))
    _client.start()
    _handler = TelemetryLogHandler(_client, source, clock)
    _handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(_handler)
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def push_event(pred: Prediction) -> None:
    if _client is None:
        return
    _client.send(event_envelope(_source, is_me=pred.is_me, confidence=pred.confidence,
                                distance=pred.distance, has_face=pred.has_face,
                                description=getattr(pred, "description", None),
                                ts=_clock()))


def push_frame(jpeg_b64: str) -> None:
    if _client is None:
        return
    _client.send(frame_envelope(_source, jpeg_b64, _clock()))


def reset() -> None:
    global _client, _handler
    if _handler is not None:
        logging.getLogger().removeHandler(_handler)
        _handler = None
    if _client is not None:
        _client.stop()
    _client = None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: PASS (10 passed)

- [ ] **Step 5: Commit**

```bash
git add src/common/telemetry.py tests/test_telemetry.py
git commit -m "feat: telemetry logging handler and push_event/push_frame module API"
```

---

### Task 3: Web collector (ring buffers + snapshot)

**Files:**
- Create: `src/web/__init__.py`, `src/web/collector.py`
- Test: `tests/test_web_collector.py`

**Interfaces:**
- Produces: `class Collector(max_events=200, max_logs=500)` with `record(item: dict) -> None`, `snapshot() -> dict`, and read-only access via `snapshot()`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_collector.py
from web.collector import Collector


def _log(msg): return {"type": "log", "source": "recognizer", "message": msg}
def _event(me): return {"type": "event", "source": "recognizer", "is_me": me}
def _frame(b): return {"type": "frame", "source": "recognizer", "jpeg_b64": b}


def test_records_and_snapshots_by_type():
    c = Collector()
    c.record(_log("a"))
    c.record(_event(True))
    c.record(_frame("XX"))
    snap = c.snapshot()
    assert snap["type"] == "snapshot"
    assert snap["logs"] == [_log("a")]
    assert snap["events"] == [_event(True)]
    assert snap["frame"] == _frame("XX")


def test_latest_frame_only_keeps_newest():
    c = Collector()
    c.record(_frame("OLD"))
    c.record(_frame("NEW"))
    assert c.snapshot()["frame"]["jpeg_b64"] == "NEW"


def test_ring_buffers_respect_maxlen():
    c = Collector(max_events=2, max_logs=2)
    for i in range(5):
        c.record(_log(str(i)))
        c.record(_event(i % 2 == 0))
    snap = c.snapshot()
    assert [m["message"] for m in snap["logs"]] == ["3", "4"]
    assert len(snap["events"]) == 2


def test_unknown_type_ignored():
    c = Collector()
    c.record({"type": "bogus"})
    snap = c.snapshot()
    assert snap["logs"] == [] and snap["events"] == [] and snap["frame"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_collector.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'web'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/web/__init__.py
"""Web dashboard: telemetry collector + browser broadcaster."""
```

```python
# src/web/collector.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_collector.py -q`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/web/__init__.py src/web/collector.py tests/test_web_collector.py
git commit -m "feat: web collector ring buffers and snapshot"
```

---

### Task 4: Web FastAPI app (`/ingest`, `/ws`, `GET /`)

**Files:**
- Create: `src/web/app.py`, `src/web/static/index.html` (placeholder page for now — replaced in Task 9)
- Test: `tests/test_web_app.py`

**Interfaces:**
- Consumes: `Collector` (Task 3).
- Produces: `create_app(collector: Collector | None = None) -> FastAPI` with routes `POST /ingest`, `GET /healthz`, `GET /`, `WS /ws`; `class ConnectionManager` with `async connect(ws)`, `disconnect(ws)`, `async broadcast(item: dict)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_app.py
from fastapi.testclient import TestClient

from web.app import create_app
from web.collector import Collector


def _client():
    return TestClient(create_app(collector=Collector()))


def test_healthz():
    assert _client().get("/healthz").json()["status"] == "ok"


def test_ingest_updates_snapshot_via_ws():
    client = _client()
    client.post("/ingest", json={"type": "log", "source": "recognizer",
                                 "message": "hello"})
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["logs"][-1]["message"] == "hello"


def test_ws_receives_live_broadcast():
    client = _client()
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # snapshot first
        client.post("/ingest", json={"type": "event", "source": "recognizer",
                                     "is_me": True})
        live = ws.receive_json()
        assert live["type"] == "event" and live["is_me"] is True


def test_ingest_ignores_malformed():
    client = _client()
    r = client.post("/ingest", json={"nonsense": 1})
    assert r.status_code == 200


def test_root_serves_html():
    r = _client().get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'web.app'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/web/static/index.html
<!doctype html><html><head><meta charset="utf-8"><title>recognize-me</title></head>
<body><h1>recognize-me dashboard</h1><p>placeholder — replaced in Task 9</p></body></html>
```

```python
# src/web/app.py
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
        item = await request.json()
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


def _default_app():  # pragma: no cover - server entrypoint
    return create_app()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/web/app.py src/web/static/index.html tests/test_web_app.py
git commit -m "feat: web app with /ingest, /ws broadcast, and page serving"
```

---

### Task 5: Web container + compose + recognizer log wiring (logs-only end-to-end)

**Files:**
- Create: `compose/web.Dockerfile`
- Modify: `src/common/config.py`, `src/recognizer/app.py`, `compose/docker-compose.yml`, `Makefile`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `telemetry.configure` (Task 2).
- Produces: `Config` gains `telemetry_enabled: bool`, `web_ingest_url: str`, `web_port: int`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
import importlib

from common.config import load_config


def test_telemetry_defaults(monkeypatch):
    for k in ("TELEMETRY_ENABLED", "WEB_INGEST_URL", "WEB_PORT"):
        monkeypatch.delenv(k, raising=False)
    import common.config as cfg
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.telemetry_enabled is False
    assert c.web_ingest_url == "http://localhost:8960/ingest"
    assert c.web_port == 8960
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -q`
Expected: FAIL with `AttributeError: 'Config' object has no attribute 'telemetry_enabled'`

- [ ] **Step 3: Add config fields**

In `src/common/config.py`, add inside the `Config` dataclass (after the VLM block):

```python
    # Telemetry / dashboard (Slice: live dashboard)
    telemetry_enabled: bool = _bool("TELEMETRY_ENABLED", False)
    web_ingest_url: str = os.environ.get("WEB_INGEST_URL",
                                         "http://localhost:8960/ingest")
    web_port: int = _int("WEB_PORT", 8960)
```

- [ ] **Step 4: Run config test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -q`
Expected: PASS (1 passed)

- [ ] **Step 5: Wire telemetry into the recognizer**

In `src/recognizer/app.py`, at the top of `create_app` (after `config = config or load_config()`), add:

```python
    from common import telemetry
    telemetry.configure("recognizer", config.web_ingest_url, config.telemetry_enabled)
```

Replace the recognizer's `print(...)` calls (in `capture_loop.py`) with logging:

```python
# src/recognizer/capture_loop.py — replace the two print(...) lines
import logging
_log = logging.getLogger("recognizer")
# ... in _run(): except: _log.warning("capture loop stopped: %s", exc)
```

- [ ] **Step 6: Create the web Dockerfile**

```dockerfile
# compose/web.Dockerfile
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=uv_bin /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml .
RUN uv pip install --system --no-cache -r pyproject.toml
COPY src/ /app/src/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
CMD ["sh", "-c", "uvicorn web.app:create_app --factory --host 0.0.0.0 --port ${WEB_PORT:-8960}"]
```

- [ ] **Step 7: Add the web service + recognizer telemetry env to compose**

In `compose/docker-compose.yml`, add a `web` service:

```yaml
  # Live dashboard collector (:8960). Aggregates telemetry from all services.
  web:
    build:
      context: ..
      dockerfile: compose/web.Dockerfile
    image: recognize-me-web:latest
    container_name: recognize_me_web
    network_mode: "host"
    environment:
      - WEB_PORT=8960
```

And add to the `recognizer` service `environment:` list:

```yaml
      - TELEMETRY_ENABLED=${TELEMETRY_ENABLED:-0}
      - WEB_INGEST_URL=http://localhost:8960/ingest
```

- [ ] **Step 8: Add Makefile targets**

Append to `Makefile` (and add `build-web dashboard` to `.PHONY`):

```makefile
build-web:
	docker compose -f compose/docker-compose.yml build web

# Recognizer + web dashboard with telemetry on.
dashboard: build-recognizer build-web
	TELEMETRY_ENABLED=1 docker compose -f compose/docker-compose.yml up recognizer web
```

- [ ] **Step 9: Verify full suite + compose parse**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS (all)
Run: `env UID=$(id -u) GID=$(id -g) docker compose -f compose/docker-compose.yml config >/dev/null && echo OK`
Expected: `OK`

- [ ] **Step 10: Commit**

```bash
git add src/common/config.py src/recognizer/app.py src/recognizer/capture_loop.py \
        compose/web.Dockerfile compose/docker-compose.yml Makefile tests/test_config.py
git commit -m "feat: web container, telemetry config, recognizer log wiring (logs end-to-end)"
```

---

## Phase B — Recognition events

### Task 6: Recognizer pushes recognition events

**Files:**
- Modify: `src/recognizer/capture_loop.py`
- Test: `tests/test_capture_loop_telemetry.py`

**Interfaces:**
- Consumes: `telemetry.push_event` (Task 2), `Recognizer.process_frame` (existing).
- Produces: after each processed frame, the capture loop calls `push_event(pred)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_capture_loop_telemetry.py
import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop


class _Rec:
    def process_frame(self, frame):
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def test_capture_loop_pushes_event(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event",
                        lambda pred: pushed.append(pred))
    src = ArrayFrameSource([np.zeros((4, 4, 3), np.uint8)])
    loop = CaptureLoop(_Rec(), src, fps=0)
    loop._run()  # finite source: runs once then returns
    assert len(pushed) == 1 and pushed[0].is_me is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_telemetry.py -q`
Expected: FAIL (`AttributeError: module 'recognizer.capture_loop' has no attribute 'telemetry'`)

- [ ] **Step 3: Wire push_event into the loop**

In `src/recognizer/capture_loop.py`: add `from common import telemetry` at the top, and in `_run()` after `pred = self.recognizer.process_frame(frame)`:

```python
                pred = self.recognizer.process_frame(frame)
                telemetry.push_event(pred)
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_telemetry.py -q`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/recognizer/capture_loop.py tests/test_capture_loop_telemetry.py
git commit -m "feat: recognizer pushes recognition events as telemetry"
```

---

## Phase C — Live thumbnail

### Task 7: Frame throttle + recognizer pushes thumbnails

**Files:**
- Create: `src/recognizer/frame_throttle.py`
- Modify: `src/recognizer/capture_loop.py`
- Test: `tests/test_frame_throttle.py`

**Interfaces:**
- Produces: `class FrameThrottle(interval: float, clock=time.monotonic)` with `due() -> bool` (True at most once per `interval`); `encode_thumbnail(frame, width=240) -> str` (base64 JPEG).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_frame_throttle.py
import base64

import numpy as np

from recognizer.frame_throttle import FrameThrottle, encode_thumbnail


class _Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_throttle_allows_first_then_blocks_until_interval():
    clk = _Clock()
    thr = FrameThrottle(interval=1.0, clock=clk)
    assert thr.due() is True     # first call always due
    assert thr.due() is False    # same time -> blocked
    clk.t = 1.5
    assert thr.due() is True     # interval elapsed


def test_encode_thumbnail_returns_base64_jpeg():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    b64 = encode_thumbnail(frame, width=240)
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8"   # JPEG SOI marker
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_frame_throttle.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'recognizer.frame_throttle'`)

- [ ] **Step 3: Write minimal implementation**

```python
# src/recognizer/frame_throttle.py
"""Rate-limit thumbnails and encode them as base64 JPEG for telemetry."""
from __future__ import annotations

import base64
import time
from typing import Callable, Optional

import numpy as np


class FrameThrottle:
    def __init__(self, interval: float, clock: Callable[[], float] = time.monotonic):
        self.interval = interval
        self.clock = clock
        self._last: Optional[float] = None

    def due(self) -> bool:
        now = self.clock()
        if self._last is None or (now - self._last) >= self.interval:
            self._last = now
            return True
        return False


def encode_thumbnail(frame: np.ndarray, width: int = 240) -> str:
    import cv2

    h, w = frame.shape[:2]
    scale = width / float(w)
    small = cv2.resize(frame, (width, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", small)
    if not ok:
        raise RuntimeError("failed to encode thumbnail")
    return base64.b64encode(buf.tobytes()).decode("ascii")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_frame_throttle.py -q`
Expected: PASS (2 passed)

- [ ] **Step 5: Wire thumbnails into the loop**

In `src/recognizer/capture_loop.py`: import `from recognizer.frame_throttle import FrameThrottle, encode_thumbnail`; construct `self._thumb = FrameThrottle(interval=1.0)` in `__init__`; in `_run()` after `telemetry.push_event(pred)`:

```python
                if self._thumb.due():
                    try:
                        telemetry.push_frame(encode_thumbnail(frame))
                    except Exception:
                        pass  # skip a bad frame; never break the loop
```

- [ ] **Step 6: Run full suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS (all)

- [ ] **Step 7: Commit**

```bash
git add src/recognizer/frame_throttle.py src/recognizer/capture_loop.py tests/test_frame_throttle.py
git commit -m "feat: throttled base64 thumbnail push from recognizer"
```

---

## Phase D — VLM logs, frontend, wiring

### Task 8: VLM logs via telemetry

**Files:**
- Modify: `src/vlm/app.py`
- Test: `tests/test_vlm_app.py`

**Interfaces:**
- Consumes: `telemetry.configure` (Task 2), existing `create_app` (vlm).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_vlm_app.py
def test_vlm_configures_telemetry(monkeypatch):
    calls = {}
    import vlm.app as vlmapp
    monkeypatch.setattr(vlmapp, "_configure_telemetry",
                        lambda: calls.setdefault("configured", True))
    _client()  # building the app should configure telemetry
    assert calls.get("configured") is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_vlm_app.py -q`
Expected: FAIL (`AttributeError: module 'vlm.app' has no attribute '_configure_telemetry'`)

- [ ] **Step 3: Add telemetry configuration to the vlm app**

In `src/vlm/app.py`: add near the top-level imports and call it inside `create_app` before returning:

```python
def _configure_telemetry() -> None:
    from common import telemetry
    from common.config import load_config

    cfg = load_config()
    telemetry.configure("vlm", cfg.web_ingest_url, cfg.telemetry_enabled)
```

Inside `create_app`, right after `app = FastAPI(title="recognize-me vlm")`:

```python
    _configure_telemetry()
```

Replace the vlm `print(...)` calls with `logging.getLogger("vlm").info(...)` / `.warning(...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_vlm_app.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vlm/app.py tests/test_vlm_app.py
git commit -m "feat: vlm ships logs via telemetry"
```

---

### Task 9: Frontend dashboard (Layout A — three columns)

**Files:**
- Modify: `src/web/static/index.html` (full replacement)
- Test: `tests/test_web_app.py` (assert real markup is served)

**Interfaces:**
- Consumes: `WS /ws` message contract (`snapshot`, `log`, `event`, `frame`).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_web_app.py
def test_root_page_has_dashboard_markup():
    html = _client().get("/").text
    assert 'id="camera"' in html
    assert 'id="events"' in html
    assert 'id="logs"' in html
    assert "/ws" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py::test_root_page_has_dashboard_markup -q`
Expected: FAIL (placeholder page has no `id="camera"`)

- [ ] **Step 3: Write the dashboard page**

```html
<!-- src/web/static/index.html -->
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>recognize-me dashboard</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font-family:system-ui,sans-serif; background:#141414; color:#ddd; }
  header { padding:8px 14px; background:#1e1e1e; border-bottom:1px solid #333;
           display:flex; gap:12px; align-items:center; }
  #conn { font-size:12px; padding:2px 8px; border-radius:10px; background:#733; }
  #conn.ok { background:#373; }
  .grid { display:grid; grid-template-columns:260px 1fr 1fr; gap:10px; padding:10px;
          height:calc(100vh - 46px); box-sizing:border-box; }
  .pane { background:#1b1b1b; border:1px solid #303030; border-radius:8px;
          display:flex; flex-direction:column; overflow:hidden; }
  .pane h2 { font-size:12px; text-transform:uppercase; letter-spacing:.05em;
             margin:0; padding:8px 10px; color:#999; border-bottom:1px solid #2a2a2a; }
  .body { overflow:auto; padding:8px 10px; font-size:13px; }
  #cam { width:100%; background:#000; border-radius:4px; }
  #status { font-size:20px; font-weight:700; padding:8px 10px; text-align:center; }
  .me { color:#7fdca0; } .notme { color:#e88; } .noface { color:#888; }
  .ev { padding:4px 0; border-bottom:1px solid #262626; }
  .ev .desc { color:#8cd; font-style:italic; }
  .log { font-family:monospace; font-size:12px; white-space:pre-wrap; padding:1px 0; }
  .src-recognizer { color:#9cf; } .src-vlm { color:#fc9; } .src-web { color:#9f9; }
  .lvl-WARNING { color:#fd7; } .lvl-ERROR { color:#f88; }
</style>
</head>
<body>
<header>
  <strong>recognize-me</strong>
  <span id="conn">connecting…</span>
</header>
<div class="grid">
  <div class="pane">
    <h2>Camera</h2>
    <div class="body">
      <img id="camera" alt="camera" />
      <div id="status" class="noface">—</div>
    </div>
  </div>
  <div class="pane">
    <h2>Recognition feed</h2>
    <div class="body" id="events"></div>
  </div>
  <div class="pane">
    <h2>Logs (recognizer · vlm · web)</h2>
    <div class="body" id="logs"></div>
  </div>
</div>
<script>
const camera = document.getElementById('camera');
const statusEl = document.getElementById('status');
const eventsEl = document.getElementById('events');
const logsEl = document.getElementById('logs');
const conn = document.getElementById('conn');

function fmtTime(ts){ return new Date((ts||0)*1000).toLocaleTimeString(); }

function setStatus(ev){
  if(!ev.has_face){ statusEl.className='noface'; statusEl.textContent='no face'; return; }
  if(ev.is_me){ statusEl.className='me'; statusEl.textContent='ME ✓  '+ (ev.confidence??'').toFixed?.(2); }
  else { statusEl.className='notme'; statusEl.textContent='not me'; }
}
function addEvent(ev){
  setStatus(ev);
  const d=document.createElement('div'); d.className='ev';
  const who = ev.has_face ? (ev.is_me?'ME':'not me') : 'no face';
  d.innerHTML = '<span>'+fmtTime(ev.ts)+' · '+who+' ('+(ev.confidence??0).toFixed(2)+')</span>';
  if(ev.description){ const s=document.createElement('div'); s.className='desc'; s.textContent=ev.description; d.appendChild(s); }
  eventsEl.prepend(d);
  while(eventsEl.childElementCount>200) eventsEl.lastChild.remove();
}
function addLog(l){
  const d=document.createElement('div');
  d.className='log src-'+(l.source||'')+' lvl-'+(l.level||'');
  d.textContent=fmtTime(l.ts)+' ['+(l.source||'?')+'] '+(l.message||'');
  logsEl.appendChild(d);
  while(logsEl.childElementCount>500) logsEl.firstChild.remove();
  logsEl.scrollTop=logsEl.scrollHeight;
}
function setFrame(f){ if(f&&f.jpeg_b64) camera.src='data:image/jpeg;base64,'+f.jpeg_b64; }
function apply(msg){
  if(msg.type==='snapshot'){
    (msg.logs||[]).forEach(addLog);
    (msg.events||[]).slice().reverse().forEach(addEvent);
    setFrame(msg.frame);
  } else if(msg.type==='event') addEvent(msg);
  else if(msg.type==='log') addLog(msg);
  else if(msg.type==='frame') setFrame(msg);
}
function connect(){
  const ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws');
  ws.onopen=()=>{ conn.textContent='connected'; conn.className='ok'; };
  ws.onmessage=(e)=>apply(JSON.parse(e.data));
  ws.onclose=()=>{ conn.textContent='disconnected — retrying'; conn.className=''; setTimeout(connect,1500); };
  ws.onerror=()=>ws.close();
}
connect();
</script>
</body>
</html>
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: PASS (all web app tests)

- [ ] **Step 5: Commit**

```bash
git add src/web/static/index.html tests/test_web_app.py
git commit -m "feat: three-column dashboard frontend (layout A)"
```

---

### Task 10: End-to-end verification + docs

**Files:**
- Modify: `.ai/commands.md` (document the dashboard target)

- [ ] **Step 1: Full test suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS (all)

- [ ] **Step 2: Compose config with all services**

Run: `env UID=$(id -u) GID=$(id -g) docker compose -f compose/docker-compose.yml --profile tools config --services`
Expected: includes `web` alongside `recognizer vlm eval enroll vision-analyzer`

- [ ] **Step 3: Manual e2e (requires camera + enrolled artifact)**

Run: `make dashboard`
Then open `http://localhost:8960/` — verify: logs stream in all three colors as services start; on camera, the recognition feed updates and the status shows `ME ✓`; the camera pane shows a live thumbnail (~1/s). Stopping `web` alone must not disturb the recognizer.

- [ ] **Step 4: Document the command**

In `.ai/commands.md`, under the pipeline table, add:

```markdown
| `make dashboard` | Recognizer + web dashboard on :8960 (live logs/events/thumbnail) |
```

- [ ] **Step 5: Commit**

```bash
git add .ai/commands.md
git commit -m "docs: document the dashboard command"
```

---

## Notes for the implementer

- The recognizer only emits telemetry when `TELEMETRY_ENABLED=1` (set by `make dashboard`); with it off, the pipeline behaves exactly as before.
- `telemetry.configure` installs a root-logger handler, so any `logging` call in a configured service is shipped. Keep using module loggers (`logging.getLogger("recognizer")`), not `print`.
- **Descriptions in the feed:** `Prediction` carries no description, so `push_event`'s
  `description` field is `null` in v1 and the VLM's sentences surface in the **logs pane**
  (the vlm logs them in Task 8). The frontend already hides the description line when it's
  absent. To also show descriptions inline in the event feed, add a small follow-up: give
  `push_event(pred, description=None)` a second arg and pass `self.recognizer.description`
  from the capture loop. Left out of v1 to keep the event path a pure function of `pred`.
- The web service's own logs flow through the same handler (it calls `configure` implicitly only if you add it; for v1 the web service's logs are optional — the recognizer and vlm are the primary sources). If you want web self-logs, call `telemetry.configure("web", "http://localhost:8960/ingest", True)` in `web.app.create_app`, guarded so `/ingest` handling does not log at INFO (avoid the feedback loop).
