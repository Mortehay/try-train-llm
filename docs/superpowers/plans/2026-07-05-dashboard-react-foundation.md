# Dashboard React Foundation (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate the telemetry dashboard from vanilla JS to React + TypeScript (Vite, Tailwind v4), served by the existing FastAPI `web` service via a multi-stage Docker build, at feature/visual parity with no backend contract changes.

**Architecture:** The React app lives in `src/web/frontend/` and is built with Vite. A single `useTelemetrySocket` hook owns the `/ws` connection (snapshot + live `event`/`log`/`frame`, bounded buffers, reconnect); four dumb components render its output. FastAPI serves the built `dist/` bundle (or a placeholder shell when unbuilt). A Node stage in `web.Dockerfile` builds the bundle; the runtime image stays pure Python.

**Tech Stack:** React 19 + TypeScript, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`), Vitest + React Testing Library (jsdom), FastAPI (unchanged), Docker multi-stage.

## Global Constraints

- **No backend contract change:** `src/web/collector.py`, `/ingest`, `/ws`, and `src/common/telemetry.py` senders are untouched. Only how `/` is served changes.
- **No Node.js in the runtime image:** Node is a build-only stage; the final image is `python:3.12-slim`.
- **Feature/visual parity:** same 3-pane grid (camera+status, recognition feed, logs), same dark theme and accent colors, snapshot-on-connect, auto-reconnect, connection badge. No new features.
- **WS message shapes (verbatim from `common/telemetry.py`):** `event` = `{type,ts,source,is_me,confidence,distance,has_face,description}`; `log` = `{type,ts,source,level,message}`; `frame` = `{type,ts,source,jpeg_b64}`; `snapshot` = `{type,events,logs,frame}`.
- **Buffer caps mirror the collector:** events ≤ 200, logs ≤ 500.
- **Port:** web service stays on `:8960`.
- **Pin every JS dependency** to a concrete version in `package.json`; commit `package-lock.json` for reproducible `npm ci` in Docker.
- **Tailwind v4** via `@tailwindcss/vite` + `@import "tailwindcss";` — no `tailwind.config.js`, no PostCSS config.
- **One deliberate test change:** delete `tests/test_web_app.py::test_root_page_has_dashboard_markup`; its DOM guarantee moves to frontend component tests.
- **Environment note:** Tasks 2–5 require network access for `npm install`/`npm ci`. If npm/registry is unreachable, that is an environment blocker to surface, not a code problem.

---

### Task 1: Backend serves the built SPA or a placeholder shell

**Files:**
- Modify: `src/web/app.py` (replace the `/` route and static serving)
- Test: `tests/test_web_app.py`

**Interfaces:**
- Consumes: `web.collector.Collector` (unchanged).
- Produces: `create_app(collector=None, frontend_dist: Optional[Path]=None) -> FastAPI`. When `frontend_dist/index.html` exists it is served (SPA); otherwise `/` returns a placeholder shell containing `id="root"`. `_FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"` is the default.

- [ ] **Step 1: Update the backend tests**

Edit `tests/test_web_app.py`. Replace the whole file with:

```python
from pathlib import Path

from fastapi.testclient import TestClient

from web.app import create_app
from web.collector import Collector

# A path guaranteed not to contain a built bundle, so serving is deterministic
# regardless of whether a developer built dist/ locally.
_NO_DIST = Path("/nonexistent-frontend-dist-xyz")


def _client(frontend_dist: Path = _NO_DIST):
    return TestClient(create_app(collector=Collector(), frontend_dist=frontend_dist))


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


def test_ingest_ignores_non_json_body():
    client = _client()
    r = client.post("/ingest", content=b"not-json-at-all",
                    headers={"content-type": "application/json"})
    assert r.status_code == 200
    r2 = client.post("/ingest", content=b"",
                     headers={"content-type": "application/json"})
    assert r2.status_code == 200


def test_root_serves_html():
    r = _client().get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_root_serves_placeholder_shell_when_unbuilt():
    html = _client().get("/").text
    assert 'id="root"' in html
    assert "web-dev" in html or "build-web" in html


def test_root_serves_built_index_when_present(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><html><body>BUILT SPA</body></html>")
    client = TestClient(create_app(collector=Collector(), frontend_dist=dist))
    r = client.get("/")
    assert r.status_code == 200 and "BUILT SPA" in r.text
```

(This deletes `test_root_page_has_dashboard_markup` and adds the two branch tests.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: FAIL — `create_app()` has no `frontend_dist` parameter (TypeError), and the placeholder/built-index tests fail.

- [ ] **Step 3: Rewrite `src/web/app.py`**

Replace the entire file with:

```python
"""FastAPI collector: ingest telemetry, broadcast to browser websockets, serve the SPA."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from web.collector import Collector

_FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"
_ALLOWED = {"log", "event", "frame"}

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

    async def broadcast(self, item: dict) -> None:
        dead = []
        for ws in list(self._sockets):
            try:
                await ws.send_json(item)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


def create_app(collector: Optional[Collector] = None,
               frontend_dist: Optional[Path] = None) -> FastAPI:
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: PASS (8 passed).
Then the full suite: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 5: Commit**

```bash
git add src/web/app.py tests/test_web_app.py
git commit -m "feat(web): serve built SPA or placeholder shell; move DOM assertions to frontend"
```

---

### Task 2: Frontend scaffold — Vite + React + TS + Tailwind + Vitest

**Files:**
- Create: `src/web/frontend/package.json`, `.../tsconfig.json`, `.../tsconfig.node.json`, `.../vite.config.ts`, `.../index.html`, `.../src/main.tsx`, `.../src/App.tsx`, `.../src/index.css`, `.../src/test/setup.ts`, `.../src/__tests__/App.test.tsx`
- Modify: `.gitignore`

**Interfaces:**
- Produces: a buildable frontend project with `npm run build` → `src/web/frontend/dist/` and `npm test` (Vitest) green. A minimal `App` default export rendering the header text `recognize-me`. Later tasks add the hook and panes.

- [ ] **Step 1: Add gitignore entries**

Append to `.gitignore`:

```gitignore

# Frontend build artifacts
src/web/frontend/node_modules/
src/web/frontend/dist/
```

- [ ] **Step 2: Create `package.json`**

`src/web/frontend/package.json`:

```json
{
  "name": "recognize-me-dashboard",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc --noEmit && vite build",
    "preview": "vite preview",
    "test": "vitest run"
  },
  "dependencies": {
    "react": "19.0.0",
    "react-dom": "19.0.0"
  },
  "devDependencies": {
    "@tailwindcss/vite": "4.0.0",
    "@testing-library/jest-dom": "6.6.3",
    "@testing-library/react": "16.2.0",
    "@types/react": "19.0.8",
    "@types/react-dom": "19.0.3",
    "@vitejs/plugin-react": "4.3.4",
    "jsdom": "26.0.0",
    "tailwindcss": "4.0.0",
    "typescript": "5.7.3",
    "vite": "6.0.7",
    "vitest": "3.0.4"
  }
}
```

Note: these are concrete pins. If a specific pin is unavailable in the registry, install the nearest patch and let `package-lock.json` record it — do not switch major versions.

- [ ] **Step 3: Create the TypeScript configs**

`src/web/frontend/tsconfig.json`:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "useDefineForClassFields": true,
    "lib": ["ES2022", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "moduleDetection": "force",
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true
  },
  "include": ["src", "vite.config.ts"]
}
```

- [ ] **Step 4: Create `vite.config.ts`**

`src/web/frontend/vite.config.ts`:

```ts
/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "./",
  build: { outDir: "dist" },
  server: {
    proxy: {
      "/ingest": "http://localhost:8960",
      "/ws": { target: "http://localhost:8960", ws: true },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
```

- [ ] **Step 5: Create the entry HTML, CSS, and mount**

`src/web/frontend/index.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>recognize-me dashboard</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

`src/web/frontend/src/index.css`:

```css
@import "tailwindcss";
```

`src/web/frontend/src/main.tsx`:

```tsx
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
```

- [ ] **Step 6: Create the minimal `App` (no hook yet)**

`src/web/frontend/src/App.tsx`:

```tsx
export default function App() {
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <header className="flex items-center gap-3 px-[14px] py-[8px] bg-[#1e1e1e] border-b border-[#333]">
        <strong>recognize-me</strong>
      </header>
    </div>
  );
}
```

- [ ] **Step 7: Create the test setup and a smoke test**

`src/web/frontend/src/test/setup.ts`:

```ts
import "@testing-library/jest-dom/vitest";
```

`src/web/frontend/src/__tests__/App.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "../App";

describe("App", () => {
  it("renders the app title", () => {
    render(<App />);
    expect(screen.getByText("recognize-me")).toBeInTheDocument();
  });
});
```

- [ ] **Step 8: Install, build, and test**

Run:
```bash
cd src/web/frontend && npm install && npm run build && npm test
```
Expected: `npm install` generates `package-lock.json`; `npm run build` type-checks and writes `dist/`; `npm test` → 1 passed.

- [ ] **Step 9: Commit** (do NOT stage `node_modules/` or `dist/` — they are gitignored)

```bash
git add .gitignore src/web/frontend/package.json src/web/frontend/package-lock.json \
        src/web/frontend/tsconfig.json src/web/frontend/vite.config.ts \
        src/web/frontend/index.html src/web/frontend/src/
git commit -m "feat(web): scaffold React+TS+Vite+Tailwind frontend with Vitest"
```

---

### Task 3: WS contract types + `useTelemetrySocket` hook

**Files:**
- Create: `src/web/frontend/src/types.ts`, `.../src/format.ts`, `.../src/hooks/useTelemetrySocket.ts`
- Test: `src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts`

**Interfaces:**
- Produces:
  - `types.ts`: `Prediction`, `LogItem`, `FrameItem`, `Snapshot`, `WsMessage`, `ConnStatus` (`"connecting" | "connected" | "disconnected"`).
  - `useTelemetrySocket(makeSocket?: (url: string) => WebSocket): { status: ConnStatus; events: Prediction[]; logs: LogItem[]; frame: FrameItem | null }`. `events` newest-first capped 200; `logs` oldest-first capped 500. Default `makeSocket` opens `ws(s)://<host>/ws`.
  - `format.ts`: `fmtTime(ts: number): string`.

- [ ] **Step 1: Create the types**

`src/web/frontend/src/types.ts`:

```ts
export type ConnStatus = "connecting" | "connected" | "disconnected";

export interface Prediction {
  type: "event";
  ts: number;
  source: string;
  has_face: boolean;
  is_me: boolean;
  confidence: number;
  distance: number;
  description?: string | null;
}

export interface LogItem {
  type: "log";
  ts: number;
  source: string;
  level: string;
  message: string;
}

export interface FrameItem {
  type: "frame";
  ts: number;
  source: string;
  jpeg_b64: string;
}

export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
}

export type WsMessage = Prediction | LogItem | FrameItem | Snapshot;
```

- [ ] **Step 2: Create the time formatter**

`src/web/frontend/src/format.ts`:

```ts
export function fmtTime(ts: number): string {
  return new Date((ts || 0) * 1000).toLocaleTimeString();
}
```

- [ ] **Step 3: Write the failing hook tests**

`src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts`:

```ts
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useTelemetrySocket } from "../useTelemetrySocket";

class FakeSocket {
  onopen: ((e?: unknown) => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  send(): void {}
  close(): void {
    this.closed = true;
  }
  emit(msg: unknown): void {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }
}

function setup() {
  const sockets: FakeSocket[] = [];
  const make = (): WebSocket => {
    const s = new FakeSocket();
    sockets.push(s);
    return s as unknown as WebSocket;
  };
  const view = renderHook(() => useTelemetrySocket(make));
  return { view, sockets };
}

function ev(ts: number, over: Partial<Record<string, unknown>> = {}) {
  return {
    type: "event", ts, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over,
  };
}

afterEach(() => {
  vi.useRealTimers();
});

describe("useTelemetrySocket", () => {
  it("starts in connecting and turns connected on open", () => {
    const { view, sockets } = setup();
    expect(view.result.current.status).toBe("connecting");
    act(() => sockets[0].onopen?.());
    expect(view.result.current.status).toBe("connected");
  });

  it("populates state from a snapshot, newest event first", () => {
    const { view, sockets } = setup();
    act(() => sockets[0].emit({
      type: "snapshot",
      events: [ev(1), ev(2)],
      logs: [{ type: "log", ts: 1, source: "web", level: "INFO", message: "a" }],
      frame: { type: "frame", ts: 3, source: "recognizer", jpeg_b64: "AAA" },
    }));
    expect(view.result.current.events.map((e) => e.ts)).toEqual([2, 1]);
    expect(view.result.current.logs).toHaveLength(1);
    expect(view.result.current.frame?.jpeg_b64).toBe("AAA");
  });

  it("prepends live events and caps at 200", () => {
    const { view, sockets } = setup();
    act(() => {
      for (let i = 0; i < 205; i++) sockets[0].emit(ev(i));
    });
    expect(view.result.current.events).toHaveLength(200);
    expect(view.result.current.events[0].ts).toBe(204); // newest first
  });

  it("appends live logs and caps at 500", () => {
    const { view, sockets } = setup();
    act(() => {
      for (let i = 0; i < 505; i++) {
        sockets[0].emit({ type: "log", ts: i, source: "web", level: "INFO", message: `m${i}` });
      }
    });
    const logs = view.result.current.logs;
    expect(logs).toHaveLength(500);
    expect(logs[logs.length - 1].message).toBe("m504"); // newest last
  });

  it("reconnects after close, opening a new socket", () => {
    vi.useFakeTimers();
    const { sockets } = setup();
    act(() => sockets[0].onclose?.());
    act(() => vi.advanceTimersByTime(2000));
    expect(sockets.length).toBe(2);
  });

  it("closes the socket on unmount and ignores later messages", () => {
    const { view, sockets } = setup();
    view.unmount();
    expect(sockets[0].closed).toBe(true);
    expect(() => sockets[0].emit(ev(9))).not.toThrow();
  });
});
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `cd src/web/frontend && npx vitest run src/hooks`
Expected: FAIL — `useTelemetrySocket` does not exist.

- [ ] **Step 5: Implement the hook**

`src/web/frontend/src/hooks/useTelemetrySocket.ts`:

```ts
import { useEffect, useState } from "react";
import type {
  ConnStatus,
  FrameItem,
  LogItem,
  Prediction,
  WsMessage,
} from "../types";

const MAX_EVENTS = 200;
const MAX_LOGS = 500;
const BACKOFF_MS = [1000, 1500, 2500, 4000, 6000, 10000];

export function wsUrl(): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws`;
}

export interface TelemetryState {
  status: ConnStatus;
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
}

export function useTelemetrySocket(
  makeSocket?: (url: string) => WebSocket,
): TelemetryState {
  const [status, setStatus] = useState<ConnStatus>("connecting");
  const [events, setEvents] = useState<Prediction[]>([]);
  const [logs, setLogs] = useState<LogItem[]>([]);
  const [frame, setFrame] = useState<FrameItem | null>(null);

  useEffect(() => {
    // Resolve the default INSIDE the effect. A default parameter would be a
    // fresh function identity each render, re-triggering this effect (and
    // reconnecting the socket) on every render.
    const make = makeSocket ?? ((url: string) => new WebSocket(url));
    let socket: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let disposed = false;

    const apply = (msg: WsMessage) => {
      switch (msg.type) {
        case "snapshot":
          setEvents((msg.events ?? []).slice(-MAX_EVENTS).reverse());
          setLogs((msg.logs ?? []).slice(-MAX_LOGS));
          setFrame(msg.frame ?? null);
          break;
        case "event":
          setEvents((prev) => [msg, ...prev].slice(0, MAX_EVENTS));
          break;
        case "log":
          setLogs((prev) => [...prev, msg].slice(-MAX_LOGS));
          break;
        case "frame":
          setFrame(msg);
          break;
      }
    };

    const connect = () => {
      if (disposed) return;
      setStatus("connecting");
      socket = make(wsUrl());
      socket.onopen = () => {
        if (disposed) return;
        attempt = 0;
        setStatus("connected");
      };
      socket.onmessage = (e: MessageEvent) => {
        if (disposed) return;
        let msg: WsMessage;
        try {
          msg = JSON.parse(e.data as string) as WsMessage;
        } catch {
          return;
        }
        if (msg && typeof msg.type === "string") apply(msg);
      };
      socket.onclose = () => {
        if (disposed) return;
        setStatus("disconnected");
        const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
        attempt += 1;
        retryTimer = setTimeout(connect, delay);
      };
      socket.onerror = () => {
        socket?.close();
      };
    };

    connect();

    return () => {
      disposed = true;
      if (retryTimer) clearTimeout(retryTimer);
      if (socket) {
        socket.onclose = null; // prevent reconnect on intentional close
        socket.close();
      }
    };
  }, [makeSocket]);

  return { status, events, logs, frame };
}
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd src/web/frontend && npx vitest run src/hooks`
Expected: PASS (6 passed).

- [ ] **Step 7: Commit**

```bash
git add src/web/frontend/src/types.ts src/web/frontend/src/format.ts \
        src/web/frontend/src/hooks/
git commit -m "feat(web): typed WS contract + useTelemetrySocket hook"
```

---

### Task 4: Parity components + App wiring + Tailwind styling

**Files:**
- Create: `src/web/frontend/src/components/Pane.tsx`, `.../Header.tsx`, `.../CameraPane.tsx`, `.../EventsPane.tsx`, `.../LogsPane.tsx`
- Modify: `src/web/frontend/src/App.tsx`
- Delete: `src/web/static/index.html` (replaced by the React app)
- Test: `src/web/frontend/src/components/__tests__/panes.test.tsx`

**Interfaces:**
- Consumes: `useTelemetrySocket` (Task 3), `Prediction`/`LogItem`/`FrameItem`/`ConnStatus` (Task 3), `fmtTime` (Task 3).
- Produces: `Header({status})`, `CameraPane({frame, latest})`, `EventsPane({events})`, `LogsPane({logs})`, `Pane({title, children, bodyRef?})`; `App` composes them via the hook.

Parity color reference (from the old `src/web/static/index.html`): body bg `#141414` text `#ddd`; header bg `#1e1e1e` border `#333`; badge connected `#373`, otherwise `#733`; pane bg `#1b1b1b` border `#303030`; pane title `#999` border `#2a2a2a`; status ME `#7fdca0`, not-me `#e88`, no-face `#888`; event separator `#262626`, description `#8cd` italic; log source colors recognizer `#9cf` / vlm `#fc9` / web `#9f9`; log level WARNING `#fd7` / ERROR `#f88`; grid `260px 1fr 1fr`, gap/padding `10px`, body height `calc(100vh - 46px)`.

- [ ] **Step 1: Write the failing component tests**

`src/web/frontend/src/components/__tests__/panes.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Header } from "../Header";
import { CameraPane } from "../CameraPane";
import { EventsPane } from "../EventsPane";
import { LogsPane } from "../LogsPane";
import type { FrameItem, LogItem, Prediction } from "../../types";

function pred(over: Partial<Prediction> = {}): Prediction {
  return {
    type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.91, distance: 0.1, description: null, ...over,
  };
}

describe("Header", () => {
  it("shows connected state", () => {
    render(<Header status="connected" />);
    expect(screen.getByText("connected")).toBeInTheDocument();
  });
  it("shows a retrying state when disconnected", () => {
    render(<Header status="disconnected" />);
    expect(screen.getByText(/retrying/)).toBeInTheDocument();
  });
});

describe("CameraPane", () => {
  it("renders ME with confidence", () => {
    render(<CameraPane frame={null} latest={pred()} />);
    expect(screen.getByText(/ME/)).toHaveTextContent("0.91");
  });
  it("renders not me", () => {
    render(<CameraPane frame={null} latest={pred({ is_me: false })} />);
    expect(screen.getByText("not me")).toBeInTheDocument();
  });
  it("renders no face", () => {
    render(<CameraPane frame={null} latest={pred({ has_face: false, is_me: false })} />);
    expect(screen.getByText("no face")).toBeInTheDocument();
  });
  it("shows the frame image when present", () => {
    const frame: FrameItem = { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA" };
    render(<CameraPane frame={frame} latest={null} />);
    expect(screen.getByAltText("camera")).toHaveAttribute(
      "src", "data:image/jpeg;base64,AAA");
  });
});

describe("EventsPane", () => {
  it("renders an event row and its description", () => {
    render(<EventsPane events={[pred({ description: "a person waving" })]} />);
    expect(screen.getByText(/ME/)).toBeInTheDocument();
    expect(screen.getByText("a person waving")).toBeInTheDocument();
  });
});

describe("LogsPane", () => {
  it("renders a log line with its message", () => {
    const log: LogItem = { type: "log", ts: 1, source: "vlm", level: "WARNING", message: "slow" };
    render(<LogsPane logs={[log]} />);
    expect(screen.getByText(/\[vlm\] slow/)).toBeInTheDocument();
  });
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd src/web/frontend && npx vitest run src/components`
Expected: FAIL — the components do not exist.

- [ ] **Step 3: Create the shared `Pane`**

`src/web/frontend/src/components/Pane.tsx`:

```tsx
import type { ReactNode, Ref } from "react";

export function Pane({
  title,
  children,
  bodyRef,
}: {
  title: string;
  children: ReactNode;
  bodyRef?: Ref<HTMLDivElement>;
}) {
  return (
    <div className="bg-[#1b1b1b] border border-[#303030] rounded-[8px] flex flex-col overflow-hidden">
      <h2 className="text-xs uppercase tracking-[.05em] m-0 px-[10px] py-[8px] text-[#999] border-b border-[#2a2a2a]">
        {title}
      </h2>
      <div ref={bodyRef} className="overflow-auto px-[10px] py-[8px] text-[13px]">
        {children}
      </div>
    </div>
  );
}
```

- [ ] **Step 4: Create `Header`**

`src/web/frontend/src/components/Header.tsx`:

```tsx
import type { ConnStatus } from "../types";

const LABEL: Record<ConnStatus, string> = {
  connecting: "connecting…",
  connected: "connected",
  disconnected: "disconnected — retrying",
};

export function Header({ status }: { status: ConnStatus }) {
  const connected = status === "connected";
  return (
    <header className="flex items-center gap-3 px-[14px] py-[8px] bg-[#1e1e1e] border-b border-[#333]">
      <strong>recognize-me</strong>
      <span
        role="status"
        className={`text-xs px-2 py-[2px] rounded-[10px] ${connected ? "bg-[#373]" : "bg-[#733]"}`}
      >
        {LABEL[status]}
      </span>
    </header>
  );
}
```

- [ ] **Step 5: Create `CameraPane`**

`src/web/frontend/src/components/CameraPane.tsx`:

```tsx
import type { FrameItem, Prediction } from "../types";
import { Pane } from "./Pane";

function statusView(latest: Prediction | null): { cls: string; text: string } {
  if (!latest) return { cls: "text-[#888]", text: "—" };
  if (!latest.has_face) return { cls: "text-[#888]", text: "no face" };
  if (latest.is_me) return { cls: "text-[#7fdca0]", text: `ME ✓  ${latest.confidence.toFixed(2)}` };
  return { cls: "text-[#e88]", text: "not me" };
}

export function CameraPane({
  frame,
  latest,
}: {
  frame: FrameItem | null;
  latest: Prediction | null;
}) {
  const s = statusView(latest);
  return (
    <Pane title="Camera">
      <img
        className="w-full bg-black rounded-[4px]"
        alt="camera"
        src={frame ? `data:image/jpeg;base64,${frame.jpeg_b64}` : undefined}
      />
      <div className={`text-[20px] font-bold px-[10px] py-[8px] text-center ${s.cls}`}>
        {s.text}
      </div>
    </Pane>
  );
}
```

- [ ] **Step 6: Create `EventsPane`**

`src/web/frontend/src/components/EventsPane.tsx`:

```tsx
import type { Prediction } from "../types";
import { fmtTime } from "../format";
import { Pane } from "./Pane";

function who(ev: Prediction): string {
  return ev.has_face ? (ev.is_me ? "ME" : "not me") : "no face";
}

export function EventsPane({ events }: { events: Prediction[] }) {
  return (
    <Pane title="Recognition feed">
      {events.map((ev, i) => (
        <div key={`${ev.ts}-${i}`} className="py-[4px] border-b border-[#262626]">
          <span>
            {fmtTime(ev.ts)} · {who(ev)} ({(ev.confidence ?? 0).toFixed(2)})
          </span>
          {ev.description ? (
            <div className="text-[#8cd] italic">{ev.description}</div>
          ) : null}
        </div>
      ))}
    </Pane>
  );
}
```

- [ ] **Step 7: Create `LogsPane`**

`src/web/frontend/src/components/LogsPane.tsx`:

```tsx
import { useEffect, useRef } from "react";
import type { LogItem } from "../types";
import { fmtTime } from "../format";
import { Pane } from "./Pane";

const SRC_CLASS: Record<string, string> = {
  recognizer: "text-[#9cf]",
  vlm: "text-[#fc9]",
  web: "text-[#9f9]",
};
const LVL_CLASS: Record<string, string> = {
  WARNING: "text-[#fd7]",
  ERROR: "text-[#f88]",
};

export function LogsPane({ logs }: { logs: LogItem[] }) {
  const bodyRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = bodyRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [logs]);
  return (
    <Pane title="Logs (recognizer · vlm · web)" bodyRef={bodyRef}>
      {logs.map((l, i) => (
        <div
          key={`${l.ts}-${i}`}
          className={`font-mono text-[12px] whitespace-pre-wrap py-[1px] ${SRC_CLASS[l.source] ?? ""} ${LVL_CLASS[l.level] ?? ""}`}
        >
          {fmtTime(l.ts)} [{l.source || "?"}] {l.message || ""}
        </div>
      ))}
    </Pane>
  );
}
```

- [ ] **Step 8: Wire `App` to the hook and the panes**

Replace `src/web/frontend/src/App.tsx` with:

```tsx
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { Header } from "./components/Header";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";

export default function App() {
  const { status, events, logs, frame } = useTelemetrySocket();
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status} />
      <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px)] box-border">
        <CameraPane frame={frame} latest={latest} />
        <EventsPane events={events} />
        <LogsPane logs={logs} />
      </div>
    </div>
  );
}
```

- [ ] **Step 9: Update the App smoke test for the WebSocket**

`App` now calls `useTelemetrySocket`, which uses the global `WebSocket` in jsdom (absent by default). Add a minimal global stub so the smoke test still mounts. Append to `src/web/frontend/src/test/setup.ts`:

```ts
class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  onopen: ((e?: unknown) => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  readyState = MockWebSocket.OPEN;
  constructor(public url: string) {}
  send(): void {}
  close(): void {
    this.readyState = MockWebSocket.CLOSED;
  }
}
// jsdom has no WebSocket; provide a no-op so components using the hook mount.
(globalThis as unknown as { WebSocket: unknown }).WebSocket = MockWebSocket;
```

- [ ] **Step 10: Delete the old vanilla dashboard**

```bash
git rm src/web/static/index.html
```
(The `src/web/static/` directory may now be empty; that is fine — nothing references it.)

- [ ] **Step 11: Run frontend tests and build**

Run: `cd src/web/frontend && npm test && npm run build`
Expected: all test files pass (App smoke + hook + panes); `npm run build` type-checks and writes `dist/`.

- [ ] **Step 12: Commit**

```bash
# Step 10 already staged the static/index.html deletion; this adds the new/modified files.
git add src/web/frontend/src/
git commit -m "feat(web): parity dashboard components + App wiring in React/Tailwind"
```

---

### Task 5: Multi-stage Docker build, dockerignore, Makefile targets

**Files:**
- Modify: `compose/web.Dockerfile` (add Node build stage)
- Create: `.dockerignore`
- Modify: `Makefile` (add `web-dev`, `web-test`; extend `.PHONY`)

**Interfaces:**
- Consumes: `src/web/frontend/` (Task 2–4), the SPA-serving `app.py` (Task 1).
- Produces: a `recognize-me-web:latest` image whose `/app/src/web/frontend/dist/` holds the built bundle and whose runtime layer has no Node; `make web-test` runs Vitest; `make web-dev` runs the Vite dev server.

- [ ] **Step 1: Create `.dockerignore`**

`.dockerignore` at repo root (keeps host build artifacts out of the build context so the Node stage builds fresh and the Python `COPY src/` cannot drag in local `node_modules`/`dist`):

```dockerignore
**/__pycache__/
**/*.pyc
.git/
.venv/
venv/
src/web/frontend/node_modules/
src/web/frontend/dist/
workspace/
models/
```

- [ ] **Step 2: Rewrite `compose/web.Dockerfile` as multi-stage**

```dockerfile
# Live dashboard collector. A Node stage builds the React (Vite) bundle; the
# runtime image is pure Python (FastAPI) — no Node.js in production.

# --- Stage 1: build the frontend bundle ---
FROM node:20-slim AS frontend
WORKDIR /build
COPY src/web/frontend/package.json src/web/frontend/package-lock.json ./
RUN npm ci
COPY src/web/frontend/ ./
RUN npm run build   # -> /build/dist

# --- uv for fast Python installs ---
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

# --- Stage 2: runtime ---
FROM python:3.12-slim
COPY --from=uv_bin /uv /uvx /bin/
WORKDIR /app

# The web service only needs FastAPI + websockets (uvicorn[standard]) + httpx.
RUN uv pip install --system --no-cache fastapi "uvicorn[standard]" httpx

COPY src/ /app/src/
# Authoritative bundle from the Node stage (overrides anything under src/).
COPY --from=frontend /build/dist/ /app/src/web/frontend/dist/

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

CMD ["sh", "-c", "uvicorn web.app:create_app --factory --host 0.0.0.0 --port ${WEB_PORT:-8960}"]
```

- [ ] **Step 3: Add Makefile targets**

In `Makefile`, extend the `.PHONY` line to include `web-dev web-test`:

```makefile
.PHONY: help build run-laptop run-external shell clean build-recognizer build-vlm enroll enroll-webcam eval serve serve-all test build-web dashboard web-dev web-test
```

Add these targets (near `build-web`):

```makefile
# Frontend dev server (proxies /ws and /ingest to the running web service on :8960).
web-dev:
	cd src/web/frontend && npm run dev

# Frontend unit tests (Vitest).
web-test:
	cd src/web/frontend && npm test
```

- [ ] **Step 4: Build the image and verify the bundle is served with no Node at runtime**

Run:
```bash
make build-web
# The built bundle is present in the image:
docker run --rm --entrypoint sh recognize-me-web:latest -c \
  'test -f /app/src/web/frontend/dist/index.html && echo DIST_OK'
# No Node in the runtime image:
docker run --rm --entrypoint sh recognize-me-web:latest -c \
  'command -v node >/dev/null && echo NODE_PRESENT || echo NO_NODE'
```
Expected: `DIST_OK` then `NO_NODE`.

- [ ] **Step 5: Verify the served page is the built SPA (not the placeholder)**

Run:
```bash
docker run --rm -d --name web_smoke -p 8960:8960 recognize-me-web:latest
sleep 2
curl -s localhost:8960/healthz            # {"status":"ok"}
curl -s localhost:8960/ | grep -q 'id="root"' && echo ROOT_OK
curl -s localhost:8960/ | grep -q 'web-dev' && echo IS_PLACEHOLDER || echo IS_BUILT_SPA
docker rm -f web_smoke
```
Expected: `{"status":"ok"}`, then `ROOT_OK`, then `IS_BUILT_SPA` (the built index has `id="root"` from the Vite entry but not the placeholder's `web-dev` text).

- [ ] **Step 6: Run the full backend suite (no regressions)**

Run: `make test`
Expected: PASS (pytest is unaffected by the Docker/Makefile changes; serving falls back to the placeholder branch under pytest).

- [ ] **Step 7: Commit**

```bash
git add .dockerignore compose/web.Dockerfile Makefile
git commit -m "build(web): multi-stage Docker (Node build → Python runtime) + web-dev/web-test targets"
```

---

## Self-Review notes

- **Spec coverage:**
  - Approach A (multi-stage Docker, FastAPI serves bundle, no runtime Node) → Task 1 (serving) + Task 5 (Docker).
  - Directory structure → Tasks 2–4 create exactly the spec's `frontend/` layout.
  - Typed WS contract (with `source` on event/frame) → Task 3 `types.ts`.
  - `useTelemetrySocket` (snapshot/event/log/frame, caps 200/500, reconnect+backoff, cleanup) → Task 3 hook + tests.
  - Parity components + Tailwind theme colors → Task 4 (exact colors listed).
  - Placeholder-shell fallback + backend test change (remove `test_root_page_has_dashboard_markup`) → Task 1.
  - Tailwind v4 via `@tailwindcss/vite`, pinned deps, Makefile `web-dev`/`web-test`, gitignore/dockerignore → Tasks 2 & 5.
  - Acceptance criteria 1–6 → covered by Task 4 (parity UI), Task 5 (`make dashboard` path, no-Node image, built-SPA served), Tasks 1/3/4 tests, and the untouched `collector.py`/`/ingest`/`/ws`.
- **Placeholder scan:** none — every code/step is concrete. Version pins are explicit (with a documented fallback rule for unavailable pins, resolved via the lockfile).
- **Type consistency:** `ConnStatus`, `Prediction`, `LogItem`, `FrameItem`, `Snapshot`, `WsMessage` defined once in Task 3 and consumed unchanged in Task 4; `useTelemetrySocket` signature and return shape are identical in the hook, its tests, and `App`; component prop names (`status`, `frame`, `latest`, `events`, `logs`) match between definitions, tests, and `App`.
