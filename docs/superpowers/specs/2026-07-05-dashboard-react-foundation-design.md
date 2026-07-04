# Dashboard React Foundation (Phase 1) — Design Spec

Design spec · 2026-07-05 · Status: approved (pending implementation plan)

## Context

The live telemetry dashboard is currently one self-contained `src/web/static/index.html`:
a 3-pane grid (camera + status, recognition feed, logs) driven by a single WebSocket
(`/ws`) that receives a `snapshot` on connect then live `event`/`log`/`frame` messages,
with a dark theme and auto-reconnect. FastAPI (`src/web/app.py`) serves it as a static
file. The backend contract — `/ingest`, `/ws`, the `Collector` ring buffers, and the
telemetry message shapes — is clean and stays as-is.

This is **Phase 1** of a larger, decomposed effort ("full redesign + new features").
Later phases add filter/search + per-service health panels (Phase 2), frame/description
history + a VLM gallery (Phase 3), and metrics + historical charts (Phase 4). Each is its
own spec → plan → build cycle. Phase 1 is the enabling foundation everything rides on.

## Goal

Migrate the dashboard from vanilla JS to **React + TypeScript**, built with **Vite** and
styled with **Tailwind CSS v4**, served by the existing FastAPI `web` service inside a
multi-stage Docker build. **Feature and visual parity** with today's dashboard — no new
capabilities. The deliverable is a clean, typed, tested component foundation.

## Non-goals

- No new features (filter/search, health panels, gallery, charts are later phases).
- No backend/contract changes: `Collector`, `/ingest`, `/ws`, telemetry senders untouched.
- No Node.js in the production runtime image.
- No UI redesign — same layout, theme, and behavior, re-expressed in React + Tailwind.

## Approach (chosen: A — multi-stage Docker, FastAPI serves the bundle)

The React app lives in `src/web/frontend/`. The `web.Dockerfile` gains a Node build stage
that runs `vite build` → `dist/`; the Python stage copies `dist/` in and FastAPI serves it.
Local development uses the Vite dev server with a proxy to FastAPI for `/ws` and `/ingest`.
Runtime stays a single dependency-light Python container on `:8960`.

Rejected: (B) committing the built `dist/` into the repo — build artifacts drift from
source; (C) a separate Node/nginx container — needless moving parts and a fragmented origin
for a single-user learning dashboard.

## Directory structure

```
src/web/
  app.py            # FastAPI — /ingest, /ws unchanged; / serves the built shell (or a
                    #           placeholder shell when dist/ is absent, e.g. under pytest)
  collector.py      # unchanged
  frontend/         # NEW
    index.html          # Vite entry: <div id="root"></div> + module script
    package.json
    tsconfig.json
    vite.config.ts
    src/
      main.tsx          # mounts <App/>
      App.tsx           # composes panes; calls useTelemetrySocket
      index.css         # Tailwind entry (@import "tailwindcss")
      types.ts          # the WS contract as typed discriminated unions
      hooks/useTelemetrySocket.ts
      components/
        Header.tsx
        CameraPane.tsx
        EventsPane.tsx
        LogsPane.tsx
      __tests__/        # Vitest + React Testing Library
```

`.gitignore` gains `src/web/frontend/node_modules/` and `src/web/frontend/dist/`.

## The WebSocket contract (types.ts)

The existing message shapes, typed. Field names/semantics match today's payloads exactly
(from `common/telemetry.py` and `collector.snapshot()`):

```ts
export interface Prediction {
  type: "event";
  ts: number;
  source: string;   // e.g. "recognizer"
  has_face: boolean;
  is_me: boolean;
  confidence: number;
  distance: number;
  description?: string | null;
}
export interface LogItem {
  type: "log";
  ts: number;
  source: string;   // "recognizer" | "vlm" | "web" (open string; unknown is tolerated)
  level: string;    // e.g. "INFO" | "WARNING" | "ERROR"
  message: string;
}
export interface FrameItem { type: "frame"; ts: number; source: string; jpeg_b64: string; }
export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
}
export type WsMessage = Prediction | LogItem | FrameItem | Snapshot;
```

Data off the socket is treated as untrusted: parse, then narrow on `type`; unknown `type`
values are ignored (mirrors the backend's `_ALLOWED` gate).

## Data flow — useTelemetrySocket

A single hook owns every socket concern; components render its output.

```ts
type ConnStatus = "connecting" | "connected" | "disconnected";
function useTelemetrySocket(): {
  status: ConnStatus;
  events: Prediction[];   // newest-first, capped at 200
  logs: LogItem[];        // oldest-first, capped at 500
  frame: FrameItem | null;
};
```

Behavior:
- Opens `ws(s)://<host>/ws`. On `snapshot`: replace events/logs/frame from the payload
  (respecting caps). On `event`: prepend, trim to 200. On `log`: append, trim to 500.
  On `frame`: replace latest.
- **Reconnect** on close/error with capped exponential backoff (e.g. 1s → 1.5s → … ≤ 10s);
  set `status` accordingly so the header badge reflects live connection state.
- **Cleanup** on unmount: close the socket, cancel any pending reconnect timer, and guard
  against state updates after unmount.
- Bounded buffers (200 events / 500 logs) mirror the server `Collector` so a long-lived
  tab cannot grow without bound.

## Components (parity map)

| Today (vanilla DOM) | React component | Renders |
|---|---|---|
| `<header>` + `#conn` | `Header` | Title "recognize-me" + connection badge (green connected / red otherwise) |
| Camera pane `#camera` `#status` | `CameraPane` | `<img>` from `frame.jpeg_b64`; status line: `ME ✓ <conf>` / `not me` / `no face` from the latest event |
| `#events` | `EventsPane` | Newest-first feed: `time · who (conf)`, plus an italic description line when present |
| `#logs` | `LogsPane` | Monospace lines `time [source] message`; source/level coloring; auto-scroll to newest |

Styling: **Tailwind v4** utility classes reproduce the current dark theme (background
`#141414`-family, pane borders, the status/source/level accent colors) and the
`260px 1fr 1fr` three-column grid. No component library.

## Build & serve

- **vite.config.ts:** React plugin + `@tailwindcss/vite`; `base: "./"`; `build.outDir:
  "dist"`; dev-server `proxy` mapping `/ws` (with `ws: true`) and `/ingest` to
  `http://localhost:8960`.
- **Tailwind v4:** via the `@tailwindcss/vite` plugin and `@import "tailwindcss";` in
  `index.css` — no `tailwind.config.js` or PostCSS config required.
- **web.Dockerfile (multi-stage):**
  1. `node:20-slim` stage: copy `src/web/frontend/`, `npm ci`, `npm run build` → `dist/`.
  2. Existing `python:3.12-slim` stage: unchanged deps; `COPY` the built `dist/` to
     `/app/src/web/frontend/dist/`. No Node in the final image.
- **app.py:** serve static assets from `frontend/dist/assets/` and return
  `frontend/dist/index.html` at `/`. If `dist/index.html` is absent (local pytest / no
  build), return a minimal placeholder HTML shell (`<!doctype html>… <div id="root">…`),
  so `/` still yields `200 text/html`.
- **Makefile:** `build-web` unchanged (image build now includes the Node stage). Add
  `web-dev` (runs the Vite dev server) and `web-test` (runs Vitest). `dashboard` target
  unchanged.

## Testing

**Frontend — Vitest + React Testing Library (jsdom):**
- `useTelemetrySocket` against a **fake WebSocket** (injected/global mock): snapshot
  populates state; an `event` prepends and the buffer caps at 200; a `log` appends and caps
  at 500; a `frame` updates the image source; `close` triggers a reconnect attempt;
  unmount closes the socket and no state update fires afterward.
- Component tests: `CameraPane` renders ME/not-me/no-face + confidence; `EventsPane`
  renders a feed row and the description line when present; `LogsPane` renders a line with
  source/level classes; `Header` shows the connection badge state.

**Backend — pytest (`tests/test_web_app.py`):**
- Unchanged and green: `test_healthz`, `test_ingest_updates_snapshot_via_ws`,
  `test_ws_receives_live_broadcast`, `test_ingest_ignores_malformed`,
  `test_ingest_ignores_non_json_body`, `test_root_serves_html` (via the placeholder shell).
- **Removed:** `test_root_page_has_dashboard_markup` — it asserts `id="camera"`,
  `id="events"`, `id="logs"` in the *served* HTML. After React those IDs render
  client-side, not in the served shell. That DOM-structure guarantee moves to the frontend
  component tests. This is the one deliberate backend-test change.

## Acceptance criteria

1. The dashboard at `:8960` is visually and behaviorally identical to today: 3-pane grid,
   live event/log/frame streaming, snapshot on connect, connection badge, auto-reconnect.
2. Built with React + TypeScript + Vite; styled with Tailwind v4; no plain-CSS stylesheet
   beyond the Tailwind entry.
3. `make dashboard` runs the recognizer + web end-to-end and the page streams live data.
4. `make test` (Python) and `make web-test` (frontend) both pass. `test_web_app.py` is
   green with `test_root_page_has_dashboard_markup` removed; the socket hook and component
   tests cover the moved DOM guarantees.
5. The production `web` image contains no Node.js; runtime is a single Python container.
6. Backend contract unchanged: `collector.py`, `/ingest`, `/ws`, and telemetry senders are
   untouched.

## Risks / open questions

- **Vite/Tailwind version pinning:** pin `vite`, `@vitejs/plugin-react`, `tailwindcss`, and
  `@tailwindcss/vite` to concrete versions in `package.json` so the Docker build is
  reproducible (matches the repo's pin-everything philosophy).
- **Placeholder shell drift:** the pytest fallback shell is a minimal `<div id="root">`; it
  must never diverge into carrying real markup — real UI lives in React. Keep it a one-line
  stub.
- **Bundle served origin:** because everything stays on `:8960` (same origin, no proxy in
  prod), no CORS concerns. Dev proxy handles the split origin locally.
- None blocking.
