# Live Dashboard — WebSocket Telemetry Viewer

Design spec · 2026-07-01 · Status: approved (pending implementation plan)

## Overview

A browser dashboard that shows, live, what the recognize-me pipeline is doing: the
current camera thumbnail, a big "is it me?" status, a feed of recognition events
(+ VLM descriptions), and an aggregated log console for all three services
(recognizer, vlm, web). It is a **separate `web` service** that collects telemetry
pushed by the other services and broadcasts it to browsers over a websocket.

The dashboard is a **best-effort observer**: if it is slow, down, or disconnected,
the recognition pipeline is completely unaffected.

## Goals

- See recognition activity (me / not-me / confidence / description) as it happens.
- See a live camera thumbnail (~1 fps) to know what the camera sees.
- See logs from all three services in one place, in real time.
- Fit the project's MLOps-learning theme: services emit telemetry to a collector.

## Non-goals (v1)

- Persistence / database / historical search (in-memory, live + short backlog only).
- Authentication (localhost only).
- Log rotation, log levels UI, filtering/search.
- Frontend framework / build step (plain HTML + JS).
- Batching/compression of telemetry (noted as future optimization).

## Key decisions

| Decision | Choice |
|---|---|
| Content | recognition events + all-3-service logs + live camera thumbnail |
| Placement | a **separate `web` container** (not inside the recognizer) |
| Transport | **Approach B** — services *push* telemetry to a `web` collector, which broadcasts |
| Log scope | recognizer + vlm + web (aggregated) |
| Frontend | single static HTML/JS file, no build |
| Layout | **A — three columns** (camera+status · recognition feed · logs) |
| Port | `web` on `:8960` |

## Architecture

```
  recognizer ─┐  push events + thumbnails + logs
  vlm ────────┤  push logs                         ┌── browser tab
  web ────────┘  push its own logs                 │   (page + /ws)
                        │                           │
                        ▼                           ▼
                 web service (:8960)  ── broadcast ──►  browsers
                 POST /ingest         WS /ws            (3-column dashboard)
                 ring buffers + fan-out
```

The `web` service is a **pure aggregator/broadcaster** with one job: accept telemetry
on `POST /ingest`, keep short in-memory ring buffers, and fan out to every connected
browser websocket.

## Components

### 1. `web` service (`src/web/`)
- `GET /` → serves the single-page dashboard (static HTML/JS).
- `POST /ingest` → telemetry sink; validates the envelope, appends to ring buffers,
  broadcasts to browsers. Ignores malformed items; never fails the sender.
- `WS /ws` → on connect sends a **snapshot**, then streams live items.
- State: `events` deque(200), `logs` deque(500), `latest_frame` (single), a set of
  connected browser sockets.
- Its own logs go through the shared telemetry client but the `/ingest` handling path
  does not re-log (avoids a feedback loop).

### 2. Shared telemetry client (`src/common/telemetry.py`)
- A `logging.Handler` that serializes records to the JSON envelope and POSTs to
  `web /ingest` on a **background thread with a small bounded queue**; drops on
  web-down or queue-full. Never blocks the caller.
- Helpers: `push_event(...)`, `push_frame(jpeg_bytes)`.
- Configured by env: `WEB_INGEST_URL` (e.g. `http://localhost:8960/ingest`),
  and a toggle `TELEMETRY_ENABLED` (default off, like `VLM_ENABLED`).
- Used by recognizer, vlm, and web.

### 3. Recognizer changes
- Replace `print()` with logging routed through the shared handler.
- In the capture loop: after each prediction `push_event(...)`; every ~1 s encode a
  downscaled (~240 px) JPEG thumbnail and `push_frame(...)`.

### 4. Vlm changes
- Replace `print()` with the shared logging handler (model-load + describe logs).

### 5. Frontend (`src/web/static/index.html`)
- One `/ws` connection; renders **Layout A** (three columns): left = camera thumbnail
  + big status ("ME ✓ / not me / no face" + confidence); middle = recognition feed
  (most-recent-first, with any VLM description); right = log console (color-coded by
  source). Auto-reconnect with backoff; "disconnected" banner when `web` is down.

## Message protocol

Ingest envelope (`POST /ingest`, one JSON object):
```
{type:"log",   ts, source:"recognizer|vlm|web", level, message}
{type:"event", ts, source:"recognizer", is_me, confidence, distance, has_face, description?}
{type:"frame", ts, source:"recognizer", jpeg_b64}      # ~240px thumbnail, ~1/s
```

Browser stream (`WS /ws`):
- On connect: `{type:"snapshot", events:[…≤200], logs:[…≤500], frame:<latest|null>}`.
- Then live: each ingested item forwarded as-is (`log` / `event` / `frame`).

## Data flow & delivery discipline

- Rates: events ~2/s, frames ~1/s, logs sporadic → per-item HTTP POST is fine.
- Telemetry client posts off the hot path (background thread, bounded queue, drop on
  overflow). A dead/slow `web` never blocks capture or inference.
- Thumbnail is base64 JPEG carried in the same JSON channel (cheap at 240 px / 1 fps).

## Resilience / error handling

- `web` down → senders drop telemetry silently; pipeline unaffected; browser shows a
  disconnected banner and auto-reconnects.
- Malformed ingest → ignored, not fatal.
- Thumbnail encode failure → that frame is skipped.
- Browser reconnect → re-requests snapshot so state re-syncs.

## Testing

- **Unit (fakes; no browser/torch):** telemetry client buffers + drops when the sink
  is unavailable; envelope formatting; ring-buffer maxlen; `/ingest` updates buffers;
  snapshot assembly; broadcast fan-out to fake ws clients.
- **Integration:** `web` via `TestClient` — `POST /ingest` → `GET /` serves the page →
  ws connect receives the snapshot.
- **Frontend JS:** minimal; manual verification in v1.
- **Manual e2e:** `docker compose up`, open the page, watch thumbnail + events + logs.

## Phasing (vertical slices, each shippable)

- **A — collector skeleton:** `web` `/ingest` + ring buffers + `/ws` broadcast +
  minimal page showing **logs only**, fed by the recognizer's shared log handler.
  Proves the telemetry pipe end-to-end with the fewest parts.
- **B — recognition events:** recognizer pushes events; feed pane renders them.
- **C — live thumbnail:** recognizer pushes JPEG thumbnails; camera pane renders.
- **D — polish:** status hero, reconnect/backlog snapshot, the three-column layout.

## Infra

- New `src/web/` package + `compose/web.Dockerfile` + `web` compose service on `:8960`
  (network host). Needs `fastapi`, `uvicorn[standard]` (websocket support), and `httpx`
  (telemetry client) — all already in base deps. `/ingest` is JSON, so no multipart.
- Recognizer/vlm gain `TELEMETRY_ENABLED` + `WEB_INGEST_URL` env.
- `make serve-all` extended (or a new `make dashboard`) to bring `web` up with the rest.

## Open questions

- None blocking. Frame transport stays base64-over-JSON for v1; a dedicated binary
  frame channel is a possible later optimization if bandwidth matters.
```
