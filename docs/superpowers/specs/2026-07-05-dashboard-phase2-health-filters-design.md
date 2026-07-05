# Dashboard Phase 2 — Health Panels + Filter/Search — Design Spec

Design spec · 2026-07-05 · Status: approved (pending implementation plan)

## Context

Phase 1 migrated the telemetry dashboard to React + TypeScript (Vite, Tailwind v4),
served by the FastAPI `web` service. Phase 2 adds two independent observability upgrades
on that foundation:

1. **Per-service health panels** — live up/down + key signals for recognizer, vlm, web.
2. **Filter/search** — client-side narrowing of the streamed logs and events.

This is the second of the four-phase decomposition (foundation → **frontend features** →
history/gallery → metrics/charts). Later phases are out of scope here.

## Goal

Show live health of the three services in the dashboard, and let the user filter/search the
existing log and event streams — with the only backend change being a single best-effort
`/health` aggregator on the web service. Recognizer and vlm services stay untouched.

## Non-goals

- No changes to the recognizer or vlm services (only the web service gains `/health`).
- No historical health/metrics storage or charts (Phase 4).
- No new telemetry message types on the `/ws` stream — health rides its own `/health`
  poll, keeping the event/log/frame stream unchanged.
- No server-side filtering — filter/search is entirely client-side on already-streamed data.

## Approach (chosen: A — browser polls a web `/health` aggregator)

The web service gains `GET /health`. Server-side it fans out to the configured service URLs,
combines the results (each with a short timeout; failures degrade to `up: false`), and always
returns HTTP 200. A React `useHealth` hook polls it every 3 seconds. Filter/search needs no
backend.

Rejected: (B) web polls and broadcasts a `health` message over the existing WS — adds an async
background loop, a new message type, and snapshot handling for no gain at this scale; (C) each
service posts its own heartbeat to `/ingest` — invasive (touches all three services), which
Phase 1 deliberately avoided.

## Backend — the `/health` aggregator (web service only)

New module `src/web/health.py` with a `HealthAggregator`:

- Constructed with the recognizer and vlm base URLs and an injectable async HTTP client (so
  tests fake the network). A per-request timeout (2s) bounds each call.
- `async def gather(client_count: int) -> dict` fans out concurrently and returns:

```json
{
  "ts": 1720200000.0,
  "services": [
    {"name": "recognizer", "up": true, "ready": true,
     "frames_processed": 412, "me_detections": 88},
    {"name": "vlm", "up": true, "model_ready": true},
    {"name": "web", "up": true, "clients": 1}
  ]
}
```

- **recognizer:** `GET {RECOGNIZER_URL}/status` → `ready` (bool; `/status` returns
  `{"ready": false, "message": ...}` before the first frame, else `{"ready": true, ...}`);
  `GET {RECOGNIZER_URL}/metrics` → `frames_processed`, `me_detections`. Unreachable/timeout →
  `{"name":"recognizer","up":false}`.
- **vlm:** `GET {VLM_URL}/healthz` → `{"status":"ok","model_ready":bool,"load_error":...}`;
  surface `model_ready`. Unreachable/timeout → `{"name":"vlm","up":false}` (expected whenever
  vlm isn't running — it only starts with `serve-all`).
- **web:** always `up: true`; `clients` = current live WS connection count.
- Each service's block is wrapped so one failure never fails the others or the endpoint; the
  endpoint returns 200 even if every downstream is down.

Web service wiring:
- `src/web/app.py`: read `RECOGNIZER_URL` (default `http://localhost:8950`) and `VLM_URL`
  (default `http://localhost:8951`) from the environment; construct a `HealthAggregator`;
  add `GET /health` returning `await aggregator.gather(manager.count())`.
- `ConnectionManager` gains a `count()` method (live socket count).
- `compose/docker-compose.yml`: add `RECOGNIZER_URL` and `VLM_URL` env to the `web` service.

## Frontend — health UI

- `src/web/frontend/src/health.ts`: `ServiceHealth` (a discriminated-ish record: `name`,
  `up`, and optional `ready`/`model_ready`/`frames_processed`/`me_detections`/`clients`) and
  `HealthReport` (`ts`, `services: ServiceHealth[]`).
- `src/web/frontend/src/hooks/useHealth.ts`: `useHealth(fetcher?)` polls `/health` every 3s;
  returns `{ services: ServiceHealth[]; ok: boolean }`. Uses an injectable fetcher (default
  `fetch`) for tests. On unmount: clears the interval and aborts any in-flight request. A
  failed poll sets `ok: false` and leaves the last-known services (or empty) — it never throws
  and keeps polling.
- `src/web/frontend/src/components/HealthBar.tsx`: a slim strip rendered **under the header**
  (not a fourth pane — the 3-column grid is preserved). One chip per service: a green dot when
  `up` else red, the service name, and its lean signals (recognizer: `ready` + frames +
  me-detections; vlm: `model_ready`; web: client count). Down services show just the red dot +
  name.
- `App.tsx`: call `useHealth`, render `<HealthBar>` between `<Header>` and the grid; the grid
  height changes from `calc(100vh - 46px)` to `calc(100vh - 46px - <barHeight>)` so nothing
  overflows.

## Frontend — filter/search

- `src/web/frontend/src/filters.ts` (pure, unit-tested):
  - `filterLogs(logs, { level, source, query })` — `level`/`source` are `"all"` or a specific
    value; `query` is a case-insensitive substring match on `message` (empty = no text filter).
  - `filterEvents(events, outcome)` — `outcome` is `"all" | "me" | "not-me" | "no-face"`,
    mapped from each event's `has_face`/`is_me`.
- `LogsPane.tsx`: a controls row above the list — level dropdown (all/INFO/WARNING/ERROR),
  source dropdown (all/recognizer/vlm/web), and a text search input. Local `useState` holds the
  filter; the pane applies `filterLogs` before rendering. Auto-scroll behavior is preserved.
- `EventsPane.tsx`: an outcome dropdown (all/me/not-me/no-face) above the feed; local state;
  applies `filterEvents` before rendering.
- The `useTelemetrySocket` hook, its caps (200/500), and the streaming behavior are unchanged —
  filtering is a pure view concern layered on top.

## Testing

**Backend (pytest):**
- `HealthAggregator` with a fake async client: all services up → combined payload with the
  expected fields; a service that times out/errors → `{"up": false}` for that service only,
  others still populated; the aggregator never raises.
- `GET /health` via `TestClient` with an injected aggregator (or fake client) → 200 with a
  `services` array; still 200 when downstreams are down.
- Existing `test_web_app.py` stays green.

**Frontend (Vitest + RTL):**
- `filters.ts`: `filterLogs` for each dropdown value, the text search (case-insensitive,
  substring), and combinations; `filterEvents` for each outcome. Pure-function tests.
- `useHealth` with an injected fetcher: a successful poll populates `services` and `ok:true`; a
  rejecting fetcher sets `ok:false` without throwing; unmount clears the interval (no poll after
  unmount).
- `HealthBar`: renders up vs down state and the per-service signals.
- `LogsPane`/`EventsPane`: selecting a filter value hides non-matching rows; clearing restores
  them.

## Acceptance criteria

1. The dashboard shows a health strip under the header with live per-service status; vlm
   correctly shows "down" when it isn't running, and recovers to "up" when it is.
2. `GET /health` on the web service returns 200 with the combined `services` payload, and still
   returns 200 (best-effort) when recognizer and/or vlm are unreachable.
3. Log filters (level, source, text search) and the event outcome filter instantly narrow the
   displayed rows, client-side, with no backend calls.
4. Recognizer and vlm services are unchanged; only the web service and the frontend change.
5. The Phase 1 telemetry streaming, caps, reconnect, and 3-pane layout are preserved.
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **Health poll vs. down services:** `/health` must bound each downstream call (2s timeout) so a
  hung service can't stall the aggregator; concurrent fan-out keeps total latency ~one timeout.
- **Env in tests:** the aggregator takes URLs as constructor args (not read from env internally)
  so tests are hermetic; only `app.py` reads env and passes them in.
- **Bar height vs. grid:** the grid height calc must subtract the health bar height to avoid a
  scrollbar; exact value pinned in the implementation plan.
- None blocking.
