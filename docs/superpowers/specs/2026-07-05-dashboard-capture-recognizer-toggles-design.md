# Dashboard Capture / Recognizer Toggles — Design Spec

Design spec · 2026-07-05 · Status: approved (pending implementation plan)

## Context

Today the recognizer service auto-starts a `CaptureLoop` at startup that both **captures
frames** and **runs recognition** on every frame, coupled in one loop
(`src/recognizer/app.py` startup event → `loop.start()`). `make dashboard` therefore opens the
camera immediately with no way to pause it from the UI.

This feature adds two dashboard switches — **Video Capture** (start/stop) and **AI Recognizer**
(start/stop) — and makes `make dashboard` come up with both OFF. It decouples capturing from
recognizing so the camera can run in a light "preview" mode without spending CPU on embeddings.

## Goal

Give the dashboard runtime control over (1) whether the recognizer captures frames (owns the
camera) and (2) whether it runs recognition, with both OFF on `make dashboard` and the camera
released until the user turns capture on.

## Non-goals

- No change to `make serve`'s behavior — it keeps auto-starting capture + recognition.
- No per-frame control granularity beyond the two switches.
- No new persistence — control state lives in the running recognizer process.
- Not the detection gallery (Phase 3, parked) or metrics/charts (Phase 4).

## Approach (chosen: A — web HTTP proxy; state via the /health poll)

The browser is same-origin only with the web service (`:8960`); the recognizer is `:8950`.
So control actions go **browser → web `POST /control` → recognizer `POST /control`** (httpx),
and the **current toggle state** rides the Phase-2 `/health` poll (the recognizer's health
entry gains `capture`/`recognize` flags). A toggle click updates the UI immediately from the
`POST /control` response and `/health` reconciles across reloads and multiple open dashboards.

Rejected: (B) CORS + direct browser→recognizer calls — hardcodes the recognizer origin in the
UI; (C) control over the telemetry websocket — makes `/ws` bidirectional and still needs the
web→recognizer http hop, more plumbing for no gain.

## Decoupling the capture loop (recognizer)

`CaptureLoop` gains two runtime flags, gating two layers, reusing the existing self-heal loop:

- **`capture_enabled`** gates the **outer** loop: when false, the frame source is closed
  (**camera released**) and the thread idles, polling the flag on a short interval; when true it
  acquires the camera and consumes. This unifies "paused" with the existing reconnect-idle
  branch.
- **`recognize_enabled`** gates the **inner** per-frame work: a throttled thumbnail is pushed
  **always** (preview), but `recognizer.process_frame` + `push_event` + the describe trigger
  run only when true.

Behavior matrix:

| capture | recognize | effect |
|---|---|---|
| off | (either) | camera released, nothing streams |
| on | off | live thumbnails stream (preview); no events, no CPU on embeddings |
| on | on | full pipeline (thumbnails + me/not-me events + describe trigger) |

The loop thread always runs (started at startup); the flags decide what it does. Toggling
capture off makes the per-frame consume break and release the camera within one frame interval;
toggling capture on resumes within the idle-poll interval. The flags are plain booleans set from
the request thread and read at the loop's frame boundary (atomic under CPython).

## Control API (recognizer)

- `POST /control` with body `{"capture"?: bool, "recognize"?: bool}` — applies the provided
  fields to `app.state.loop`, returns the full new state `{"capture": bool, "recognize": bool}`.
  A field omitted from the body is left unchanged.
- `GET /status` additionally reports `"capture"` and `"recognize"` (read from `app.state.loop`;
  `false` when no loop is running, e.g. injected-source tests).

## Initial state (env-driven)

- `common/config.py` gains `capture_autostart` (env `CAPTURE_AUTOSTART`, default `True`) and
  `recognize_autostart` (env `RECOGNIZE_AUTOSTART`, default `True`).
- `create_app` initializes the loop's flags from these, so `make serve` (no env set) keeps
  auto-starting both.
- `make dashboard` and the compose `recognizer` service set `CAPTURE_AUTOSTART=0` and
  `RECOGNIZE_AUTOSTART=0`, so the dashboard comes up with both OFF and the camera released.

## Web service (proxy + state)

- `web/app.py`: `POST /control` (same-origin for the browser) forwards the JSON body to
  `{RECOGNIZER_URL}/control` via httpx (2s timeout) and returns the recognizer's response; on an
  unreachable recognizer it returns HTTP 502 so the UI can show the toggle didn't take.
  `RECOGNIZER_URL` already exists (added in Phase 2).
- `web/health.py`: the aggregator's recognizer entry (which already fetches `/status`) surfaces
  `capture`/`recognize` from that same `/status` response — no extra call.

## Frontend

- `health.ts`: `ServiceHealth` gains optional `capture?: boolean` / `recognize?: boolean`.
- `hooks/useHealth.ts`: unchanged logic — the new fields flow through since the recognizer
  service object already passes through.
- `components/ControlToggles.tsx`: two labeled switches (Video Capture, AI Recognizer) reflecting
  the recognizer service's `capture`/`recognize` from the health poll, with an optimistic local
  override applied on click. Clicking `POST`s `/control` with the flipped field; on a 5xx/failed
  response it reverts the optimistic state. Both switches are disabled while the health poll
  shows the recognizer down; the **AI Recognizer switch is disabled when capture is off** (preview
  requires capture).
- `components/Header.tsx`: gains an optional right-hand `children`/slot so `App` can place
  `<ControlToggles>` next to the connection badge.
- `App.tsx`: derive the recognizer service from `useHealth().services`, pass its
  `capture`/`recognize` + a `postControl` callback into `<ControlToggles>` rendered in the header.

## Testing

**Backend (pytest):**
- `CaptureLoop` with fakes (fake source, fake clock, monkeypatched telemetry): `capture_enabled=False`
  → source closed, nothing consumed; capture on + `recognize_enabled=False` → thumbnails pushed,
  no `process_frame`/events; both on → events pushed. Existing capture-loop tests updated to set
  the flags on.
- Recognizer `POST /control` toggles the flags and returns the new state; `GET /status` reports
  `capture`/`recognize`.
- Config: `CAPTURE_AUTOSTART`/`RECOGNIZE_AUTOSTART` parse to the loop's initial flags.
- Web `POST /control` forwards to the recognizer (fake httpx) and returns its state; a 502 on an
  unreachable recognizer. `/health` recognizer entry includes `capture`/`recognize`.

**Frontend (Vitest + RTL):**
- `ControlToggles`: renders both switches from a service's `capture`/`recognize`; the recognizer
  switch is disabled when `capture` is false; clicking calls the `postControl` callback with the
  flipped field and optimistically updates; a failed post reverts.
- `useHealth`/App: the recognizer `capture`/`recognize` fields reach `ControlToggles`.

## Acceptance criteria

1. `make dashboard` comes up with both switches OFF and `/dev/video0` released (no capture).
2. Turning Video Capture on shows the live thumbnail feed (preview) without recognition; turning
   AI Recognizer on then produces me/not-me events; turning capture off releases the camera and
   stops everything.
3. The AI Recognizer switch is disabled while capture is off.
4. Toggle state reflects reality on reload and across multiple open dashboards (via the `/health`
   poll); a click updates the clicking dashboard immediately (via the POST response).
5. `make serve` still auto-starts capture + recognition (env defaults unchanged).
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **Toggle latency for other dashboards:** a second open dashboard reflects a change within one
  `/health` poll (~3s). Accepted.
- **Camera release/acquire timing:** capture-off releases within one frame interval (~0.5s at
  2fps); capture-on reacquires within the idle-poll interval. If the camera is briefly busy on
  reacquire, the existing reconnect-with-backoff self-heals it.
- **Loop refactor vs. existing tests:** the two flags change the loop's default behavior surface;
  existing `test_capture_loop_*` tests must set the flags explicitly. Called out in the plan.
- None blocking.
