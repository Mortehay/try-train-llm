# Dashboard — AI Pipeline Visualizer — Design Spec

Design spec · 2026-07-06 · Status: approved (pending implementation plan)

## Context

The dashboard has three tabs today — Live, Metrics — reached via a header toggle
(Phase 4). This feature adds a third **Pipeline** view: an animated visualization of
the recognition pipeline "working" in real time, showing a frame flow through
Camera → Face detect → Embedding → Match → Decision, with each stage lit and
annotated from the live telemetry the browser already receives.

The recognizer's `Prediction` exposes only `is_me`, `distance`, `confidence`,
`has_face` — no face bounding box, no embedding vector (InsightFace computes a bbox
internally but it is discarded). So this feature deliberately visualizes the
*decision flow*, not an annotated camera frame or embedding space (those would need
new backend data and are out of scope).

## Goal

Add a Pipeline tab that renders the five-stage recognition flow as a horizontal
strip, driven entirely by the existing telemetry socket (events + frame) plus the
recognizer threshold, so the operator can watch each frame flow through the pipeline
and see the live decision at each stage.

## Non-goals

- No face bounding box / landmark overlay and no embedding-space plot — both need
  data the backend currently discards; separate future features.
- No new telemetry type or stream — reuse the existing `/ws` events + frame and the
  `/health` poll.
- No persistence — the view reflects live state only.
- No change to recognition, the capture loop, or Phases 1–4 behavior beyond
  surfacing the threshold in `/health`.

## Approach (chosen: A — latest-event-driven stage strip, hand-rolled CSS/SVG)

A `PipelineView` component renders a fixed five-stage strip and reflects the latest
telemetry event. On each new event a highlight pulses left→right across the stages
(CSS keyframes restarted on the event's `ts`), so it reads as a frame flowing
through. All data already lives in the browser (the telemetry socket + the health
poll); the only backend addition is surfacing the threshold.

Rejected: (B) a packet-flow canvas with literal dots traveling per frame — richer
motion but an animation loop + timing to manage and harder to test, marginal gain;
(C) a flow/diagram library — a new dependency for a fixed 5-node strip, overkill.

## Data flow

`App` already calls `useTelemetrySocket` and `useHealth` once and can pass the
needed slices into `PipelineView`:

- **latest event** = `events[0]` (or `null`) — a `Prediction` with `has_face`,
  `distance`, `confidence`, `is_me`, `ts`.
- **latest frame** = `frame` (`FrameItem | null`) — the Camera-stage thumbnail
  (`jpeg_b64`).
- **recognizer service** = `useHealth().services.find(s => s.name === "recognizer")`
  — provides `threshold`, `capture`, `recognize` (capture/recognize already exist
  from the toggles feature; threshold is added here).

## Backend change (threshold surfacing)

- `src/web/health.py`: the recognizer entry (which already reads `/metrics`) adds
  `"threshold": metrics.get("threshold")`. No new fetch.
- `src/web/frontend/src/health.ts`: `ServiceHealth` gains `threshold?: number`.
- The existing strict-equality test in `tests/test_health.py`
  (`test_all_services_up`) gains the `threshold` key in its expected dict (same kind
  of change the toggles feature made when it added `capture`/`recognize`).

## The five stages

A horizontal strip (`Camera → Face detect → Embedding → Match → Decision`) with a
connector between stages. Each stage reflects the latest event:

| Stage | Content | Lit / idle rule |
|---|---|---|
| **Camera** | latest thumbnail (`frame.jpeg_b64`), else a placeholder box | lit when `capture` is on |
| **Face detect** | "face" / "no face" | green when `event.has_face`, dim otherwise |
| **Embedding** | "512-d vector" | active when `event.has_face` (a face → an embedding) |
| **Match** | a horizontal mini-bar: `distance` position against a `threshold` marker | green when `distance <= threshold` |
| **Decision** | a verdict badge — **ME** / not-me / no-face — plus `confidence` as a percentage | colored by verdict (me=green, not-me=amber, no-face=grey) |

`distance` and `confidence` are guarded (`?? 0`) like `CameraPane` already does, so a
partial event never crashes the view. The Match bar clamps `distance` into a fixed
display range (e.g. `0..max(2*threshold, distance)`) so the marker stays on-screen.

## Animation

On each new event, detected by a change in `event.ts`, a highlight pulses across the
strip left→right (~600 ms) via a CSS keyframe animation restarted by keying the strip
(or a pulse element) on `ts`. Between events the stages hold the latest state. No
JS animation loop; pure CSS. The pulse is cosmetic — the stages are fully readable
without it.

## Idle / empty states

- **Capture off** (`recognizer.capture` false): the whole strip is dimmed with a
  centered "capture is off — turn it on from the Live tab" message.
- **Capture on, recognizer off** (preview): the Camera stage is lit with the live
  thumbnail; Face detect → Decision are muted with "recognizer off — no inference".
- **Capture + recognizer on, no event yet** (`event` is null): "waiting for the first
  frame…".
- **Recognizer service down / threshold missing:** the Match bar hides its threshold
  marker and shows the raw distance; the rest renders from the event as usual.

## Layout & rendering

- Full-height view like Metrics: `h-[calc(100vh-46px-32px)]`, the strip centered
  with flex connectors, consistent with the header(46)+healthbar(32) budget.
- Hand-rolled with Tailwind classes + minimal inline SVG/CSS — **no new dependency**.
- The header, health bar, and telemetry socket stay mounted across tab switches (the
  view swaps only the body, as Metrics already does), so switching to Pipeline is
  instant and current.

## Components

- `src/web/frontend/src/components/PipelineView.tsx` — orchestrates the strip, the
  per-event pulse, and the idle states. An internal `Stage` helper renders one stage
  card (label, active/idle styling, body slot); an internal `MatchBar` renders the
  distance-vs-threshold bar. Kept in one file unless it grows unwieldy.
- `src/web/frontend/src/components/Header.tsx` — the tab control generalizes to three
  tabs (`live`, `metrics`, `pipeline`).
- `src/web/frontend/src/App.tsx` — the `view` union gains `"pipeline"`; renders
  `<PipelineView>` with the event/frame/recognizer slices.

## Testing

**Backend (pytest):**
- `/health` recognizer entry includes `threshold` from `/metrics` (extend
  `test_health.py`, including the strict-equality expected dict).

**Frontend (Vitest + RTL):**
- `PipelineView` renders the five stage labels (Camera / Face detect / Embedding /
  Match / Decision).
- A me-event (`has_face`, `is_me`, `distance <= threshold`) → Decision shows "me" and
  the confidence percentage; the Match bar marks it within threshold.
- A no-face event → Decision shows "no face" and Face detect is dim.
- Capture off → the "capture is off" idle message.
- Capture on + recognize off → the preview-idle "recognizer off" state.
- `Header` renders three tabs; clicking Pipeline calls `onViewChange("pipeline")`;
  omitting the tab props still renders no tabs (backward compatible).
- Animation motion is not asserted (the data and active/idle states are).

## Acceptance criteria

1. A third **Pipeline** tab sits alongside Live and Metrics; selecting it shows a
   five-stage strip (Camera → Face detect → Embedding → Match → Decision).
2. With capture + recognizer on, each incoming event updates the stages and pulses a
   highlight left→right; Decision shows the me/not-me/no-face verdict + confidence and
   Match shows distance against the threshold.
3. Capture-off and recognizer-off (preview) show clear idle states rather than a
   frozen or broken strip; a partial/missing-field event never crashes the view.
4. The threshold is surfaced via `/health`; when it is unavailable the Match stage
   degrades gracefully (raw distance, no marker).
5. Recognition, the capture loop, and Phases 1–4 behavior are unchanged; the header /
   health / telemetry socket stay mounted across tab switches.
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **Event cadence vs pulse duration:** at ~2 fps the ~600 ms pulse comfortably
  finishes before the next event; at higher fps the pulse simply restarts (keyed on
  `ts`) — no queue, no leak. Accepted.
- **"Embedding" stage is nominal:** we do not have the vector, so the stage only
  signals "a face was embedded." Honest labeling ("512-d vector") avoids implying more
  than we show. Accepted.
- **Threshold semantics:** `distance <= threshold` is the match rule
  (`matching.py`); the Match bar mirrors exactly that comparison so the visualization
  cannot disagree with the actual decision. Verified against `predict`.
- None blocking.
