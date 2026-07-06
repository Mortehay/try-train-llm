# Recognizer Activity Logging — Design Spec

Design spec · 2026-07-06 · Status: approved (pending implementation plan)

## Context

The dashboard's Logs pane is almost always empty. Investigation confirmed the
recognizer emits **no INFO-level logs during normal operation** — only `warning`
lines on errors (camera reconnect, model-load failure, a detection exception), and
the describe path uses a bare `print()` that the telemetry log handler never
captures. Recognition results flow to the Events pane (`event` telemetry) and frames
to the Camera pane (`frame` telemetry); nothing describes *activity* in the Logs
pane. So turning on object detection did not "break" logging — there was simply
nothing being logged. (The telemetry log pipeline itself is healthy: a headless repro
showed logs flow through to the browser under detection load with zero drops.)

This feature makes the recognizer **log its activity** so the Logs pane becomes
useful: recognition decisions, object-detection results, and describe captions.

## Goal

Emit INFO-level activity logs from the recognizer — per-frame recognition results,
per-cycle object-detection summaries, and each new describe caption — so the existing
Logs pane shows a live, informative feed. Purely additive; no telemetry, collector,
or frontend changes.

## Non-goals

- No throttling / dedup / transition-only logging — "Verbose" was chosen: log every
  recognition frame and every detection cycle.
- No new telemetry type — reuse the existing log handler (`log` envelopes).
- No collector or frontend changes (the Logs pane already renders `log` telemetry).
- No change to recognition classification, the detect-me pipeline, or the object
  detector's detection behavior — only log lines are added.

## Approach (chosen: inline INFO logging where the data already exists)

Add `logging.getLogger("recognizer").info(...)` calls in the capture loop (recognition
per frame, detection per cycle) and the describe trigger (each new caption). These
records are captured by the telemetry `TelemetryLogHandler` (already attached to the
root logger at INFO) → posted to the web `/ingest` → broadcast over `/ws` → rendered
in the Logs pane with `source: "recognizer"`. No new plumbing.

Rejected: (a) a dedicated "activity" telemetry type — the log path already exists and
works, so a new type is needless plumbing; (b) an injected `ActivityLogger` class —
overkill scaffolding for a handful of log calls; inline logging with one small pure
formatter is simpler and equally testable.

## What gets logged (Verbose)

- **Recognition** — inside the existing `recognize_enabled` block of `_consume`, after
  `process_frame` (≈2/s):
  - `me ✓ conf=0.82 dist=0.18` when `has_face and is_me`
  - `not-me dist=0.55` when `has_face and not is_me`
  - `no face` when `not has_face`
  - Confidence/distance formatted to 2 decimals.
- **Object detection** — inside the detect block of `_consume`, after
  `detector.detect(frame)` (≈1/s, only when `detect_enabled`):
  - `objects: 2× person, 1× laptop` — via a pure helper `summarize_detections(boxes)`
  - `objects: none` when the list is empty.
- **Describe** — in `DescribeTrigger._run`, when the VLM returns a caption:
  - `describe: a person at a desk`
  - The existing failure `print(f"[!] describe failed: {exc}")` becomes
    `logging.getLogger("recognizer").warning("describe failed: %s", exc)` so errors
    also surface in the pane.

All logs use `logging.getLogger("recognizer")` at INFO (captured by the telemetry
handler; `source` becomes `"recognizer"`).

## Components

- `src/common/object_detector.py`: add `summarize_detections(boxes: list) -> str` — a
  pure function aggregating detections into a `"2× person, 1× bus"` string (counts per
  label, ordered by count descending then label; `"none"` for an empty list).
- `src/recognizer/capture_loop.py`: a module logger `_log` already exists
  (`logging.getLogger("recognizer")`). Add:
  - a recognition log line after `pred = self.recognizer.process_frame(frame)`;
  - a detection log line after computing `boxes` in the detect branch.
  These sit alongside the existing pushes, adding no new control flow.
- `src/recognizer/describe_trigger.py`: add a module logger; log the caption on
  success and convert the failure `print` to `warning`.

## Data flow (unchanged pipeline, new records)

`recognizer.info(...)` → root logger → `TelemetryLogHandler.emit` → `log_envelope`
→ `TelemetryClient` queue → HTTP POST `/ingest` → `Collector` logs deque → `/ws`
broadcast → `useTelemetrySocket` `logs` state → `LogsPane`. Volume rises by ≈3
records/s (2 recognition + 1 detection), for ≈6 telemetry posts/s total including the
existing event/frame pushes — well within the 256-slot queue (verified by the repro:
zero drops).

## Error handling

- Logging calls cannot meaningfully fail; no new try/except needed. The recognition
  and detection log lines read already-computed, guarded values (`pred`, `boxes`).
- The describe success/failure logging replaces an existing `print`; the surrounding
  `try/except` in `_run` is unchanged (a describe failure still never kills the loop).

## Testing

**Backend (pytest):**
- `summarize_detections`: `[]` → `"none"`; `[person, person, bus]` →
  `"2× person, 1× bus"` (count aggregation + ordering); single item → `"1× cup"`.
- Capture loop (`caplog` at INFO, fakes for recognizer/source/detector):
  - `recognize_enabled` on → a per-frame recognition record with the correct text for
    a me / not-me / no-face `Prediction`.
  - `detect_enabled` on → an `objects: …` record per cycle matching the fake
    detector's boxes; `objects: none` for an empty list.
  - both flags off → no activity records emitted.
- `DescribeTrigger`: a successful describe (fake client returning a caption) logs a
  `describe: <caption>` INFO record (assert via `caplog`); a raising client logs a
  `warning` and does not raise.

## Acceptance criteria

1. With the recognizer running and AI Recognizer on, the Logs pane shows a live
   per-frame recognition feed (`me ✓ …` / `not-me …` / `no face`).
2. With Object detection on, the Logs pane shows a per-cycle `objects: …` summary.
3. Each new describe caption appears as a `describe: …` line; describe failures appear
   as warnings.
4. Recognition classification, the detect-me pipeline, and object-detection behavior
   are unchanged; no telemetry/collector/frontend changes.
5. Both suites pass: `make test` (Python) and `make web-test` (frontend, unaffected).

## Risks / open questions

- **Noise:** Verbose logging fills the 500-line pane in ~4 minutes and is chatty in
  the recognizer console. Accepted by choice; a later throttle/dedup pass is a trivial
  follow-up if desired.
- **Console volume:** these INFO logs also print to the recognizer's stdout handler.
  Acceptable for a dashboard dev tool; not changed here.
- None blocking.
