# Dashboard Phase 3 — Detection Gallery — Design Spec

Design spec · 2026-07-05 · Status: approved (pending implementation plan)

## Context

Phases 1–2 migrated the dashboard to React (Vite, Tailwind v4) and added per-service health
panels + client-side filter/search. Phase 3 adds a **detection gallery**: a short, live
history of recent "me" sightings — each a thumbnail with its timestamp/confidence and the
SmolVLM scene description when one is available — shown as a horizontal filmstrip under the
3-pane grid.

This is the third of the four-phase decomposition (foundation → frontend features →
**history/gallery** → metrics/charts). Phase 4 (metrics + historical charts) is out of scope.

## Goal

Retain a bounded history of recent "me" detections (thumbnail + timestamp + confidence +
optional description) and display it as a newest-first filmstrip in the dashboard, surviving
reconnect via the snapshot.

## Non-goals

- No persistence to disk — the history is an in-memory ring buffer, lost on restart (matches
  the existing `Collector`).
- No dependency on the (still-unverified) VLM describe path: entries appear from recognition
  alone; the description is attached when present and shown as "—" otherwise.
- No changes to recognition classification or the describe trigger's behavior.
- No metrics/charts (Phase 4).

## Approach (chosen: new `detection` telemetry type + collector ring buffer)

A new telemetry message type `detection` flows the same way as `event`/`log`/`frame`: emitted
by the recognizer, retained by the web collector, streamed to the browser over the existing
`/ws`, and included in the snapshot. Capture happens in the recognizer's capture loop, on a
throttle, independent of whether the VLM produced a description.

Rejected: (a) capturing only inside the describe path — the gallery would stay empty until the
VLM path is verified, conflicting with the "description optional" decision; (b) server-side
correlation of the separate `event` and `frame` streams in the collector — fragile timing-based
joining.

## Capture (recognizer)

- `common/telemetry.py`: add `detection_envelope(source, jpeg_b64, description, confidence, ts)`
  returning `{"type": "detection", "ts": ts, "source": source, "jpeg_b64": jpeg_b64,
  "description": description, "confidence": confidence}`, and `push_detection(jpeg_b64,
  description, confidence)` (no-op when telemetry is disabled, like `push_frame`).
- `recognizer/capture_loop.py`: a second throttle `self._gallery = FrameThrottle(interval=5.0)`.
  In the per-frame loop, when `pred.has_face and pred.is_me` **and** `self._gallery.due()`,
  emit `push_detection(encode_thumbnail(frame), self.recognizer.description, pred.confidence)`,
  wrapped in try/except so a bad frame never breaks the loop (same pattern as the existing
  thumbnail push). `description` is the recognizer's **latest known** description
  (`recognizer.description`, may be `None`); the same caption may therefore repeat across a few
  thumbnails until the VLM produces a new one — an accepted simplification.
- The reused `encode_thumbnail` produces a 240px-wide base64 JPEG (existing helper).

## Retain (web collector)

- `web/collector.py`: add `_detections = deque(maxlen=20)`; `record()` appends when
  `item["type"] == "detection"`; `snapshot()` gains `"detections": list(self._detections)`.
- `web/app.py`: add `"detection"` to `_ALLOWED` so `/ingest` accepts and broadcasts it.

## Render (frontend)

- `types.ts`: `DetectionItem { type: "detection"; ts: number; source: string; jpeg_b64: string;
  description?: string | null; confidence: number }`; add to `WsMessage`; extend `Snapshot`
  with `detections: DetectionItem[]`.
- `hooks/useTelemetrySocket.ts`: on `"detection"` prepend to a `detections` state capped at 20;
  on snapshot set `detections` from the payload (newest-first, capped); return `detections`
  alongside `events`/`logs`/`frame`.
- `components/GalleryStrip.tsx`: a horizontal, scrollable strip (`overflow-x-auto`) of
  newest-first cards; each card shows the thumbnail `<img>` (`data:image/jpeg;base64,…`), a
  `time · conf` line, and the description as a caption (dimmed "—" when null/empty). An empty
  gallery shows a muted "no detections yet" placeholder.
- `App.tsx`: render `<GalleryStrip detections={detections} />` under the grid; the grid height
  becomes `calc(100vh-46px-32px-120px)` and the gallery is a fixed `h-[120px]`.

## Testing

**Backend (pytest):**
- `detection_envelope` returns the exact shape; `push_detection` is a no-op when telemetry is
  disabled and sends the envelope when enabled (existing telemetry test patterns).
- `Collector`: a `detection` item is retained, capped at 20 (append 25 → keep last 20),
  and appears in `snapshot()["detections"]`.
- Capture loop: with a fake source (a few "me" frames), a fake clock driving
  `FrameThrottle`, and monkeypatched `telemetry.push_detection`, exactly one detection is
  emitted per throttle window and none for not-me/no-face frames.
- `/ingest` accepts `{"type": "detection", ...}` and it reaches the snapshot.

**Frontend (Vitest + RTL):**
- `useTelemetrySocket`: a `detection` message prepends and caps at 20; a snapshot populates
  `detections`.
- `GalleryStrip`: renders a card with the thumbnail (`src` is the data URI) and description;
  renders "—" for a null-description entry; shows the empty placeholder for `[]`.

## Acceptance criteria

1. A filmstrip under the 3-pane grid fills with recent "me" thumbnails, newest-first,
   throttled to ~1 per 5s; each is captioned with the scene description when available and "—"
   otherwise.
2. Detections survive a websocket reconnect (delivered in the snapshot); the history caps at 20.
3. Entries appear from recognition alone — no dependency on the VLM describe path succeeding.
4. Recognition classification and the describe trigger are unchanged; Phases 1–2 behavior
   (telemetry streaming, reconnect, caps, health, filters) is preserved.
5. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **Repeated captions:** because `description` is the latest known value (never cleared), the
  same caption can appear on several consecutive thumbnails until a new describe replaces it.
  Accepted; a later cosmetic pass could dedupe adjacent identical captions.
- **Vertical space:** the fixed 120px filmstrip reduces the 3-pane grid height; the
  `calc(100vh-46px-32px-120px)` value must match the header (46px) + health bar (32px) +
  gallery (120px) so nothing overflows.
- **Thumbnail volume:** at ~1 detection/5s with a 240px JPEG, 20 retained frames is a small,
  bounded payload — safe for the snapshot and the ring buffer.
- None blocking.
