# Object Detection Overlay — Design Spec

Design spec · 2026-07-06 · Status: approved (pending implementation plan)

## Context

Today the recognizer runs one model: InsightFace, which detects faces and embeds
the largest one to decide "me / not-me". The dashboard shows that decision (events,
gallery, metrics, the Pipeline tab). This feature adds a **second, independent
capability**: a general object detector (YOLOv8n, COCO-80) that boxes everything it
sees in the video, drawn as green rectangles over the Live camera feed, turned on by
a **new switch next to the existing AI Recognizer toggle**.

The existing "detect me" pipeline is **not modified, upgraded, or removed** — this is
purely additive. The object overlay is a separate model, a separate runtime flag, and
a separate switch.

## Goal

Let the operator turn on a live object-detection overlay: every frame shown in the
Live camera pane is annotated with green boxes (label + confidence) for all objects
the YOLOv8n model detects, controlled by an independent switch, with the face
"detect-me" behavior untouched.

## Non-goals

- **No change to the face-recognition pipeline** — embedder, `predict`, events,
  gallery, metrics, the Pipeline tab, and the AI Recognizer toggle are untouched.
- **No me/person correlation** — the object overlay does not try to match the "me"
  face to a YOLO "person" box (would need cross-model IoU matching). Future work.
- **No object tracking** across frames, no per-class filter UI, no GPU.
- No change to how the camera is owned or to the capture/recognize toggles' behavior.

## Approach (chosen: A — recognizer-side detector on throttled frames, boxes ride the frame)

The recognizer already owns the camera and the capture loop, so the object detector
runs there behind a new `detect` runtime flag. It runs **only on the frames already
being pushed as thumbnails** (the existing ~1 s throttle), so YOLO executes ~1×/s
(bounded CPU) and the boxes are perfectly synced to the frame the browser renders.
The boxes travel **inside the `frame` telemetry payload**, so there is no
separate-stream synchronization problem. A third switch flips the flag via the
existing `/control` proxy; `/health` surfaces the flag.

Rejected: (B) a separate `boxes` telemetry message — reintroduces the frame/boxes
sync problem the throttle-and-attach approach avoids; (C) running detection on every
captured frame (~2×/s) — double the CPU for frames the browser never sees.

## Object detector (new module: `src/common/object_detector.py`)

Mirrors the existing `Embedder` abstraction (a `Protocol` + a fake + a lazy ONNX
impl):

- `Detection` = `{"bbox": [x1, y1, x2, y2], "label": str, "confidence": float}` where
  the bbox is **normalized to 0–1** of the frame width/height (so the frontend scales
  it to any display size).
- `ObjectDetector` Protocol: `detect(frame: np.ndarray) -> list[Detection]`.
- `FakeObjectDetector(detections)` — returns a fixed list; for loop/integration tests.
- `YoloObjectDetector` — lazy-loads `yolov8n.onnx` via `onnxruntime`
  (`CPUExecutionProvider`, already a dependency). `detect()`:
  1. **letterbox** the frame to 640×640 (aspect-preserving pad), transpose to NCHW,
     scale to 0–1 float32;
  2. run the session;
  3. decode the `1×84×8400` output (4 bbox + 80 class scores per anchor), keep boxes
     over the **confidence threshold (0.35)**;
  4. **NMS** (IoU 0.45) to dedupe;
  5. undo the letterbox, clip, and normalize boxes to 0–1; map class index → COCO-80
     label (a vendored constant list);
  6. cap at **20** detections (highest-confidence first).
- **Model file:** `yolov8n.onnx` under `MODELS_DIR` (default `models/`). A
  `make fetch-yolo` target + a small `scripts/fetch_yolo.py` downloads a pinned
  HuggingFace-hosted `yolov8n.onnx` into `models/` (cached, gitignored — same pattern
  as `buffalo_l`). If the file is absent at load time, `YoloObjectDetector.detect()`
  logs once and returns `[]` — the toggle degrades gracefully, never crashes the loop.
  The spec pins a specific HF repo/revision; a manual `ultralytics export` fallback is
  documented in the fetch script's docstring.

## Recognizer integration

- `common/config.py`: add `detect_autostart` (env `DETECT_AUTOSTART`, default
  **False**).
- `recognizer/app.py`: build a `YoloObjectDetector` (lazy; the model only loads on
  first `detect()` when the flag is on) and pass it into the capture loop; init the
  loop's `detect_enabled` from `config.detect_autostart`.
- `recognizer/capture_loop.py`: add a `detect_enabled` flag (like
  `capture_enabled`/`recognize_enabled`). In `_consume`, where the thumbnail is
  already pushed on `self._thumb.due()`, when `detect_enabled` is on run
  `self.detector.detect(frame)` and pass the boxes into the frame telemetry push;
  wrapped in try/except so a detector failure never breaks the loop. When
  `detect_enabled` is off, push the frame with no boxes and run no detection.
- `POST /control` already applies arbitrary `{capture?, recognize?}`; extend it to
  also accept `detect`. `GET /status` reports `detect` (read from the loop). These
  ride the existing control plumbing.

## Telemetry

- `common/telemetry.py`: `frame_envelope(source, jpeg_b64, ts, boxes=None)` gains an
  optional `boxes` field — included as `"boxes": boxes` only when non-empty (kept
  backward-compatible: absent when the overlay is off). `push_frame(jpeg_b64,
  boxes=None)` forwards it.
- `web/app.py`: `frame` is already in `_ALLOWED`; the collector already stores the
  latest frame — `boxes` rides along inside it with no collector change.

## Web + frontend

- `web/health.py`: the recognizer entry surfaces `detect` from `/status` (alongside
  the existing `capture`/`recognize`). `web/app.py`'s `/control` proxy already
  forwards arbitrary patches — no change.
- `health.ts`: `ServiceHealth` gains `detect?: boolean`.
- `types.ts`: `DetectionBox = {bbox: [number, number, number, number]; label: string;
  confidence: number}`; `FrameItem` gains `boxes?: DetectionBox[]`.
- `components/ControlToggles.tsx`: a **third switch "Object detection"** next to "AI
  Recognizer", reflecting `recognizer.detect`, posting `{detect}` via the existing
  `postControl`, optimistic-update + revert on failure, **disabled when capture is
  off** (same rule as the recognize switch). Independent of the recognize switch.
- `components/CameraPane.tsx`: render `frame.boxes` as absolutely-positioned green
  rectangles over the frame `<img>` (a relatively-positioned wrapper), each scaled
  from the normalized bbox (`left/top/width/height` as percentages) with a small
  `label conf%` tag. No boxes when `boxes` is absent/empty. Existing camera rendering
  (thumbnail + latest prediction) is unchanged.

## Error handling

- Missing model file / detector load failure → `detect()` returns `[]` + one log line;
  the loop keeps running and the toggle simply produces no boxes.
- Per-frame detection wrapped in try/except in the loop (a bad frame never breaks it).
- The `/control` proxy already returns 502 on an unreachable recognizer.
- Frontend: absent/empty `boxes` renders no overlay; malformed boxes are ignored by
  the scaling guard.

## Testing

**Backend (pytest):**
- `YoloObjectDetector` post-processing against a **fake onnxruntime session** returning
  a crafted `1×84×8400` tensor: correct decode, threshold filtering, NMS dedupe,
  letterbox-undo + 0–1 normalization, class→label mapping, the 20-box cap. Letterbox
  math tested directly.
- `FakeObjectDetector` returns its fixed list.
- Capture loop with a fake detector: `detect_enabled=True` → frame pushed **with**
  boxes on the throttled frame; `detect_enabled=False` → frame pushed with **no**
  boxes and `detect()` not called; a detector that raises → loop continues, frame
  still pushed.
- `frame_envelope`/`push_frame` carry `boxes` when provided, omit it when None.
- Recognizer `POST /control {detect}` flips the flag; `/status` and `/health` report
  `detect`.

**Frontend (Vitest + RTL):**
- `CameraPane` renders one positioned box per detection (assert count + a label) and
  none when `boxes` is empty/absent; the box position derives from the normalized bbox.
- `ControlToggles` renders the third "Object detection" switch, posts `{detect}` on
  click, is disabled when capture is off, and is independent of the recognize switch.

## Acceptance criteria

1. A new "Object detection" switch sits next to "AI Recognizer"; turning it on (with
   capture on) draws green boxes with labels over the Live camera feed for the objects
   YOLOv8n detects; turning it off removes them and stops detection.
2. The switch is independent of "AI Recognizer" — either can be on without the other
   (both require capture on).
3. The existing detect-me behavior (events, gallery, metrics, Pipeline tab, the AI
   Recognizer toggle) is **unchanged** whether the object overlay is on or off.
4. `make fetch-yolo` obtains `yolov8n.onnx`; a missing model degrades to "no boxes"
   with a log line, not a crash.
5. Detection runs ~1×/s (on throttled thumbnail frames) and boxes stay synced to the
   displayed frame; CPU stays within budget at ~2 fps capture.
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **Pinned model URL stability:** the spec pins a specific HF repo + revision for
  `yolov8n.onnx`; if it vanishes, the documented `ultralytics export` fallback
  regenerates it. `make fetch-yolo` is idempotent and cached.
- **CPU budget:** YOLOv8n (~50–120 ms) + InsightFace on the same ~2 fps loop; because
  detection runs only on the ~1 s-throttled frame, added load is ~1 inference/s.
  Accepted; if it ever lags, the thumbnail throttle already bounds it.
- **COCO-80 label noise:** low-confidence / misclassified boxes are bounded by the 0.35
  threshold + 20-box cap; a per-class filter is a future refinement.
- **Coordinate correctness:** boxes are normalized to the full frame and the overlay
  scales by percentage, so they stay aligned regardless of thumbnail size or letterbox
  padding (the letterbox is undone before normalizing). Verified in the detector tests.
- None blocking.
