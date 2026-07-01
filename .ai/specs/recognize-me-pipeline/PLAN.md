# Plan — "Recognize Me" MLOps Learning Pipeline

Status: draft (ready to implement) · Date: 2026-06-09 · Type: implementation plan

## Goal

A personal **learning** project to build an end-to-end **MLOps pipeline** on the existing
Docker video-capture setup: enroll a face model of the user, serve live "is it me?"
recognition over the webcam stream, and — when "me" is detected — have a **local VLM**
describe the scene. The learning target is the **wiring between stages** (data → versioned
artifact → decoupled serving → API → observability → orchestration), not model depth.

Non-goal restated up front: this is **not** security/auth, not anti-spoofing, not
multi-person, not production. False-accepts are intentionally left unmeasured.

## Confirmed decisions (from grill session)

- **Compute:** CPU-only (Ryzen 5 7530U, 12 threads, 27 GB RAM, no CUDA GPU). All local.
- **Recognition model:** face **embeddings** via **InsightFace + onnxruntime** (pip wheels,
  no dlib compile; `buffalo_l` CPU model), threshold-based match.
- **VLM stage:** **SmolVLM-500M** via `transformers` + self-built FastAPI, in its **own
  container**, invoked **event-driven** only on "me" detection (bounds CPU latency).
- **Architecture:** offline **enroll** + online **serve**, split into vertical slices.
- **Data/eval:** ~20 "me" frames in varied conditions; hold out some to measure
  **false-reject** rate; persist chosen threshold in the artifact manifest.
- **Output surface (assumption):** JSON API + structured logs; annotated video deferred.

## Architecture

Three containers over `docker compose`, sharing a `models/` volume (artifacts) and
`workspace/frames/` (images). Only `serve` and `enroll` touch the camera.

```
  camera (/dev/video0)
        │
   [enroll]  one-shot: frames → detect → embed → models/me-vN.npz + manifest.json
        │  (writes artifact)                              │ (held-out eval frames)
        ▼                                                 ▼
   [serve]   FastAPI :8950  ── loads artifact ──► live loop: detect→embed→dist→me?/conf
        │                        /healthz /status /predict /metrics
        │  on "me" (debounced) POST frame
        ▼
   [vlm]     FastAPI :8001  SmolVLM-500M  /healthz /describe → text description
```

Key MLOps seam: `serve` never trains — it only **loads a versioned artifact**. `enroll`
never serves. That decoupling is the point.

### Proposed layout

```
src/
  common/        # frame source abstraction (webcam | file), embedder, distance, config
  enroll/        # build artifact + held-out split
  recognizer/    # serve FastAPI app + capture loop + debounce + vlm client
  vlm/           # SmolVLM FastAPI app
models/          # me-vN.npz + me-vN.manifest.json (git-ignored)
tests/
compose/         # + recognizer.Dockerfile, vlm.Dockerfile
```
`scripts/capture.py` is reused/adapted as the webcam frame source.

## Slices (vertical, user-verifiable; ordered by real dependency)

### Slice 0 — Enroll → versioned artifact  *(foundation; serve depends on it)*
- Frame-source abstraction (`webcam` | `file`) so everything is testable without a camera.
- `enroll`: capture/ingest ~20 "me" frames in varied conditions → detect largest face →
  embed → store reference embeddings (keep individual + mean) → write `models/me-v1.npz`
  and `models/me-v1.manifest.json` (date, n_samples, model, embedding_dim, threshold=default,
  held_out list). Reserve a held-out subset of "me" frames for Slice 2.
- **Verify:** `make enroll` → artifact + manifest exist; prints n_samples, embedding dim,
  intra-set distance stats.

### Slice 1 — Recognizer service  *(first useful path: "is it me?")*
- `serve` FastAPI: load artifact at startup; capture loop at 1–2 fps; per frame
  detect→embed→min distance to reference→`me` bool + `confidence`; keep latest result.
- Endpoints: `/healthz`, `/status` (latest), `/predict` (compute now), `/metrics` (counts).
- **Verify:** `docker compose up serve`; `curl :8950/predict` while on camera → `me:true`;
  step away → `me:false` / no-face. Files owned by you (uses the `group_add: video` fix).

### Slice 2 — Eval + threshold calibration  *(the MLOps eval lesson)*
- `eval` step: run recognizer over held-out "me" frames across candidate thresholds →
  **false-reject rate** table → pick threshold → persist to manifest (bump to `me-v2` or
  update in place with a version note). `serve` reads the persisted threshold.
- **Verify:** `make eval` prints FRR-vs-threshold table; chosen threshold saved; serve uses it.

### Slice 3 — VLM "describe" stage  *(the LLM integration)*
- `vlm` FastAPI + SmolVLM-500M: `/describe` (image → text), `/healthz`. Model loaded once.
- Wire `serve`: on **debounced** "me" detection (e.g. once per N seconds), POST the frame to
  `vlm/describe` **asynchronously** so the capture loop never blocks; log the description.
- **Verify:** `docker compose up`; appearing on camera logs `me detected` + a SmolVLM
  description + inference latency. Camera-absent → no VLM calls.

### Slice 4 — Observability & polish  *(optional)*
- Structured JSON logs, prediction/description counters at `/metrics`, graceful shutdown,
  compose `healthcheck` + `depends_on`. Optional: annotated MJPEG debug endpoint.
- **Verify:** `/metrics` shows counts; logs are structured; `compose down` is clean.

## Testing / verification strategy

- **Design for test:** inject the frame source (feed a saved `.jpg` instead of live camera)
  and make the embedder swappable — so unit/integration tests need no webcam.
- **Unit (pytest):** distance + threshold decision; manifest read/write + versioning;
  debounce logic; frame-source file mode.
- **Integration:** enroll on a fixture image → artifact asserted; `serve /predict` with a
  fixture "me" frame → `me:true`, a non-face frame → no-face; `vlm /describe` → non-empty
  string (mark `slow`; may be skipped in fast runs).
- **Manual e2e:** the per-slice `Verify` steps via `docker compose`.

## User-visible acceptance criteria

1. `make enroll` produces `models/me-v1.npz` + manifest from varied "me" frames.
2. `docker compose up serve` + `curl :8950/predict` → `{"me":true,"confidence":…}` on camera,
   `{"me":false}` / no-face when absent.
3. `make eval` prints a false-reject table and persists a chosen threshold that `serve` uses.
4. Full `docker compose up` → appearing on camera yields a **logged local-VLM description**,
   event-driven, without blocking capture.
5. Every service answers `/healthz`; logs are structured.

## Scope

**Included:** enroll/artifact/versioning, recognizer service + API, threshold eval, local
SmolVLM describe service, compose orchestration, basic observability, tests with injectable
frame source.

**Excluded:** anti-spoofing/liveness, false-accept measurement, multi-person, model registry
/ experiment tracking / retraining automation, cloud deploy, GPU, real-time (>2 fps), UI/
dashboard, auth on the APIs (localhost only).

## Assumptions (override if wrong)

- Output surface = JSON API + logs (annotated video deferred).
- Embedder = InsightFace + onnxruntime (decided); the `buffalo_l` model downloads on first
  run/build and is cached in the `models/` volume.
- Reference/eval images are the user's own, stored locally, git-ignored — privacy OK.
- Recognizer and enroll do **not** run at the same time (single camera consumer).

## Known risks / open questions

- **Embedder model download (resolved dlib risk):** InsightFace pulls the `buffalo_l` ONNX
  model (~300 MB) on first use — pre-fetch into the `models/` volume so builds/runs are
  reproducible offline. No source compilation (dlib avoided).
- **SmolVLM CPU latency (~1–10 s/image):** acceptable only because event-driven + debounced +
  async. If too slow, drop to Florence-2-base.
- **Single-camera contention:** two processes can't open `/dev/video0`; enroll captures
  first, then serve runs. Document in Makefile/README.
- **RAM:** ~10 GB free now; SmolVLM-500M (~1–2 GB) fits — close heavy apps before running.
- **False-accepts unmeasured** by design (only-me eval). Accepted for a learning project.
- **Open:** persistence — logs only, or a small DB for results/history? (affects Slice 4).

## Recommended next step

Implement **Slice 0 → 1** first (a working "is it me?" over the camera), then 2, 3, 4.
Route: `implementation-agent`. Consider a `project-memory-curator` note capturing the
pipeline architecture + the camera `video`-group gotcha once Slice 1 works.
