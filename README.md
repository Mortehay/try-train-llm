# recognize-me

A CPU-only, Dockerized **MLOps pipeline** that learns your face from a webcam and recognizes you live — with a real-time websocket dashboard.

> A personal learning project exploring end-to-end MLOps — data → versioned model artifact → serving → observability — on a face-recognition task. Everything runs locally on CPU via Docker.

## Architecture

```
                offline                                online
  webcam ──► enroll ──► models/me-vN.npz ───► recognizer ──(event:"me")──► SmolVLM
 /dev/video0    │       (+ manifest,           service :8950   describe    describe :8951
               │         threshold)             detect→embed→match            │
               ▼                                      │                       │
             eval (calibrate threshold)               └── telemetry (events, logs, thumbnails)
                                                                  │
                                                                  ▼
                                                      web dashboard :8960 ◄── browser
                                                   (live feed · logs · thumbnail)
```

## What it is

`recognize-me` captures frames from a webcam, learns your face, and classifies the live
stream as "me / not me" in real time. It's built as an **end-to-end MLOps pipeline** —
data, a versioned model artifact, decoupled serving, and observability — kept deliberately
simple: local, CPU-only, orchestrated with Docker Compose.

## Quickstart

**Prerequisites:** Linux with Docker + Docker Compose, and a V4L2 webcam at `/dev/video0`.

```bash
make enroll-webcam   # capture ~30 frames of your face → versioned model artifact
make serve           # recognizer API on :8950
curl localhost:8950/predict      # {"is_me": true, "confidence": ...} when you're on camera

make dashboard       # recognizer + web UI on :8960 — open http://localhost:8960
make test            # unit tests (no camera or model download needed)
```

Enroll before serving — the recognizer loads the artifact at startup.

## How it works

Built as thin, independently verifiable slices:

- **Slice 0 — Enroll → artifact.** Capture face frames, compute InsightFace embeddings,
  write a **versioned artifact** (`models/me-vN.npz` + a manifest holding the match
  threshold). Data becomes a model, decoupled from serving.
- **Slice 1 — Recognizer service.** A FastAPI service loads the artifact and classifies the
  live stream (`/predict`, `/status`, `/metrics`). It never trains — it only serves.
- **Slice 2 — Threshold eval.** Measure the false-reject rate on held-out frames and
  calibrate the match threshold (`make eval`).
- **Slice 3 — Local VLM describe.** When you're recognized, a local **SmolVLM** service
  describes the scene — event-driven, so the heavy model never blocks recognition.
- **Dashboard.** Every service pushes telemetry (events, logs, thumbnails) to a collector
  that streams to a three-column browser dashboard over a websocket.

## Tech stack

Python 3.12 · [uv](https://github.com/astral-sh/uv) · Docker Compose ·
**InsightFace + ONNX Runtime** (face embeddings) · **FastAPI** + Uvicorn ·
**SmolVLM** via Transformers · vanilla-JS dashboard. CPU-only throughout — no GPU required.

## Status

- ✅ **Verified end-to-end:** capture, enroll, recognize (`/predict`), threshold eval, and the live dashboard.
- ⚠️ **In progress / unverified:** the SmolVLM *describe* inference path — the service builds and loads, but end-to-end description output is not yet confirmed.
- ⚠️ **Known caveat:** recognition is pose/lighting-sensitive. If it stops recognizing you, **re-enroll** in your current conditions (`make enroll-webcam`) or recalibrate the threshold (`make eval`).

## Commands

| Command | What it does |
|---|---|
| `make enroll-webcam` | Capture ~30 webcam frames → versioned artifact (Slice 0) |
| `make serve` | Recognizer service on `:8950` (Slice 1) |
| `make eval` | Calibrate the match threshold (Slice 2) |
| `make serve-all` | Recognizer + local SmolVLM describe on `:8951` (Slice 3) |
| `make dashboard` | Recognizer + web dashboard on `:8960` |
| `make test` | Run the unit tests (no camera/model needed) |

See [`.ai/commands.md`](.ai/commands.md) for the full target list.

## Repo layout

```
src/
  common/     config, frame sources, embedder, matching, artifact, telemetry
  enroll/     build a versioned face artifact
  recognizer/ recognition service + capture loop
  eval/       threshold calibration
  vlm/        local SmolVLM describe service
  web/        telemetry collector + dashboard
compose/      Dockerfiles + docker-compose.yml
tests/        unit tests (fakes; no camera/model)
.ai/          project context, tech stack, commands, decisions
docs/         design specs & implementation plans
```

More detail: [`.ai/project-context.md`](.ai/project-context.md),
[`.ai/tech-stack.md`](.ai/tech-stack.md), [`.ai/decisions/`](.ai/decisions/),
[`docs/superpowers/`](docs/superpowers/).

---

*Personal learning project — not production software.*
