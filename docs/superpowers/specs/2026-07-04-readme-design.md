# README.md — Design Spec

Design spec · 2026-07-04 · Status: approved (pending implementation plan)

## Goal

Add a root `README.md` that serves as the human-facing front door for the
`recognize-me` repository: what the project is, how to run it, and the end-to-end
MLOps story — aimed at future-me and anyone browsing the GitHub repo
(portfolio / learning showcase).

## Audience & tone

- **Primary reader:** the author (future-me) + GitHub browsers.
- **Tone:** honest engineering — showcases the MLOps learning arc, but flags what
  is verified vs in-progress rather than overselling.

## Non-goals

- Not an end-user manual or API reference.
- Not a duplicate of `.ai/` docs — the README is self-contained for a visitor but
  **links** to `.ai/` and `docs/superpowers/` for depth (avoids doc drift).
- No CI badges, contribution guide, or license boilerplate beyond a one-line note.

## Structure (Approach A — narrative MLOps front door)

Ordered sections:

1. **Title + tagline** — `recognize-me`; one line: a CPU-only, Dockerized MLOps
   pipeline that learns your face from a webcam and recognizes you live, with a
   real-time websocket dashboard.
2. **What it is** — 2–3 sentences: a personal learning project exploring end-to-end
   MLOps (data → versioned artifact → serving → observability) on face recognition;
   local, CPU-only, Docker.
3. **Architecture diagram** — ASCII pipeline:
   `camera → enroll (versioned artifact) → recognizer :8950 → (event-driven)
   SmolVLM describe :8951 → telemetry → web dashboard :8960`, with the offline
   enroll/eval side shown.
4. **Quickstart** — prerequisites (Docker + Docker Compose, a V4L2 webcam at
   `/dev/video0`, Linux), then the minimal path:
   - `make enroll-webcam` — capture ~30 frames of your face → versioned artifact
   - `make serve` — recognizer on `:8950`; `curl localhost:8950/predict`
   - `make dashboard` — recognizer + web UI on `:8960` (open in a browser)
   - `make test` — unit tests (no camera/model needed)
5. **How it works — the MLOps slices** — one blurb each: Slice 0 enroll→artifact ·
   Slice 1 recognizer service · Slice 2 threshold eval · Slice 3 local VLM describe ·
   Dashboard (telemetry → websocket UI).
6. **Tech stack** — Python 3.12, uv, Docker Compose, InsightFace + onnxruntime
   (embeddings), FastAPI, SmolVLM via transformers (CPU), vanilla-JS dashboard —
   all CPU-only.
7. **Status** — ✅ verified end-to-end: capture, enroll, recognize, eval, dashboard ·
   ⚠️ in-progress/unverified: the VLM describe inference path · caveat: recognition
   is pose/lighting-sensitive — re-enroll or `make eval` to recalibrate.
8. **Commands** — a compact `make` table (the core targets), linking to
   `.ai/commands.md` for the full list.
9. **Repo layout & docs** — short directory tree + links to `.ai/` (project-context,
   tech-stack, decisions) and `docs/superpowers/` (specs, plans).

## Content sources (ground truth to draw from, not invent)

- Ports/commands: `Makefile`, `compose/docker-compose.yml`, `.ai/commands.md`.
- Architecture/slices: `.ai/project-context.md`,
  `.ai/specs/recognize-me-pipeline/PLAN.md`, `docs/superpowers/specs/`.
- Tech stack: `.ai/tech-stack.md`, `pyproject.toml`.
- Status/caveats: known from the build — VLM path unverified; recognition
  pose/lighting-sensitive; threshold reset to 0.35 by re-enroll, tunable via eval.

## Acceptance criteria

1. `README.md` exists at repo root, rendering cleanly as GitHub Markdown.
2. Contains all nine sections above, in order.
3. Every command shown matches a real `make` target; every port matches compose
   (8950 recognizer, 8951 vlm, 8960 web).
4. The Status section names the unverified VLM path and the pose/lighting caveat.
5. Links to `.ai/` and `docs/superpowers/` resolve to existing paths.
6. No invented features — only what exists in the repo.

## Verification

- Manual: render the README (GitHub preview or a Markdown viewer); click each link.
- Cross-check every command against `Makefile` and every port against
  `compose/docker-compose.yml`.

## Risks / open questions

- **Doc drift:** README duplicates some `.ai/` content (commands, stack). Mitigation:
  keep README high-level and link to `.ai/` for the authoritative detail.
- None blocking.
