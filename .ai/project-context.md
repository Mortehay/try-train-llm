# Project Context

## Purpose

**video-stream-analyzer** captures frames
from a camera source, downscales them, and writes JPEGs for downstream timeline analysis.
Used by the operator/developer to turn a short webcam or external-camera clip into a
sequence of frames that tooling (or the project skill) can describe.

## Architecture

- **Capture engine** — `scripts/capture.py`: argparse CLI; opens a source, samples at a
  target FPS for a fixed duration, resizes each frame to 384×384, writes `frame_NNNN.jpg`.
- **Sources** — laptop webcam via V4L2 (`/dev/video0`) or external Arduino/ESP32 MJPEG over HTTP.
- **Runtime** — Docker (host networking, `/dev/video0` passthrough, runs as host `UID:GID`).
- **Output** — `workspace/frames/` on the host (git-ignored).
- **Analysis** — `.agent/skills/video-stream-analyzer/SKILL.md` interprets the frame sequence.

Data flow: camera → `capture.py` (sample + resize) → `workspace/frames/*.jpg` → skill/tooling → text summary.

## Constraints

- Frame sampling kept at **1–2 FPS**, frames downscaled to 384×384 to protect host RAM/CPU.
- Linux + V4L2 webcam assumed; external mode needs a reachable MJPEG HTTP URL.
- Never commit captured frames — `workspace/` and `*.jpg` are git-ignored.

## Important paths

- Source: `scripts/capture.py`
- Tests: none yet
- Docs: `AGENTS.md`, `.ai/`
- Config: `pyproject.toml`, `compose/Dockerfile`, `compose/docker-compose.yml`, `Makefile`
