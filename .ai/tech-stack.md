# Tech Stack

## Runtime

- Language: Python 3.12 (`python:3.12-slim`)
- Framework: none (stdlib + OpenCV)
- Package manager: **uv** (`uv pip install --system --no-cache -r pyproject.toml`)

## Dependencies

- Python: `opencv-python` (capture/resize/encode), `requests` (external stream)
- System (headless OpenCV): `libgl1`, `libglib2.0-0`, `v4l-utils`

## Containerization

- docker compose (`compose/docker-compose.yml` + `compose/Dockerfile`)
- `network_mode: host`; device passthrough `/dev/video0`; runs as `${UID}:${GID}`
- Volumes: `../workspace/frames` → `/app/workspace/frames`, `../scripts` → `/app/scripts`

## Commands

See `.ai/commands.md`.

## Conventions

- File naming: lowercase, hyphenated dirs; `snake_case.py`
- Component/module patterns: single-file CLI scripts, `main()` + `if __name__ == "__main__"`
- Testing patterns: none yet
