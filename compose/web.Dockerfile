# Live dashboard collector. A Node stage builds the React (Vite) bundle; the
# runtime image is pure Python (FastAPI) — no Node.js in production.

# --- Stage 1: build the frontend bundle ---
FROM node:20-slim AS frontend
WORKDIR /build
COPY src/web/frontend/package.json src/web/frontend/package-lock.json ./
RUN npm ci
COPY src/web/frontend/ ./
RUN npm run build   # -> /build/dist

# --- uv for fast Python installs ---
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

# --- Stage 2: runtime ---
FROM python:3.12-slim
COPY --from=uv_bin /uv /uvx /bin/
WORKDIR /app

# The web service only needs FastAPI + websockets (uvicorn[standard]) + httpx.
RUN uv pip install --system --no-cache fastapi "uvicorn[standard]" httpx

COPY src/ /app/src/
# Authoritative bundle from the Node stage (overrides anything under src/).
COPY --from=frontend /build/dist/ /app/src/web/frontend/dist/

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

CMD ["sh", "-c", "uvicorn web.app:create_app --factory --host 0.0.0.0 --port ${WEB_PORT:-8960}"]
