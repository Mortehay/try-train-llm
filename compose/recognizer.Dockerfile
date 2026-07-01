# Recognizer + enroll image (shared). CPU-only.
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

FROM python:3.12-slim

# System deps: OpenCV runtime (libgl1/libglib), V4L2 tools, and a compiler for
# building insightface's native bits at install time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    v4l-utils \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv_bin /uv /uvx /bin/

WORKDIR /app

# Install Python deps first for layer caching.
COPY pyproject.toml .
RUN uv pip install --system --no-cache -r pyproject.toml

# Application code.
COPY src/ /app/src/
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models

# InsightFace caches models under this root (mounted models/ volume in compose).
# Shell form so $PORT (from compose/env) controls the bound port; default 8950.
CMD ["sh", "-c", "uvicorn recognizer.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8950}"]
