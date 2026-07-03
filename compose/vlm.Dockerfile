# SmolVLM describe service. CPU-only (torch CPU wheels).
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv_bin /uv /uvx /bin/

WORKDIR /app

# CPU torch first (its own index), then the rest of the VLM service deps.
RUN uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu
# Pin transformers to a stable release that supports SmolVLM cleanly; the newest
# dev builds shift the API (renamed model classes, broken processor lookup).
RUN uv pip install --system --no-cache \
    "transformers==4.49.0" \
    accelerate \
    pillow \
    opencv-python \
    numpy \
    fastapi \
    "uvicorn[standard]" \
    python-multipart

COPY src/ /app/src/
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models/hf

CMD ["sh", "-c", "uvicorn vlm.app:create_app --factory --host 0.0.0.0 --port ${VLM_PORT:-8951}"]
