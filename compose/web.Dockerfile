FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=uv_bin /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml .
RUN uv pip install --system --no-cache -r pyproject.toml
COPY src/ /app/src/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
CMD ["sh", "-c", "uvicorn web.app:create_app --factory --host 0.0.0.0 --port ${WEB_PORT:-8960}"]
