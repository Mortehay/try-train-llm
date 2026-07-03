# Live dashboard collector. Pure FastAPI — no heavy CV/ML deps needed.
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

FROM python:3.12-slim

COPY --from=uv_bin /uv /uvx /bin/

WORKDIR /app

# The web service only needs FastAPI + websockets (uvicorn[standard]) + httpx.
RUN uv pip install --system --no-cache fastapi "uvicorn[standard]" httpx

COPY src/ /app/src/
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

CMD ["sh", "-c", "uvicorn web.app:create_app --factory --host 0.0.0.0 --port ${WEB_PORT:-8960}"]
