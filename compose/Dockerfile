# Use the official high-performance uv image to grab the binary
FROM ghcr.io/astral-sh/uv:0.6.0 AS uv_bin

# Standard clean python slim image for runtime
FROM python:3.11-slim

# Install system dependencies for headless OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

# Copy uv binary into our runtime environment
COPY --from=uv_bin /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Copy dependency definitions
COPY pyproject.toml .

# Sync dependencies using uv (creates a system-wide environment without a virtualenv venv inside container)
RUN uv pip install --system --no-cache -r pyproject.toml

# Copy injection script
COPY scripts/ /app/scripts/
RUN chmod +x /app/scripts/capture.py

CMD ["/bin/bash"]