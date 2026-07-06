# Default configuration parameters
DURATION ?= 5
FPS ?= 2
OUTPUT_DIR ?= ./workspace/frames
ARDUINO_URL ?= http://192.168.4.1:80/stream

# Export environment variables for proper host file permissions inside Docker
export UID := $(shell id -u)
export GID := $(shell id -g)

.PHONY: help build run-laptop run-external shell clean build-recognizer build-vlm enroll enroll-webcam fetch-yolo eval serve serve-all test build-web dashboard web-dev web-test

help:
	@echo "Video Stream Analyzer Management Utilities:"
	@echo "  make build            Build the uv-accelerated capture image"
	@echo "  make run-laptop       Capture frames using the laptop webcam (/dev/video0)"
	@echo "  make run-external     Capture frames from an external Arduino/ESP32 URL stream"
	@echo "  make shell            Access the capture container shell interactively"
	@echo "  make clean            Clear all captured JPEG frames from the local workspace"
	@echo "  --- recognize-me pipeline ---"
	@echo "  make build-recognizer Build the recognizer/enroll image"
	@echo "  make enroll           Enroll from images in ./workspace/enroll (Slice 0)"
	@echo "  make enroll-webcam    Enroll by capturing ~30 live webcam frames (Slice 0)"
	@echo "  make fetch-yolo       Download yolov8n.onnx into ./models for the object-detection overlay"
	@echo "  make eval             Calibrate the match threshold from held-out frames (Slice 2)"
	@echo "  make serve            Run the recognizer service on :8950 (Slice 1)"
	@echo "  make serve-all        Run recognizer + local SmolVLM describe service (Slice 3)"
	@echo "  make test             Run the unit tests (no camera/model needed)"

build:
	docker compose -f compose/docker-compose.yml build

run-laptop:
	@mkdir -p $(OUTPUT_DIR)
	docker compose -f compose/docker-compose.yml run --rm vision-analyzer python3 /app/scripts/capture.py --source laptop --duration $(DURATION) --fps $(FPS) --output $(OUTPUT_DIR)

run-external:
	@mkdir -p $(OUTPUT_DIR)
	docker compose -f compose/docker-compose.yml run --rm vision-analyzer python3 /app/scripts/capture.py --source external --url $(ARDUINO_URL) --duration $(DURATION) --fps $(FPS) --output $(OUTPUT_DIR)

shell:
	docker compose -f compose/docker-compose.yml run --rm vision-analyzer /bin/bash

clean:
	@echo "Removing captured assets from $(OUTPUT_DIR)..."
	rm -rf $(OUTPUT_DIR)/*.jpg

# --- recognize-me pipeline ---

build-recognizer:
	docker compose -f compose/docker-compose.yml build recognizer

enroll: build-recognizer
	@mkdir -p ./workspace/enroll ./models
	docker compose -f compose/docker-compose.yml run --rm enroll

enroll-webcam: build-recognizer
	@mkdir -p ./models
	docker compose -f compose/docker-compose.yml run --rm enroll \
		python -m enroll --source webcam --num-frames 30

fetch-yolo:
	@mkdir -p ./models
	python scripts/fetch_yolo.py

eval: build-recognizer
	docker compose -f compose/docker-compose.yml run --rm eval

serve: build-recognizer
	docker compose -f compose/docker-compose.yml up recognizer

build-vlm:
	docker compose -f compose/docker-compose.yml build vlm

# Recognizer + local SmolVLM; VLM_ENABLED=1 makes the recognizer call the vlm
# service on each debounced "me" detection.
serve-all: build-recognizer build-vlm
	VLM_ENABLED=1 docker compose -f compose/docker-compose.yml up recognizer vlm

# Runs the pure-logic + API tests in an ephemeral uv env (no heavy deps).
test:
	uv run --with pytest --with httpx --with fastapi --with numpy pytest -q

build-web:
	docker compose -f compose/docker-compose.yml build web

# Recognizer + web dashboard with telemetry on; capture/recognition start OFF
# (toggled on from the dashboard UI via the recognizer's /control endpoint).
dashboard: build-recognizer build-web
	CAPTURE_AUTOSTART=0 RECOGNIZE_AUTOSTART=0 TELEMETRY_ENABLED=1 \
		docker compose -f compose/docker-compose.yml up recognizer web

# Frontend dev server (proxies /ws and /ingest to the running web service on :8960).
web-dev:
	cd src/web/frontend && npm run dev

# Frontend unit tests (Vitest).
web-test:
	cd src/web/frontend && npm test