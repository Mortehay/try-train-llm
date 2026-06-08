# Default configuration parameters
DURATION ?= 5
FPS ?= 2
OUTPUT_DIR ?= ./workspace/frames
ARDUINO_URL ?= http://192.168.4.1:80/stream

# Export environment variables for proper host file permissions inside Docker
export UID := $(shell id -u)
export GID := $(shell id -g)

.PHONY: help build run-laptop run-external shell clean

help:
	@echo "Antigravity Vision Pipeline Management Utilities:"
	@echo "  make build          Build the uv-accelerated Docker container image"
	@echo "  make run-laptop     Capture video frames using the laptop webcam (/dev/video0)"
	@echo "  make run-external   Capture frames from an external Arduino/ESP32 URL stream"
	@echo "  make shell          Access the container shell interactively"
	@echo "  make clean          Clear all captured JPEG frames from the local workspace"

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