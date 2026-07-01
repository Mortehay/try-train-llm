# Commands

All operator commands run through the `Makefile`. Prefer these over invoking Docker directly.

## Development

```bash
make build                          # Build the uv-accelerated Docker image
make run-laptop                     # Capture from laptop webcam (/dev/video0)
make run-external                   # Capture from external Arduino/ESP32 MJPEG URL
make shell                          # Interactive shell in the container
make clean                          # Delete captured *.jpg frames from OUTPUT_DIR
make help                           # List targets

# Tunable vars: DURATION (s), FPS, OUTPUT_DIR, ARDUINO_URL
make run-laptop DURATION=10 FPS=1
make run-external ARDUINO_URL=http://192.168.4.1:80/stream
```

## Tests

```bash
# none yet
```

## Lint / format

```bash
# none configured yet
```

## Notes

- `make run-*` require Docker, `/dev/video0`, and (for external) a reachable MJPEG URL.
- `make clean` deletes all `*.jpg` under `OUTPUT_DIR` (default `./workspace/frames`).
- Captured frames are git-ignored — do not commit them.
