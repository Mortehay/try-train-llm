# ESP32-CAM HTTP Frame Source — Design Spec

Design spec · 2026-07-07 · Status: approved (pending implementation plan)

## Context

The recognizer and enroll pipelines consume frames through the `FrameSource`
interface in `src/common/frames.py` (`ArrayFrameSource`, `FileFrameSource`,
`WebcamFrameSource`). Today the only live source is the local V4L2 webcam,
selected by `CAMERA_INDEX` (recognizer) or `--source webcam` (enroll). Eval does
not consume frames — it calibrates thresholds from the artifact's stored
held-out embeddings — so it is out of scope.

A separate project — `~/Arduino/CameraWebServer`, an ESP32-CAM sketch — exposes a
camera over the network: `/capture` returns a single JPEG, `/stream` returns an
MJPEG (`multipart/x-mixed-replace`) stream. It runs over plain HTTP or HTTPS with a
self-signed certificate (`cert.pem` generated per its readme), optionally behind
basic auth. The user's deployment varies between these transports.

This feature lets every `FrameSource` consumer use the ESP32-CAM as a live source.

## Goal

Add HTTP-based frame sources (snapshot polling and MJPEG streaming) that work over
plain HTTP and self-signed HTTPS with optional basic auth, selectable via config
env vars (recognizer) and CLI flags (enroll). No changes to the Arduino side.

## Non-goals

- No changes to the ESP32 sketch — it already exposes everything needed.
- No new Python dependencies — stdlib `urllib`/`ssl` only (matches the
  lazy-import, dependency-light style of `frames.py`).
- No discovery/mDNS — the device URL is provided explicitly.
- No new reconnect machinery — the capture loop's existing retry/backoff handles
  source failures; enroll/eval keep their current fail-fast behavior.
- No frame-rate control inside the sources — pacing stays in the capture loop
  (`CAPTURE_FPS`), same as for the webcam.

## Approach (chosen: stdlib HTTP sources + shared factory)

Two new `FrameSource` classes built on `urllib`/`ssl`, plus a
`create_frame_source()` factory so all three consumers select sources the same
way.

Rejected: (a) `cv2.VideoCapture(url)` for stream mode — reads MJPEG in ~5 lines
but cannot do self-signed HTTPS or basic auth, and failures are opaque; the
deployment transport varies, so this would dead-end. (b) Adding `requests`/`httpx`
— a new runtime dependency in the Docker image for two GET patterns the stdlib
handles, and it still would not provide MJPEG boundary parsing.

## Components

### `src/common/frames.py`

- `_open_http(url, *, timeout, tls_verify, tls_ca, auth)` — module-private helper
  returning an open `http.client.HTTPResponse`. Handles:
  - plain HTTP and HTTPS;
  - `tls_ca` set → `ssl.create_default_context(cafile=tls_ca)` (pins the
    self-signed `cert.pem`);
  - `tls_verify=False` → unverified context (LAN convenience);
  - `auth="user:pass"` → `Authorization: Basic …` header;
  - connect/read timeout so a dead ESP32 cannot hang a loop.
  Raises `RuntimeError` with the underlying reason on failure.
- `HttpSnapshotFrameSource(url, *, max_frames=None, timeout=5.0, tls_verify=True,
  tls_ca=None, auth=None, decoder=None)` — one GET per iteration (the ESP32's
  `/capture`), body decoded with `cv2.imdecode` (lazy import) by default;
  `decoder` (a `bytes -> ndarray | None` callable) is injectable because the
  test environment has no OpenCV (same lazy-import ethos as `WebcamFrameSource`).
  Infinite unless `max_frames`; skips frames that fail to decode; raises
  `RuntimeError` on request failure. `close()` is a no-op (no persistent
  connection).
- `MjpegStreamFrameSource(url, ...same kwargs...)` — persistent GET (the ESP32's
  `/stream`); parses `multipart/x-mixed-replace`: boundary taken from the
  `Content-Type` response header, per-part `Content-Length` used when present,
  boundary scan otherwise. Yields each decoded JPEG. Stream end → iteration ends;
  request/parse failure → `RuntimeError`. `close()` closes the response.
- `create_frame_source(kind, *, camera_index=0, input_dir=None, url=None,
  http_mode="snapshot", max_frames=None, timeout=5.0, tls_verify=True,
  tls_ca=None, auth=None) -> FrameSource` — maps
  `kind ∈ {"webcam", "dir", "http"}` to the right class; `ValueError` on unknown
  kind or missing required argument (e.g. `http` without `url`).

### `src/common/config.py` — new `Config` fields

- `camera_url: str` = `CAMERA_URL`, default `""` (empty → local webcam). This is
  the **full endpoint URL** including the path — e.g.
  `https://esp32cam.local/capture` or `http://192.168.1.50/stream` — not a base
  URL; no path is appended.
- `camera_http_mode: str` = `CAMERA_HTTP_MODE`, default `"snapshot"`
  (`snapshot` | `stream`) — how the response is consumed (one JPEG per GET vs
  multipart parsing); it must match the endpoint the URL points at.
- `camera_tls_verify: bool` = `CAMERA_TLS_VERIFY`, default `True`
- `camera_tls_ca: str` = `CAMERA_TLS_CA`, default `""` (path to a CA/cert file to
  pin, e.g. the ESP32's `cert.pem`)
- `camera_auth: str` = `CAMERA_AUTH`, default `""` (`user:pass`)

### Wiring

- `src/recognizer/app.py` — the hardcoded
  `WebcamFrameSource(index=config.camera_index)` fallback becomes a factory call:
  `kind="http"` with the config's URL/mode/TLS/auth when `camera_url` is set,
  else `kind="webcam"`. The injectable `frame_source` parameter is untouched, so
  tests are unaffected.
- `src/enroll/__main__.py` — `--source` gains an `http` choice; new
  `--camera-url` flag defaulting to `cfg.camera_url` (mode/TLS/auth come from
  config env vars, not flags, to keep the CLI small). Source construction goes
  through `create_frame_source`. The recorded `enroll_source` metadata value
  carries `"http"` naturally. Eval is untouched (it consumes no frames).

## Data flow

ESP32-CAM (`/capture` or `/stream`, HTTP/HTTPS) → `HttpSnapshotFrameSource` /
`MjpegStreamFrameSource` (GET + JPEG decode → BGR array) → existing consumers
(capture loop / enroll / eval) — identical to the webcam path from the interface
boundary onward.

## Error handling

- Open/read failures raise `RuntimeError` with the reason — for the recognizer
  this lands in the capture loop's existing "camera unavailable; reconnecting"
  retry/backoff, exactly like an unplugged webcam. Stream mode reconnects by
  being re-iterated after `close()`, which the loop already does.
- Undecodable JPEG bodies are skipped, not fatal (transient corruption on a flaky
  ESP32 shouldn't kill a run) — but bounded: after 5 *consecutive* undecodable
  bodies/parts the source raises `RuntimeError` so a persistently broken camera
  surfaces in the reconnect path instead of spinning forever (added at review).
- Timeouts bound every network read so loops never hang on a silent device.
- Enroll/eval: a failing source surfaces the `RuntimeError` to the CLI (current
  fail-fast behavior, unchanged).

## Testing

Pytest, no camera/network/ESP32 required. The test environment
(`make test` = `uv run --with pytest --with httpx --with fastapi --with numpy`)
has **no OpenCV**, so all HTTP-source tests inject a fake decoder mapping canned
payload bytes to marker frames (the existing `conftest.make_frame` pattern):

- **Local HTTP fixture** — a threaded stdlib `http.server` serving: a canned JPEG
  at `/capture`; a canned two-frame MJPEG multipart body at `/stream` (variants
  with and without per-part `Content-Length`); a 401 unless the expected
  `Authorization: Basic` header is present.
- `HttpSnapshotFrameSource`: yields decoded BGR arrays; respects `max_frames`;
  sends the auth header; `RuntimeError` on unreachable URL and on 4xx/5xx.
- `MjpegStreamFrameSource`: yields both frames for both multipart variants;
  iteration ends at stream end; `close()` releases the connection;
  `RuntimeError` on unreachable URL.
- `create_frame_source`: correct class per kind (`ArrayFrameSource` untouched);
  `ValueError` on unknown kind / `http` without `url`.
- TLS: assert the `ssl.SSLContext` construction (`tls_verify=False` → unverified
  context; `tls_ca` → `cafile` loaded) without a live TLS server.
- Config: new env vars parse with correct defaults.
- Recognizer wiring: `create_app` with `camera_url` set builds an HTTP source
  (assert via factory monkeypatch), without it builds the webcam source; an
  injected `frame_source` still wins.

## Acceptance criteria

1. With `CAMERA_URL=http://<esp32>/capture`-style config set (URL, mode, TLS,
   auth as needed), the recognizer's live loop consumes ESP32 frames end-to-end;
   with it unset, behavior is byte-for-byte today's webcam path.
2. `python -m enroll --source http --camera-url …` runs against the ESP32 in
   both `snapshot` and `stream` modes (mode from `CAMERA_HTTP_MODE`).
3. Plain HTTP, self-signed HTTPS with `CAMERA_TLS_CA=cert.pem`, and
   `CAMERA_TLS_VERIFY=0` all work; `CAMERA_AUTH` sends basic auth.
4. Unplugging the ESP32 mid-run makes the recognizer log
   "camera unavailable; reconnecting" and recover when it returns.
5. `make test` passes; no new Python dependencies in `pyproject.toml`.

## Risks / open questions

- **MJPEG parser robustness:** hand-rolled multipart parsing can trip on
  nonstandard boundaries. Mitigated by testing against the exact part format
  `app_httpd.cpp` emits (it sends `Content-Length` per part) plus a
  no-Content-Length variant for safety.
- **Stream mode delivers delayed frames at low sampling rates:** the ESP32
  streams at ~20–30 FPS; the parser reads parts sequentially and the loop's
  1–2 FPS pacing does not skip the backlog — TCP backpressure throttles the
  device to the consumer's rate and each yielded frame lags live reality by
  the in-flight buffered frames (potentially seconds). Stream mode is only
  live when `CAPTURE_FPS` roughly matches the stream rate. Accepted — snapshot
  mode is the default and avoids this entirely (each GET returns a fresh frame).
- **Credentials belong in `CAMERA_AUTH`, never in the URL:** the source URL
  appears in `RuntimeError` messages and capture-loop warning logs; a
  `user:pass@host` URL would leak credentials into logs. `CAMERA_AUTH` is
  never logged.
- None blocking.
