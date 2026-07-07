# ESP32-CAM HTTP Frame Source Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the recognizer service and the enroll CLI consume frames from an ESP32-CAM over HTTP/HTTPS (snapshot polling of `/capture` or MJPEG parsing of `/stream`), selected via `CAMERA_*` env vars and `--source http`.

**Architecture:** Two new `FrameSource` classes in `src/common/frames.py` built on stdlib `urllib`/`ssl` (no new dependencies), plus a `create_frame_source()` factory used by both consumers. JPEG decoding is injectable (`decoder` kwarg, default lazy `cv2.imdecode`) because the test environment has no OpenCV. Failure = `RuntimeError`, which the recognizer capture loop already converts into reconnect-with-backoff.

**Tech Stack:** Python 3.12, stdlib `urllib.request`/`ssl`/`base64`/`http.server` (tests), pytest, FastAPI (existing app tests).

**Spec:** `docs/superpowers/specs/2026-07-07-esp32-http-frame-source-design.md`

## Global Constraints

- No new entries in `pyproject.toml` — stdlib only for HTTP/TLS.
- The test environment has **no OpenCV and no InsightFace**: never import `cv2` at module top level; all HTTP-source tests must inject a fake decoder.
- Full suite command (used as "run all tests" below): `make test` (equals `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`).
- Single-file test command pattern: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/<file>.py -v`
- `CAMERA_URL` is the **full endpoint URL** (e.g. `https://esp32cam.local/capture`) — never append paths to it.
- Follow the existing `frames.py` style: `int | None` unions, short docstrings, lazy `import cv2` inside functions.
- Commit after each task with the message given in its final step.

---

### Task 1: Config fields for the HTTP camera

**Files:**
- Modify: `src/common/config.py` (Capture section, after line 47 `fps: float = ...`)
- Test: `tests/test_config.py` (append)

**Interfaces:**
- Consumes: existing `_bool` helper in `config.py`.
- Produces: `Config.camera_url: str` (default `""`), `Config.camera_http_mode: str` (default `"snapshot"`), `Config.camera_tls_verify: bool` (default `True`), `Config.camera_tls_ca: str` (default `""`), `Config.camera_auth: str` (default `""`). Tasks 5 and 6 read these.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_config.py` (it already imports `importlib` and `load_config` at the top; reuse them):

```python
def test_camera_http_defaults(monkeypatch):
    for k in ("CAMERA_URL", "CAMERA_HTTP_MODE", "CAMERA_TLS_VERIFY",
              "CAMERA_TLS_CA", "CAMERA_AUTH"):
        monkeypatch.delenv(k, raising=False)
    import common.config as cfg
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.camera_url == ""
    assert c.camera_http_mode == "snapshot"
    assert c.camera_tls_verify is True
    assert c.camera_tls_ca == ""
    assert c.camera_auth == ""


def test_camera_http_env_overrides(monkeypatch):
    import common.config as cfg
    monkeypatch.setenv("CAMERA_URL", "https://esp32cam.local/capture")
    monkeypatch.setenv("CAMERA_HTTP_MODE", "stream")
    monkeypatch.setenv("CAMERA_TLS_VERIFY", "0")
    monkeypatch.setenv("CAMERA_TLS_CA", "/certs/esp32.pem")
    monkeypatch.setenv("CAMERA_AUTH", "user:pass")
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.camera_url == "https://esp32cam.local/capture"
    assert c.camera_http_mode == "stream"
    assert c.camera_tls_verify is False
    assert c.camera_tls_ca == "/certs/esp32.pem"
    assert c.camera_auth == "user:pass"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -v`
Expected: the two new tests FAIL with `AttributeError: 'Config' object has no attribute 'camera_url'`; all pre-existing tests PASS.

- [ ] **Step 3: Add the config fields**

In `src/common/config.py`, extend the `# Capture` block (currently `camera_index` and `fps`) to:

```python
    # Capture
    camera_index: int = _int("CAMERA_INDEX", 0)
    fps: float = _float("CAPTURE_FPS", 2.0)
    # External HTTP camera (ESP32-CAM). camera_url is the FULL endpoint URL
    # (e.g. https://esp32cam.local/capture or http://192.168.1.50/stream);
    # empty -> local webcam. camera_http_mode says how the response is consumed.
    camera_url: str = os.environ.get("CAMERA_URL", "")
    camera_http_mode: str = os.environ.get("CAMERA_HTTP_MODE", "snapshot")
    camera_tls_verify: bool = _bool("CAMERA_TLS_VERIFY", True)
    camera_tls_ca: str = os.environ.get("CAMERA_TLS_CA", "")
    camera_auth: str = os.environ.get("CAMERA_AUTH", "")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/common/config.py tests/test_config.py
git commit -m "feat(camera): CAMERA_URL/CAMERA_HTTP_MODE/TLS/auth config fields"
```

---

### Task 2: HTTP helpers + `HttpSnapshotFrameSource`

**Files:**
- Modify: `src/common/frames.py`
- Test: `tests/test_http_frames.py` (create — includes the local-HTTP-server fixture used by Tasks 3 and 4)

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces (Tasks 3–6 rely on these exact signatures):
  - `_ssl_context(*, tls_verify: bool, tls_ca: str | None) -> ssl.SSLContext`
  - `_open_http(url: str, *, timeout: float, tls_verify: bool, tls_ca: str | None, auth: str | None)` → open `http.client.HTTPResponse`; raises `RuntimeError` on any failure (including 4xx/5xx).
  - `_decode_jpeg(data: bytes) -> np.ndarray | None`
  - `HttpSnapshotFrameSource(url, *, max_frames=None, timeout=5.0, tls_verify=True, tls_ca=None, auth=None, decoder=None)` with attributes `url`, `max_frames`, `timeout`, `tls_verify`, `tls_ca`, `auth`.
  - Test module infrastructure: `fake_decoder`, `FAKE_JPEG_1`, `FAKE_JPEG_2`, `BOUNDARY`, `CameraHandler`, `camera_url` / `auth_camera_url` fixtures.

- [ ] **Step 1: Write the failing tests (new file with server fixture)**

Create `tests/test_http_frames.py`:

```python
"""HTTP frame sources, tested against a local threaded HTTP server.

The test env has no OpenCV, so every source gets ``fake_decoder``: canned
payload bytes -> conftest marker frames (1 = FAKE_JPEG_1, 2 = FAKE_JPEG_2).
"""
import base64
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from common.frames import HttpSnapshotFrameSource, _ssl_context
from conftest import make_frame

FAKE_JPEG_1 = b"FAKEJPEG-1"
FAKE_JPEG_2 = b"FAKEJPEG-2"
BOUNDARY = b"123456789000000000000987654321"


def fake_decoder(data):
    if data == FAKE_JPEG_1:
        return make_frame(1)
    if data == FAKE_JPEG_2:
        return make_frame(2)
    return None


class CameraHandler(BaseHTTPRequestHandler):
    """Mimics the ESP32-CAM endpoints: /capture (JPEG), /stream (MJPEG)."""

    auth_required = False
    flaky_count = 0  # /capture_flaky: first response undecodable, then good

    def log_message(self, *args):  # silence per-request stderr noise
        pass

    def _authorized(self):
        if not self.auth_required:
            return True
        expected = "Basic " + base64.b64encode(b"user:pass").decode()
        return self.headers.get("Authorization") == expected

    def do_GET(self):
        if not self._authorized():
            self.send_response(401)
            self.end_headers()
        elif self.path == "/capture":
            self._send_jpeg(FAKE_JPEG_1)
        elif self.path == "/capture_flaky":
            type(self).flaky_count += 1
            self._send_jpeg(b"NOT-A-JPEG" if self.flaky_count == 1 else FAKE_JPEG_1)
        elif self.path in ("/stream", "/stream_nolen"):
            self._send_stream(with_length=self.path == "/stream")
        elif self.path == "/error":
            self.send_response(500)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def _send_jpeg(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, with_length):
        # Same part shape as app_httpd.cpp: \r\n--B\r\n headers \r\n\r\n jpeg
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace;boundary=" + BOUNDARY.decode())
        self.end_headers()
        for payload in (FAKE_JPEG_1, FAKE_JPEG_2):
            self.wfile.write(b"\r\n--" + BOUNDARY + b"\r\n")
            self.wfile.write(b"Content-Type: image/jpeg\r\n")
            if with_length:
                self.wfile.write(b"Content-Length: %d\r\n" % len(payload))
            self.wfile.write(b"\r\n")
            self.wfile.write(payload)
            if not with_length:
                self.wfile.write(b"\r\n")
        self.wfile.write(b"\r\n--" + BOUNDARY + b"--\r\n")


class AuthCameraHandler(CameraHandler):
    auth_required = True


def _serve(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def camera_url():
    CameraHandler.flaky_count = 0
    server = _serve(CameraHandler)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def auth_camera_url():
    server = _serve(AuthCameraHandler)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


# --- HttpSnapshotFrameSource -------------------------------------------------

def test_snapshot_yields_frames(camera_url):
    src = HttpSnapshotFrameSource(camera_url + "/capture", max_frames=3,
                                  decoder=fake_decoder)
    frames = list(src)
    assert len(frames) == 3
    assert all(int(f[0, 0, 0]) == 1 for f in frames)


def test_snapshot_is_reiterable(camera_url):
    src = HttpSnapshotFrameSource(camera_url + "/capture", max_frames=1,
                                  decoder=fake_decoder)
    assert len(list(src)) == 1
    assert len(list(src)) == 1  # second pass still works


def test_snapshot_skips_undecodable_body(camera_url):
    src = HttpSnapshotFrameSource(camera_url + "/capture_flaky", max_frames=1,
                                  decoder=fake_decoder)
    frames = list(src)
    assert len(frames) == 1
    assert int(frames[0][0, 0, 0]) == 1  # bad body skipped, good one delivered


def test_snapshot_http_error_raises(camera_url):
    src = HttpSnapshotFrameSource(camera_url + "/error", decoder=fake_decoder)
    with pytest.raises(RuntimeError, match="500"):
        next(iter(src))


def test_snapshot_unreachable_raises():
    src = HttpSnapshotFrameSource("http://127.0.0.1:9/capture", timeout=0.2,
                                  decoder=fake_decoder)
    with pytest.raises(RuntimeError):
        next(iter(src))


def test_snapshot_sends_basic_auth(auth_camera_url):
    src = HttpSnapshotFrameSource(auth_camera_url + "/capture", max_frames=1,
                                  auth="user:pass", decoder=fake_decoder)
    assert len(list(src)) == 1


def test_snapshot_missing_auth_rejected(auth_camera_url):
    src = HttpSnapshotFrameSource(auth_camera_url + "/capture", max_frames=1,
                                  decoder=fake_decoder)
    with pytest.raises(RuntimeError, match="401"):
        list(src)


# --- TLS context construction (no live TLS server needed) ---------------------

def test_ssl_context_default_verifies():
    ctx = _ssl_context(tls_verify=True, tls_ca=None)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_ssl_context_verify_disabled():
    ctx = _ssl_context(tls_verify=False, tls_ca=None)
    assert ctx.verify_mode == ssl.CERT_NONE
    assert ctx.check_hostname is False


def test_ssl_context_pins_ca(monkeypatch):
    recorded = {}

    def fake_create(cafile=None):
        recorded["cafile"] = cafile
        return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    monkeypatch.setattr(ssl, "create_default_context", fake_create)
    _ssl_context(tls_verify=True, tls_ca="/certs/esp32.pem")
    assert recorded["cafile"] == "/certs/esp32.pem"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: FAIL at collection with `ImportError: cannot import name 'HttpSnapshotFrameSource' from 'common.frames'`.

- [ ] **Step 3: Implement helpers and the snapshot source**

In `src/common/frames.py`, replace the import block (lines 8–13) with:

```python
from __future__ import annotations

import base64
import ssl
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator, List

import numpy as np
```

Append at the end of the file:

```python
def _decode_jpeg(data: bytes) -> np.ndarray | None:
    """Default decoder: JPEG bytes -> BGR array, None if undecodable."""
    import cv2  # lazy: keep tests free of the OpenCV dependency

    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def _ssl_context(*, tls_verify: bool, tls_ca: str | None) -> ssl.SSLContext:
    """TLS for the HTTP camera: pin its self-signed cert (tls_ca) or skip verification."""
    if tls_ca:
        return ssl.create_default_context(cafile=tls_ca)
    context = ssl.create_default_context()
    if not tls_verify:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def _open_http(url: str, *, timeout: float, tls_verify: bool,
               tls_ca: str | None, auth: str | None):
    """GET ``url`` and return the open response; RuntimeError on any failure."""
    request = urllib.request.Request(url)
    if auth:
        token = base64.b64encode(auth.encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
    context = (_ssl_context(tls_verify=tls_verify, tls_ca=tls_ca)
               if url.lower().startswith("https") else None)
    try:
        return urllib.request.urlopen(request, timeout=timeout, context=context)
    except Exception as exc:
        raise RuntimeError(f"HTTP camera request failed ({url}): {exc}") from exc


class HttpSnapshotFrameSource(FrameSource):
    """Poll a snapshot URL (e.g. ESP32-CAM ``/capture``): one GET per frame.

    ``decoder`` is injectable so tests run without OpenCV. Infinite unless
    ``max_frames``; undecodable bodies are skipped (transient corruption on a
    flaky camera shouldn't kill a run).
    """

    def __init__(self, url: str, *, max_frames: int | None = None,
                 timeout: float = 5.0, tls_verify: bool = True,
                 tls_ca: str | None = None, auth: str | None = None,
                 decoder: Callable[[bytes], np.ndarray | None] | None = None):
        self.url = url
        self.max_frames = max_frames
        self.timeout = timeout
        self.tls_verify = tls_verify
        self.tls_ca = tls_ca
        self.auth = auth
        self._decode = decoder or _decode_jpeg

    def __iter__(self) -> Iterator[np.ndarray]:
        count = 0
        while self.max_frames is None or count < self.max_frames:
            response = _open_http(self.url, timeout=self.timeout,
                                  tls_verify=self.tls_verify,
                                  tls_ca=self.tls_ca, auth=self.auth)
            try:
                body = response.read()
            finally:
                response.close()
            frame = self._decode(body)
            if frame is None:
                continue
            count += 1
            yield frame
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: all PASS.

- [ ] **Step 5: Run the full suite (frames.py import block changed)**

Run: `make test`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add src/common/frames.py tests/test_http_frames.py
git commit -m "feat(camera): HttpSnapshotFrameSource + stdlib HTTP/TLS helpers"
```

---

### Task 3: `MjpegStreamFrameSource`

**Files:**
- Modify: `src/common/frames.py` (append after `HttpSnapshotFrameSource`)
- Test: `tests/test_http_frames.py` (append; reuses `camera_url` fixture and `fake_decoder` from Task 2)

**Interfaces:**
- Consumes: `_open_http` and `_decode_jpeg` from Task 2.
- Produces: `MjpegStreamFrameSource(url, *, max_frames=None, timeout=5.0, tls_verify=True, tls_ca=None, auth=None, decoder=None)` with the same public attributes as the snapshot source plus a working `close()`. Tasks 4–6 rely on the constructor signature.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_http_frames.py` (add `MjpegStreamFrameSource` to the existing `from common.frames import ...` line):

```python
# --- MjpegStreamFrameSource ----------------------------------------------------

def test_stream_yields_frames_with_content_length(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream", decoder=fake_decoder)
    frames = list(src)
    assert [int(f[0, 0, 0]) for f in frames] == [1, 2]


def test_stream_yields_frames_without_content_length(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream_nolen", decoder=fake_decoder)
    frames = list(src)
    assert [int(f[0, 0, 0]) for f in frames] == [1, 2]


def test_stream_respects_max_frames(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream", max_frames=1,
                                 decoder=fake_decoder)
    assert len(list(src)) == 1


def test_stream_close_releases_connection(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream", decoder=fake_decoder)
    list(src)
    assert src._response is None


def test_stream_is_reiterable(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream", decoder=fake_decoder)
    assert len(list(src)) == 2
    assert len(list(src)) == 2  # reconnects on re-iteration


def test_stream_unreachable_raises():
    src = MjpegStreamFrameSource("http://127.0.0.1:9/stream", timeout=0.2,
                                 decoder=fake_decoder)
    with pytest.raises(RuntimeError):
        next(iter(src))


def test_stream_non_multipart_raises(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/capture", decoder=fake_decoder)
    with pytest.raises(RuntimeError, match="not an MJPEG stream"):
        next(iter(src))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: FAIL at collection with `ImportError: cannot import name 'MjpegStreamFrameSource'`.

- [ ] **Step 3: Implement the stream source**

Append to `src/common/frames.py`:

```python
class MjpegStreamFrameSource(FrameSource):
    """Read an MJPEG stream (``multipart/x-mixed-replace``), e.g. ESP32-CAM ``/stream``.

    Parses parts by their ``Content-Length`` header when present (the ESP32
    always sends it), falling back to scanning for the boundary line.
    Re-iterating reopens the connection — that is how the capture loop
    reconnects after a drop.
    """

    def __init__(self, url: str, *, max_frames: int | None = None,
                 timeout: float = 5.0, tls_verify: bool = True,
                 tls_ca: str | None = None, auth: str | None = None,
                 decoder: Callable[[bytes], np.ndarray | None] | None = None):
        self.url = url
        self.max_frames = max_frames
        self.timeout = timeout
        self.tls_verify = tls_verify
        self.tls_ca = tls_ca
        self.auth = auth
        self._decode = decoder or _decode_jpeg
        self._response = None

    def __iter__(self) -> Iterator[np.ndarray]:
        response = _open_http(self.url, timeout=self.timeout,
                              tls_verify=self.tls_verify, tls_ca=self.tls_ca,
                              auth=self.auth)
        self._response = response
        count = 0
        # at_boundary: the no-Content-Length body scan consumes the next
        # boundary line, so the following part must skip the seek phase.
        at_boundary = False
        try:
            marker = b"--" + self._boundary(response)
            while self.max_frames is None or count < self.max_frames:
                if not at_boundary and not self._seek_boundary(response, marker):
                    break  # stream ended
                at_boundary = False
                headers = self._read_headers(response)
                if headers is None:
                    break
                body, at_boundary = self._read_body(response, marker, headers)
                if body is None:
                    break
                frame = self._decode(body)
                if frame is None:
                    continue  # transient corrupt JPEG: skip, don't kill the stream
                count += 1
                yield frame
        finally:
            self.close()

    def close(self) -> None:
        if self._response is not None:
            try:
                self._response.close()
            except Exception:
                pass
            self._response = None

    @staticmethod
    def _boundary(response) -> bytes:
        content_type = response.headers.get("Content-Type", "")
        for token in content_type.split(";"):
            token = token.strip()
            if token.startswith("boundary="):
                return token[len("boundary="):].strip('"').encode()
        raise RuntimeError(f"not an MJPEG stream (Content-Type: {content_type!r})")

    @staticmethod
    def _seek_boundary(response, marker: bytes) -> bool:
        while True:
            line = response.readline()
            if not line:
                return False  # stream ended
            if line.strip().startswith(marker):
                return True

    @staticmethod
    def _read_headers(response) -> dict[bytes, bytes] | None:
        headers: dict[bytes, bytes] = {}
        while True:
            line = response.readline()
            if not line:
                return None  # stream ended mid-part
            stripped = line.strip()
            if not stripped:
                return headers
            key, _, value = stripped.partition(b":")
            headers[key.strip().lower()] = value.strip()

    @staticmethod
    def _read_body(response, marker: bytes,
                   headers: dict[bytes, bytes]) -> tuple[bytes | None, bool]:
        """Return (jpeg bytes, next-boundary-already-consumed); (None, _) at stream end."""
        length = headers.get(b"content-length")
        if length is not None:
            try:
                n = int(length)
            except ValueError:
                return None, False
            body = b""
            while len(body) < n:
                chunk = response.read(n - len(body))
                if not chunk:
                    return None, False  # truncated stream
                body += chunk
            return body, False
        chunks: list[bytes] = []
        while True:
            line = response.readline()
            if not line:  # stream ended: final part had no trailing boundary
                body = b"".join(chunks).rstrip(b"\r\n")
                return (body or None), False
            if line.strip().startswith(marker):
                body = b"".join(chunks).rstrip(b"\r\n")
                return (body or None), True
            chunks.append(line)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/common/frames.py tests/test_http_frames.py
git commit -m "feat(camera): MjpegStreamFrameSource with multipart parsing"
```

---

### Task 4: `create_frame_source` factory

**Files:**
- Modify: `src/common/frames.py` (append at end)
- Test: `tests/test_http_frames.py` (append)

**Interfaces:**
- Consumes: all four concrete sources.
- Produces (Tasks 5 and 6 call this exactly):

```python
create_frame_source(kind: str, *, camera_index: int = 0,
                    input_dir: str | Path | None = None,
                    url: str | None = None, http_mode: str = "snapshot",
                    max_frames: int | None = None, timeout: float = 5.0,
                    tls_verify: bool = True, tls_ca: str | None = None,
                    auth: str | None = None,
                    decoder: Callable[[bytes], np.ndarray | None] | None = None
                    ) -> FrameSource
```

  `kind ∈ {"webcam", "dir", "http"}`; `ValueError` on unknown kind, `http` without `url`, `dir` without `input_dir`, or unknown `http_mode`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_http_frames.py` (extend the `common.frames` import line with `FileFrameSource, WebcamFrameSource, create_frame_source`):

```python
# --- create_frame_source factory -------------------------------------------------

def test_factory_webcam():
    src = create_frame_source("webcam", camera_index=2, max_frames=5)
    assert isinstance(src, WebcamFrameSource)
    assert src.index == 2
    assert src.max_frames == 5


def test_factory_dir(tmp_path):
    src = create_frame_source("dir", input_dir=tmp_path)
    assert isinstance(src, FileFrameSource)


def test_factory_http_defaults_to_snapshot():
    src = create_frame_source("http", url="http://cam/capture")
    assert isinstance(src, HttpSnapshotFrameSource)
    assert src.url == "http://cam/capture"


def test_factory_http_stream_mode():
    src = create_frame_source("http", url="http://cam/stream", http_mode="stream",
                              auth="u:p", tls_verify=False)
    assert isinstance(src, MjpegStreamFrameSource)
    assert src.auth == "u:p"
    assert src.tls_verify is False


def test_factory_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown frame source kind"):
        create_frame_source("carrier-pigeon")


def test_factory_http_requires_url():
    with pytest.raises(ValueError, match="requires url"):
        create_frame_source("http")


def test_factory_dir_requires_input_dir():
    with pytest.raises(ValueError, match="requires input_dir"):
        create_frame_source("dir")


def test_factory_rejects_unknown_http_mode():
    with pytest.raises(ValueError, match="unknown http_mode"):
        create_frame_source("http", url="http://cam/x", http_mode="udp")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: FAIL at collection with `ImportError: cannot import name 'create_frame_source'`.

- [ ] **Step 3: Implement the factory**

Append to `src/common/frames.py`:

```python
def create_frame_source(kind: str, *, camera_index: int = 0,
                        input_dir: str | Path | None = None,
                        url: str | None = None, http_mode: str = "snapshot",
                        max_frames: int | None = None, timeout: float = 5.0,
                        tls_verify: bool = True, tls_ca: str | None = None,
                        auth: str | None = None,
                        decoder: Callable[[bytes], np.ndarray | None] | None = None
                        ) -> FrameSource:
    """Build a frame source: ``webcam`` | ``dir`` | ``http`` (snapshot or stream)."""
    if kind == "webcam":
        return WebcamFrameSource(index=camera_index, max_frames=max_frames)
    if kind == "dir":
        if not input_dir:
            raise ValueError("kind='dir' requires input_dir")
        return FileFrameSource(input_dir)
    if kind == "http":
        if not url:
            raise ValueError("kind='http' requires url")
        kwargs = dict(max_frames=max_frames, timeout=timeout,
                      tls_verify=tls_verify, tls_ca=tls_ca, auth=auth,
                      decoder=decoder)
        if http_mode == "snapshot":
            return HttpSnapshotFrameSource(url, **kwargs)
        if http_mode == "stream":
            return MjpegStreamFrameSource(url, **kwargs)
        raise ValueError(f"unknown http_mode {http_mode!r}")
    raise ValueError(f"unknown frame source kind {kind!r}")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_http_frames.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/common/frames.py tests/test_http_frames.py
git commit -m "feat(camera): create_frame_source factory"
```

---

### Task 5: Recognizer app wiring

**Files:**
- Modify: `src/recognizer/app.py` (import at line 16; source construction at line 73)
- Test: `tests/test_recognizer_app.py` (append)

**Interfaces:**
- Consumes: `create_frame_source` (Task 4), `Config.camera_*` fields (Task 1).
- Produces: `create_app(...)` behavior — injected `frame_source` wins; else `config.camera_url` set → HTTP source; else webcam. No signature change.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_recognizer_app.py` (add this import below the existing ones):

```python
from common.frames import (ArrayFrameSource, HttpSnapshotFrameSource,
                           MjpegStreamFrameSource, WebcamFrameSource)


def _app_with_config(fake_embedder, reference, config):
    rec = Recognizer(fake_embedder, reference, threshold=0.35)
    return create_app(recognizer=rec, config=config, start_loop=False)


def test_camera_url_selects_http_snapshot_source(fake_embedder, reference):
    app = _app_with_config(fake_embedder, reference,
                           Config(camera_url="http://cam.local/capture",
                                  camera_http_mode="snapshot"))
    source = app.state.loop.source
    assert isinstance(source, HttpSnapshotFrameSource)
    assert source.url == "http://cam.local/capture"


def test_camera_url_stream_mode(fake_embedder, reference):
    app = _app_with_config(fake_embedder, reference,
                           Config(camera_url="https://cam.local/stream",
                                  camera_http_mode="stream",
                                  camera_tls_verify=False,
                                  camera_auth="user:pass"))
    source = app.state.loop.source
    assert isinstance(source, MjpegStreamFrameSource)
    assert source.tls_verify is False
    assert source.auth == "user:pass"


def test_no_camera_url_defaults_to_webcam(fake_embedder, reference):
    app = _app_with_config(fake_embedder, reference,
                           Config(camera_url="", camera_index=3))
    source = app.state.loop.source
    assert isinstance(source, WebcamFrameSource)
    assert source.index == 3


def test_injected_frame_source_beats_camera_url(fake_embedder, reference):
    rec = Recognizer(fake_embedder, reference, threshold=0.35)
    app = create_app(recognizer=rec, frame_source=ArrayFrameSource([]),
                     config=Config(camera_url="http://cam.local/capture"),
                     start_loop=False)
    assert isinstance(app.state.loop.source, ArrayFrameSource)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_recognizer_app.py -v`
Expected: the three new non-webcam tests FAIL (`assert isinstance(source, HttpSnapshotFrameSource)` — the app always builds `WebcamFrameSource`); `test_no_camera_url_defaults_to_webcam` and `test_injected_frame_source_beats_camera_url` may already PASS; all pre-existing tests PASS.

- [ ] **Step 3: Wire the factory into `create_app`**

In `src/recognizer/app.py`, change line 16 from:

```python
from common.frames import FrameSource, WebcamFrameSource
```

to:

```python
from common.frames import FrameSource, create_frame_source
```

and replace line 73 (`source = frame_source or WebcamFrameSource(index=config.camera_index)`) with:

```python
    if frame_source is not None:
        source = frame_source
    elif config.camera_url:
        source = create_frame_source(
            "http", url=config.camera_url, http_mode=config.camera_http_mode,
            tls_verify=config.camera_tls_verify,
            tls_ca=config.camera_tls_ca or None,
            auth=config.camera_auth or None)
    else:
        source = create_frame_source("webcam", camera_index=config.camera_index)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_recognizer_app.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/recognizer/app.py tests/test_recognizer_app.py
git commit -m "feat(recognizer): CAMERA_URL selects the ESP32 HTTP frame source"
```

---

### Task 6: Enroll CLI `--source http`

**Files:**
- Modify: `src/enroll/__main__.py`
- Test: `tests/test_enroll_cli.py` (create)

**Interfaces:**
- Consumes: `create_frame_source` (Task 4), `Config.camera_*` (Task 1).
- Produces: `parse_args` accepts `--source http` and `--camera-url`; new pure function `build_source(args, cfg) -> FrameSource` used by `main`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_enroll_cli.py`:

```python
"""Enroll CLI arg parsing and source construction (no camera/model/network)."""
import pytest

from common.config import Config
from common.frames import (FileFrameSource, HttpSnapshotFrameSource,
                           MjpegStreamFrameSource, WebcamFrameSource)
from enroll.__main__ import build_source, parse_args


def test_parse_args_accepts_http_source():
    args = parse_args(["--source", "http", "--camera-url", "http://cam/capture"])
    assert args.source == "http"
    assert args.camera_url == "http://cam/capture"


def test_build_source_http_snapshot():
    args = parse_args(["--source", "http", "--camera-url", "http://cam/capture",
                       "--num-frames", "5"])
    src = build_source(args, Config(camera_http_mode="snapshot"))
    assert isinstance(src, HttpSnapshotFrameSource)
    assert src.url == "http://cam/capture"
    assert src.max_frames == 5


def test_build_source_http_stream_mode_from_config():
    args = parse_args(["--source", "http", "--camera-url", "https://cam/stream"])
    cfg = Config(camera_http_mode="stream", camera_tls_verify=False,
                 camera_auth="user:pass")
    src = build_source(args, cfg)
    assert isinstance(src, MjpegStreamFrameSource)
    assert src.tls_verify is False
    assert src.auth == "user:pass"


def test_build_source_http_requires_url():
    args = parse_args(["--source", "http", "--camera-url", ""])
    with pytest.raises(ValueError, match="requires url"):
        build_source(args, Config())


def test_build_source_webcam():
    args = parse_args(["--source", "webcam", "--camera-index", "2",
                       "--num-frames", "7"])
    src = build_source(args, Config())
    assert isinstance(src, WebcamFrameSource)
    assert src.index == 2
    assert src.max_frames == 7


def test_build_source_dir_default():
    args = parse_args([])
    src = build_source(args, Config())
    assert isinstance(src, FileFrameSource)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_enroll_cli.py -v`
Expected: FAIL at collection with `ImportError: cannot import name 'build_source' from 'enroll.__main__'`.

- [ ] **Step 3: Implement the CLI changes**

In `src/enroll/__main__.py`:

Change the frames import (line 17) from:

```python
from common.frames import FileFrameSource, WebcamFrameSource
```

to:

```python
from common.frames import FrameSource, create_frame_source
```

In `parse_args`, change the `--source` line to add the choice, and add `--camera-url` after `--camera-index`:

```python
    p.add_argument("--source", choices=["dir", "webcam", "http"], default="dir")
```

```python
    p.add_argument("--camera-index", type=int, default=cfg.camera_index)
    p.add_argument("--camera-url", default=cfg.camera_url,
                   help="Full snapshot/stream endpoint URL (when --source http); "
                        "mode/TLS/auth come from CAMERA_* env vars")
```

Add `build_source` between `parse_args` and `main`:

```python
def build_source(args, cfg) -> FrameSource:
    """Map CLI args (+ CAMERA_* config) to a frame source."""
    if args.source == "webcam":
        return create_frame_source("webcam", camera_index=args.camera_index,
                                   max_frames=args.num_frames)
    if args.source == "http":
        return create_frame_source("http", url=args.camera_url,
                                   http_mode=cfg.camera_http_mode,
                                   max_frames=args.num_frames,
                                   tls_verify=cfg.camera_tls_verify,
                                   tls_ca=cfg.camera_tls_ca or None,
                                   auth=cfg.camera_auth or None)
    return create_frame_source("dir", input_dir=args.input_dir)
```

In `main`, replace the source if/else (lines 42–45):

```python
    if args.source == "webcam":
        source = WebcamFrameSource(index=args.camera_index, max_frames=args.num_frames)
    else:
        source = FileFrameSource(args.input_dir)
```

with:

```python
    source = build_source(args, load_config())
```

Also update the module docstring examples (lines 3–5) to:

```python
"""CLI: enroll a face artifact.

Examples:
    python -m enroll --input-dir workspace/enroll            # from saved images
    python -m enroll --source webcam --num-frames 30         # capture live
    python -m enroll --source http --camera-url http://192.168.1.50/capture
"""
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_enroll_cli.py -v`
Expected: all PASS.

- [ ] **Step 5: Run the full suite**

Run: `make test`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add src/enroll/__main__.py tests/test_enroll_cli.py
git commit -m "feat(enroll): --source http with --camera-url for the ESP32-CAM"
```

---

## Manual verification (after all tasks, needs the real ESP32)

Not part of the automated plan — spec acceptance criteria 1–4:

```bash
# recognizer against the device (snapshot mode)
CAMERA_URL=http://<esp32-ip>/capture make serve
# stream mode, self-signed HTTPS, pinned cert
CAMERA_URL=https://<esp32-ip>/stream CAMERA_HTTP_MODE=stream \
  CAMERA_TLS_CA=$HOME/Arduino/CameraWebServer/cert.pem make serve
# enroll from the device
uv run python -m enroll --source http --camera-url http://<esp32-ip>/capture
```

Unplug the ESP32 mid-run: the recognizer log should show `camera unavailable; reconnecting in …s` and recover when it returns.
