"""HTTP frame sources, tested against a local threaded HTTP server.

The test env has no OpenCV, so every source gets ``fake_decoder``: canned
payload bytes -> conftest marker frames (1 = FAKE_JPEG_1, 2 = FAKE_JPEG_2).
"""
import base64
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from common.frames import (FileFrameSource, HttpSnapshotFrameSource,
                            MjpegStreamFrameSource, WebcamFrameSource,
                            _ssl_context, create_frame_source)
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
        elif self.path == "/capture_bad":
            self._send_jpeg(b"NOT-A-JPEG")
        elif self.path in ("/stream", "/stream_nolen"):
            self._send_stream(with_length=self.path == "/stream")
        elif self.path == "/stream_bad":
            self._send_stream(with_length=True, payloads=(b"NOT-A-JPEG",) * 8)
        elif self.path == "/stream_badlen":
            self._send_stream_headers()
            self.wfile.write(b"\r\n--" + BOUNDARY + b"\r\n")
            self.wfile.write(b"Content-Length: not-a-number\r\n\r\n")
            self.wfile.write(FAKE_JPEG_1)
        elif self.path == "/stream_trunc":
            self._send_stream_headers()
            self.wfile.write(b"\r\n--" + BOUNDARY + b"\r\n")
            self.wfile.write(b"Content-Length: 999\r\n\r\n")
            self.wfile.write(b"SHORT")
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

    def _send_stream_headers(self):
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace;boundary=" + BOUNDARY.decode())
        self.end_headers()

    def _send_stream(self, with_length, payloads=(FAKE_JPEG_1, FAKE_JPEG_2)):
        # Same part shape as app_httpd.cpp: \r\n--B\r\n headers \r\n\r\n jpeg
        self._send_stream_headers()
        for payload in payloads:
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


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Suppress tracebacks for expected mid-stream client disconnects."""

    def handle_error(self, request, client_address):
        import sys
        exc = sys.exception()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _serve(handler_cls):
    server = QuietThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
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


def test_snapshot_persistent_undecodable_raises(camera_url):
    src = HttpSnapshotFrameSource(camera_url + "/capture_bad", decoder=fake_decoder)
    with pytest.raises(RuntimeError, match="consecutive undecodable"):
        list(src)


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


def test_stream_persistent_undecodable_raises(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream_bad", decoder=fake_decoder)
    with pytest.raises(RuntimeError, match="consecutive undecodable"):
        list(src)


def test_stream_malformed_content_length_ends_iteration(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream_badlen", decoder=fake_decoder)
    assert list(src) == []


def test_stream_truncated_body_ends_iteration(camera_url):
    src = MjpegStreamFrameSource(camera_url + "/stream_trunc", decoder=fake_decoder)
    assert list(src) == []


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
