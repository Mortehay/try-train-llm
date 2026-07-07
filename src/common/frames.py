"""Frame sources.

A frame source yields BGR uint8 ``numpy`` arrays shaped ``(H, W, 3)`` — the same
layout OpenCV produces. Keeping this behind a small interface is what lets the
enroll job and the recognizer run against a live webcam in production and against
in-memory arrays or image files in tests (no camera required).
"""
from __future__ import annotations

import base64
import ssl
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator, List

import numpy as np


class FrameSource:
    """Base interface: iterate to get frames, ``close`` to release resources."""

    def __iter__(self) -> Iterator[np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - default no-op
        pass


class ArrayFrameSource(FrameSource):
    """In-memory frames. Used by tests and by callers that already hold images."""

    def __init__(self, frames: Iterable[np.ndarray]):
        self._frames: List[np.ndarray] = list(frames)

    def __iter__(self) -> Iterator[np.ndarray]:
        yield from self._frames


class FileFrameSource(FrameSource):
    """Decode image files from a directory (lazy OpenCV import)."""

    _EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2  # lazy: keep tests free of the OpenCV dependency

        for path in sorted(self.directory.iterdir()):
            if path.suffix.lower() not in self._EXTS:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                yield img


class WebcamFrameSource(FrameSource):
    """Live capture via V4L2 (lazy OpenCV import). Infinite unless ``max_frames``."""

    def __init__(self, index: int = 0, max_frames: int | None = None):
        self.index = index
        self.max_frames = max_frames
        self._cap = None

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2

        self._cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.index}")
        count = 0
        while self.max_frames is None or count < self.max_frames:
            ok, frame = self._cap.read()
            if not ok:
                break
            count += 1
            yield frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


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
    flaky camera shouldn't kill a run), but persistent failure is bounded:
    after ``_MAX_CONSECUTIVE_BAD`` bad bodies in a row a ``RuntimeError`` is
    raised (lands in the caller's reconnect/backoff path).
    """

    _MAX_CONSECUTIVE_BAD = 5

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
        bad = 0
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
                bad += 1
                if bad >= self._MAX_CONSECUTIVE_BAD:
                    raise RuntimeError(
                        f"{bad} consecutive undecodable snapshot bodies "
                        f"from {self.url}")
                continue
            bad = 0
            count += 1
            yield frame


class MjpegStreamFrameSource(FrameSource):
    """Read an MJPEG stream (``multipart/x-mixed-replace``), e.g. ESP32-CAM ``/stream``.

    Parses parts by their ``Content-Length`` header when present (the ESP32
    always sends it), falling back to scanning for the boundary line.
    Re-iterating reopens the connection — that is how the capture loop
    reconnects after a drop. Undecodable parts are skipped (transient
    corruption on a flaky camera shouldn't kill a run), but persistent
    failure is bounded: after ``_MAX_CONSECUTIVE_BAD`` bad parts in a row a
    ``RuntimeError`` is raised (lands in the caller's reconnect/backoff path).
    """

    _MAX_CONSECUTIVE_BAD = 5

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
        bad = 0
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
                    # transient corrupt JPEG: skip, don't kill the stream —
                    # but bound persistent failure so callers can reconnect.
                    bad += 1
                    if bad >= self._MAX_CONSECUTIVE_BAD:
                        raise RuntimeError(
                            f"{bad} consecutive undecodable stream parts "
                            f"from {self.url}")
                    continue
                bad = 0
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
