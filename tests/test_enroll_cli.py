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
