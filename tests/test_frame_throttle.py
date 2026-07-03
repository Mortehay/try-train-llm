import base64

import numpy as np

from recognizer.frame_throttle import FrameThrottle, encode_thumbnail


class _Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_throttle_allows_first_then_blocks_until_interval():
    clk = _Clock()
    thr = FrameThrottle(interval=1.0, clock=clk)
    assert thr.due() is True     # first call always due
    assert thr.due() is False    # same time -> blocked
    clk.t = 1.5
    assert thr.due() is True     # interval elapsed


def test_encode_thumbnail_returns_base64_jpeg():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    b64 = encode_thumbnail(frame, width=240)
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8"   # JPEG SOI marker
