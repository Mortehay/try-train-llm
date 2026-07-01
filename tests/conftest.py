"""Shared test fixtures.

A fake embedder encodes identity in the frame's first pixel so tests need no
camera, OpenCV, or InsightFace model:
    marker 1 -> "me"      marker 2 -> "other"      marker 0 -> no face
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.matching import Reference  # noqa: E402

ME, OTHER, NOFACE = 1, 2, 0
DIM = 8

_ME_VEC = np.zeros(DIM, dtype=np.float32)
_ME_VEC[0] = 1.0
_OTHER_VEC = np.zeros(DIM, dtype=np.float32)
_OTHER_VEC[1] = 1.0


def make_frame(marker: int) -> np.ndarray:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0, 0] = marker
    return frame


class FakeEmbedder:
    def embed(self, frame):
        marker = int(frame[0, 0, 0])
        if marker == ME:
            return _ME_VEC.copy()
        if marker == OTHER:
            return _OTHER_VEC.copy()
        return None


@pytest.fixture
def me_vec():
    return _ME_VEC.copy()


@pytest.fixture
def other_vec():
    return _OTHER_VEC.copy()


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def reference():
    return Reference(_ME_VEC.reshape(1, -1))


@pytest.fixture
def me_frame():
    return make_frame(ME)


@pytest.fixture
def other_frame():
    return make_frame(OTHER)


@pytest.fixture
def noface_frame():
    return make_frame(NOFACE)
