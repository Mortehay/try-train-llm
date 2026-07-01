import numpy as np
import pytest

from common.frames import ArrayFrameSource
from conftest import make_frame
from enroll.core import run_enroll


def test_enroll_splits_holdout(fake_embedder):
    frames = ArrayFrameSource([make_frame(1) for _ in range(10)])
    result = run_enroll(frames, fake_embedder, holdout_fraction=0.2)
    assert result.n_frames == 10
    assert result.n_faces == 10
    assert result.embeddings.shape[0] == 8
    assert result.holdout.shape[0] == 2
    assert result.embeddings.shape[1] == 8


def test_enroll_ignores_no_face_frames(fake_embedder):
    frames = ArrayFrameSource([make_frame(1), make_frame(0), make_frame(1), make_frame(0)])
    result = run_enroll(frames, fake_embedder, holdout_fraction=0.0)
    assert result.n_frames == 4
    assert result.n_faces == 2
    assert result.embeddings.shape[0] == 2


def test_enroll_raises_when_no_faces(fake_embedder):
    frames = ArrayFrameSource([make_frame(0), make_frame(0)])
    with pytest.raises(ValueError, match="No faces"):
        run_enroll(frames, fake_embedder)


def test_enroll_never_holds_out_everything(fake_embedder):
    frames = ArrayFrameSource([make_frame(1), make_frame(1)])
    result = run_enroll(frames, fake_embedder, holdout_fraction=0.9)
    assert result.embeddings.shape[0] >= 1  # always keep at least one enrolled
