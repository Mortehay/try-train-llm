from common.frames import ArrayFrameSource
from conftest import make_frame


def test_array_frame_source_yields_all():
    frames = [make_frame(1), make_frame(2), make_frame(0)]
    got = list(ArrayFrameSource(frames))
    assert len(got) == 3
    assert int(got[0][0, 0, 0]) == 1


def test_array_frame_source_is_reiterable():
    src = ArrayFrameSource([make_frame(1)])
    assert len(list(src)) == 1
    assert len(list(src)) == 1  # second pass still works
