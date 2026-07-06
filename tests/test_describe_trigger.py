import logging

import numpy as np

from common.matching import Prediction
from recognizer.describe_trigger import DescribeTrigger


class FakeClient:
    def __init__(self, text="a person at a desk"):
        self.text = text
        self.calls = 0

    def describe(self, frame):
        self.calls += 1
        return self.text


class InlineExecutor:
    """Runs submitted work synchronously so debounce timing is deterministic."""

    def submit(self, fn, *args):
        fn(*args)

    def shutdown(self, wait=False):
        pass


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def _me():
    return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def _not_me():
    return Prediction(is_me=False, distance=0.8, confidence=0.2, has_face=True)


def _no_face():
    return Prediction(is_me=False, distance=1.0, confidence=0.0, has_face=False)


def _trigger(client, clock):
    results = []
    trig = DescribeTrigger(client, on_result=results.append, interval=10.0,
                           clock=clock, executor=InlineExecutor())
    return trig, results


FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


def test_me_triggers_describe():
    client = FakeClient()
    trig, results = _trigger(client, FakeClock(0.0))
    assert trig.maybe_trigger(FRAME, _me()) is True
    assert client.calls == 1
    assert results == ["a person at a desk"]


def test_debounced_within_interval():
    client = FakeClient()
    clock = FakeClock(0.0)
    trig, results = _trigger(client, clock)
    assert trig.maybe_trigger(FRAME, _me()) is True
    clock.t = 5.0  # within 10s interval
    assert trig.maybe_trigger(FRAME, _me()) is False
    assert client.calls == 1


def test_fires_again_after_interval():
    client = FakeClient()
    clock = FakeClock(0.0)
    trig, results = _trigger(client, clock)
    trig.maybe_trigger(FRAME, _me())
    clock.t = 11.0
    assert trig.maybe_trigger(FRAME, _me()) is True
    assert client.calls == 2


def test_not_me_never_triggers():
    client = FakeClient()
    trig, results = _trigger(client, FakeClock(0.0))
    assert trig.maybe_trigger(FRAME, _not_me()) is False
    assert trig.maybe_trigger(FRAME, _no_face()) is False
    assert client.calls == 0


def test_describe_failure_is_swallowed():
    class Boom:
        def describe(self, frame):
            raise RuntimeError("vlm down")

    trig, results = _trigger(Boom(), FakeClock(0.0))
    # Should not raise; trigger returns True (it fired) but no result recorded.
    assert trig.maybe_trigger(FRAME, _me()) is True
    assert results == []


class _RaisingClient:
    def describe(self, frame):
        raise RuntimeError("vlm down")


def test_describe_success_logs_caption(caplog):
    trig = DescribeTrigger(FakeClient("a person at a desk"), on_result=lambda t: None,
                           interval=10.0, clock=FakeClock(), executor=InlineExecutor())
    with caplog.at_level(logging.INFO, logger="recognizer"):
        trig.maybe_trigger(np.zeros((4, 4, 3), np.uint8), _me())
    assert "describe: a person at a desk" in caplog.messages


def test_describe_failure_logs_warning(caplog):
    trig = DescribeTrigger(_RaisingClient(), on_result=lambda t: None,
                           interval=10.0, clock=FakeClock(), executor=InlineExecutor())
    with caplog.at_level(logging.WARNING, logger="recognizer"):
        trig.maybe_trigger(np.zeros((4, 4, 3), np.uint8), _me())  # must not raise
    assert any("describe failed" in m for m in caplog.messages)
