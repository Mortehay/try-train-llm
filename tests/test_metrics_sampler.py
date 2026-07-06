import asyncio

from web.metrics import MetricsSampler


class _FakeResp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _FakeClient:
    """Routes GETs by URL substring; a value that is an Exception is raised."""

    def __init__(self, routes):
        self.routes = routes

    async def get(self, url, timeout=None):
        for key, val in self.routes.items():
            if key in url:
                if isinstance(val, Exception):
                    raise val
                return _FakeResp(val)
        raise ConnectionError(url)


class _Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def _metrics(fp=0, me=0, nf=0, dc=0):
    return {"frames_processed": fp, "me_detections": me,
            "no_face_frames": nf, "describe_count": dc}


def _sampler(routes, clock, **kw):
    return MetricsSampler("http://rec:8950", client=_FakeClient(routes), clock=clock, **kw)


def test_first_tick_sets_baseline_only():
    s = _sampler({"/metrics": _metrics(10, 3, 2, 1),
                  "/status": {"ready": True, "confidence": 0.8}}, _Clock(100.0))
    asyncio.run(s.tick())
    assert s.samples() == []


def test_second_tick_computes_rates():
    clock = _Clock(100.0)
    routes = {"/metrics": _metrics(10, 3, 2, 1),
              "/status": {"ready": True, "confidence": 0.8}}
    s = _sampler(routes, clock)
    asyncio.run(s.tick())                      # baseline
    clock.t = 105.0                            # +5s
    routes["/metrics"] = _metrics(20, 4, 2, 1)
    routes["/status"] = {"ready": True, "confidence": 0.6}
    asyncio.run(s.tick())
    [sample] = s.samples()
    assert sample["ts"] == 105.0
    assert sample["fps"] == 2.0                # 10 frames / 5s
    assert sample["me_per_min"] == 12.0        # 1 detection / 5s * 60
    assert sample["noface_per_min"] == 0.0
    assert sample["describe_per_min"] == 0.0
    assert sample["confidence"] == 0.6


def test_counter_reset_yields_zero_not_negative():
    clock = _Clock(0.0)
    routes = {"/metrics": _metrics(100, 10, 5, 2), "/status": {"ready": False}}
    s = _sampler(routes, clock)
    asyncio.run(s.tick())                       # baseline at 100
    clock.t = 5.0
    routes["/metrics"] = _metrics(3, 0, 0, 0)   # recognizer restarted
    asyncio.run(s.tick())
    [sample] = s.samples()
    assert sample["fps"] == 0.0
    assert sample["me_per_min"] == 0.0
    assert sample["confidence"] is None         # not ready -> null


def test_fetch_failure_skips_tick_and_keeps_baseline():
    clock = _Clock(0.0)
    routes = {"/metrics": _metrics(10, 0, 0, 0), "/status": {"ready": True, "confidence": 0.5}}
    s = _sampler(routes, clock)
    asyncio.run(s.tick())                        # baseline at ts=0, fp=10
    clock.t = 5.0
    routes["/metrics"] = ConnectionError("down")
    asyncio.run(s.tick())                        # skipped
    assert s.samples() == []
    clock.t = 10.0                               # recovery
    routes["/metrics"] = _metrics(20, 0, 0, 0)
    asyncio.run(s.tick())
    [sample] = s.samples()
    assert sample["fps"] == 1.0                  # (20-10) / (10-0): baseline unchanged by the skip


def test_history_caps_at_size():
    clock = _Clock(0.0)
    routes = {"/metrics": _metrics(0, 0, 0, 0), "/status": {"ready": False}}
    s = _sampler(routes, clock, history_size=3)
    asyncio.run(s.tick())                        # baseline
    for i in range(1, 6):
        clock.t = float(i)
        routes["/metrics"] = _metrics(i, 0, 0, 0)
        asyncio.run(s.tick())
    samples = s.samples()
    assert len(samples) == 3
    assert [round(x["ts"]) for x in samples] == [3, 4, 5]   # oldest evicted
