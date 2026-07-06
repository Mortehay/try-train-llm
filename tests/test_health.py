import asyncio

from web.health import HealthAggregator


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


def _agg(routes):
    return HealthAggregator("http://rec:8950", "http://vlm:8951", client=_FakeClient(routes))


def test_all_services_up():
    agg = _agg({
        "/status": {"ready": True},
        "/metrics": {"frames_processed": 5, "me_detections": 2, "threshold": 0.35},
        "/healthz": {"model_ready": True},
    })
    report = asyncio.run(agg.gather(3))
    svc = {s["name"]: s for s in report["services"]}
    assert svc["recognizer"] == {"name": "recognizer", "up": True, "ready": True,
                                 "capture": False, "recognize": False, "detect": False,
                                 "learn": False,
                                 "frames_processed": 5, "me_detections": 2,
                                 "threshold": 0.35}
    assert svc["vlm"] == {"name": "vlm", "up": True, "model_ready": True}
    assert svc["web"] == {"name": "web", "up": True, "clients": 3}
    assert "ts" in report


def test_recognizer_down_others_unaffected():
    agg = _agg({"/status": ConnectionError("down"), "/healthz": {"model_ready": False}})
    report = asyncio.run(agg.gather(0))
    svc = {s["name"]: s for s in report["services"]}
    assert svc["recognizer"] == {"name": "recognizer", "up": False}
    assert svc["vlm"] == {"name": "vlm", "up": True, "model_ready": False}
    assert svc["web"]["clients"] == 0


def test_vlm_down_and_missing_metrics_default_to_zero():
    agg = _agg({"/status": {"ready": False}, "/metrics": {}, "/healthz": ConnectionError("x")})
    report = asyncio.run(agg.gather(1))
    svc = {s["name"]: s for s in report["services"]}
    assert svc["vlm"] == {"name": "vlm", "up": False}
    assert svc["recognizer"]["ready"] is False
    assert svc["recognizer"]["frames_processed"] == 0
    assert svc["recognizer"]["me_detections"] == 0


def test_recognizer_entry_includes_control_flags():
    agg = _agg({
        "/status": {"ready": True, "capture": True, "recognize": False},
        "/metrics": {"frames_processed": 1, "me_detections": 0},
        "/healthz": {"model_ready": True},
    })
    report = asyncio.run(agg.gather(0))
    rec = {s["name"]: s for s in report["services"]}["recognizer"]
    assert rec["capture"] is True and rec["recognize"] is False
