from pathlib import Path

from fastapi.testclient import TestClient

from web.app import create_app
from web.collector import Collector

# A path guaranteed not to contain a built bundle, so serving is deterministic
# regardless of whether a developer built dist/ locally.
_NO_DIST = Path("/nonexistent-frontend-dist-xyz")


def _client(frontend_dist: Path = _NO_DIST):
    return TestClient(create_app(collector=Collector(), frontend_dist=frontend_dist))


def test_healthz():
    assert _client().get("/healthz").json()["status"] == "ok"


def test_ingest_updates_snapshot_via_ws():
    client = _client()
    client.post("/ingest", json={"type": "log", "source": "recognizer",
                                 "message": "hello"})
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["logs"][-1]["message"] == "hello"


def test_ws_receives_live_broadcast():
    client = _client()
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # snapshot first
        client.post("/ingest", json={"type": "event", "source": "recognizer",
                                     "is_me": True})
        live = ws.receive_json()
        assert live["type"] == "event" and live["is_me"] is True


def test_ingest_ignores_malformed():
    client = _client()
    r = client.post("/ingest", json={"nonsense": 1})
    assert r.status_code == 200


def test_ingest_ignores_non_json_body():
    client = _client()
    r = client.post("/ingest", content=b"not-json-at-all",
                    headers={"content-type": "application/json"})
    assert r.status_code == 200
    r2 = client.post("/ingest", content=b"",
                     headers={"content-type": "application/json"})
    assert r2.status_code == 200


def test_root_serves_html():
    r = _client().get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_root_serves_placeholder_shell_when_unbuilt():
    html = _client().get("/").text
    assert 'id="root"' in html
    assert "web-dev" in html or "build-web" in html


def test_root_serves_built_index_when_present(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><html><body>BUILT SPA</body></html>")
    client = TestClient(create_app(collector=Collector(), frontend_dist=dist))
    r = client.get("/")
    assert r.status_code == 200 and "BUILT SPA" in r.text


def test_health_endpoint_returns_200_even_when_downstreams_down():
    from web.health import HealthAggregator

    class _DownClient:
        async def get(self, url, timeout=None):
            raise ConnectionError(url)

    agg = HealthAggregator("http://rec", "http://vlm", client=_DownClient())
    client = TestClient(create_app(collector=Collector(), frontend_dist=_NO_DIST,
                                   aggregator=agg))
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    names = {s["name"] for s in body["services"]}
    assert names == {"recognizer", "vlm", "web"}
    down = {s["name"] for s in body["services"] if s["up"] is False}
    assert down == {"recognizer", "vlm"}  # web is always up


def test_control_forwards_to_recognizer_and_returns_state():
    from web.health import HealthAggregator

    class _Resp:
        def __init__(self, data):
            self._d = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._d

    class _Client:
        def __init__(self):
            self.posted = None

        async def post(self, url, json=None, timeout=None):
            self.posted = (url, json)
            return _Resp({"capture": bool(json.get("capture")), "recognize": False})

        async def get(self, url, timeout=None):
            raise ConnectionError(url)

    fake = _Client()
    agg = HealthAggregator("http://rec", "http://vlm", client=fake)
    client = TestClient(create_app(collector=Collector(), frontend_dist=_NO_DIST,
                                   aggregator=agg))
    r = client.post("/control", json={"capture": True})
    assert r.status_code == 200 and r.json()["capture"] is True
    assert fake.posted[0] == "http://rec/control"


def test_ingest_accepts_detection_and_it_reaches_snapshot():
    client = _client()
    client.post("/ingest", json={"type": "detection", "ts": 1, "jpeg_b64": "x",
                                 "description": None, "confidence": 0.5})
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["detections"][-1]["jpeg_b64"] == "x"


def test_control_returns_502_when_recognizer_unreachable():
    from web.health import HealthAggregator

    class _Client:
        async def post(self, url, json=None, timeout=None):
            raise ConnectionError(url)

    agg = HealthAggregator("http://rec", "http://vlm", client=_Client())
    client = TestClient(create_app(collector=Collector(), frontend_dist=_NO_DIST,
                                   aggregator=agg))
    r = client.post("/control", json={"capture": True})
    assert r.status_code == 502


def test_metrics_history_empty_by_default():
    resp = _client().get("/metrics/history")
    assert resp.status_code == 200
    assert resp.json() == {"samples": []}


def test_metrics_history_returns_samples_oldest_first():
    from web.metrics import MetricsSampler
    sampler = MetricsSampler("http://rec:8950")
    sampler._history.append({"ts": 1, "fps": 1.0})
    sampler._history.append({"ts": 2, "fps": 2.0})
    client = TestClient(create_app(collector=Collector(),
                                   frontend_dist=_NO_DIST, sampler=sampler))
    body = client.get("/metrics/history").json()
    assert [s["ts"] for s in body["samples"]] == [1, 2]


class _FakeAgg:
    def __init__(self):
        self.calls = []

    async def gather(self, n):
        return {"ts": 0.0, "services": []}

    async def post_control(self, patch):
        return patch

    async def forward_post(self, path, body):
        self.calls.append((path, body))
        return {"pending": [], "negatives": 0,
                "learned": {"gallery_size": 1, "committed": 0, "metric": 0.0,
                            "has_learned_file": False},
                "learn_enabled": True, "studying": False}


def test_ingest_accepts_learning():
    col = Collector()
    app = create_app(collector=col, aggregator=_FakeAgg())
    client = TestClient(app)
    item = {"type": "learning", "ts": 2.0, "learn_enabled": True, "studying": True,
            "pending": [], "negatives": 1,
            "learned": {"gallery_size": 2, "committed": 1, "metric": 0.5,
                        "has_learned_file": True}}
    client.post("/ingest", json=item)
    assert col.snapshot()["learning"]["studying"] is True


def test_learn_commit_proxies():
    agg = _FakeAgg()
    client = TestClient(create_app(collector=Collector(), aggregator=agg))
    snap = client.post("/learn/commit", json={"accept": ["s1"]}).json()
    assert agg.calls == [("/learn/commit", {"accept": ["s1"]})]
    assert "learned" in snap


def test_learn_discard_proxies():
    agg = _FakeAgg()
    client = TestClient(create_app(collector=Collector(), aggregator=agg))
    client.post("/learn/discard", json={})
    assert agg.calls == [("/learn/discard", {})]
