from fastapi.testclient import TestClient

from web.app import create_app
from web.collector import Collector


def _client():
    return TestClient(create_app(collector=Collector()))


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


def test_root_serves_html():
    r = _client().get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_ingest_ignores_non_json_body():
    client = _client()
    r = client.post("/ingest", content=b"not-json-at-all",
                    headers={"content-type": "application/json"})
    assert r.status_code == 200
    r2 = client.post("/ingest", content=b"",
                     headers={"content-type": "application/json"})
    assert r2.status_code == 200


def test_root_page_has_dashboard_markup():
    html = _client().get("/").text
    assert 'id="camera"' in html
    assert 'id="events"' in html
    assert 'id="logs"' in html
    assert "/ws" in html
