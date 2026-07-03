import importlib

from common.config import load_config


def test_telemetry_defaults(monkeypatch):
    for k in ("TELEMETRY_ENABLED", "WEB_INGEST_URL", "WEB_PORT"):
        monkeypatch.delenv(k, raising=False)
    import common.config as cfg
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.telemetry_enabled is False
    assert c.web_ingest_url == "http://localhost:8960/ingest"
    assert c.web_port == 8960
