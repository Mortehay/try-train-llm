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


def test_autostart_defaults_true(monkeypatch):
    for k in ("CAPTURE_AUTOSTART", "RECOGNIZE_AUTOSTART"):
        monkeypatch.delenv(k, raising=False)
    import common.config as cfg
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.capture_autostart is True and c.recognize_autostart is True


def test_autostart_env_off(monkeypatch):
    import common.config as cfg
    monkeypatch.setenv("CAPTURE_AUTOSTART", "0")
    monkeypatch.setenv("RECOGNIZE_AUTOSTART", "0")
    importlib.reload(cfg)
    try:
        c = cfg.load_config()
        assert c.capture_autostart is False and c.recognize_autostart is False
    finally:
        # Restore module defaults so later tests aren't affected by the reload.
        monkeypatch.delenv("CAPTURE_AUTOSTART", raising=False)
        monkeypatch.delenv("RECOGNIZE_AUTOSTART", raising=False)
        importlib.reload(cfg)


def test_detect_autostart_defaults_false_and_reads_env(monkeypatch):
    import importlib
    import common.config as config
    monkeypatch.delenv("DETECT_AUTOSTART", raising=False)
    importlib.reload(config)
    assert config.Config().detect_autostart is False
    monkeypatch.setenv("DETECT_AUTOSTART", "1")
    importlib.reload(config)
    assert config.Config().detect_autostart is True
    monkeypatch.delenv("DETECT_AUTOSTART", raising=False)
    importlib.reload(config)


def test_camera_http_defaults(monkeypatch):
    for k in ("CAMERA_URL", "CAMERA_HTTP_MODE", "CAMERA_TLS_VERIFY",
              "CAMERA_TLS_CA", "CAMERA_AUTH"):
        monkeypatch.delenv(k, raising=False)
    import common.config as cfg
    importlib.reload(cfg)
    c = cfg.load_config()
    assert c.camera_url == ""
    assert c.camera_http_mode == "snapshot"
    assert c.camera_tls_verify is True
    assert c.camera_tls_ca == ""
    assert c.camera_auth == ""


def test_camera_http_env_overrides(monkeypatch):
    import common.config as cfg
    monkeypatch.setenv("CAMERA_URL", "https://esp32cam.local/capture")
    monkeypatch.setenv("CAMERA_HTTP_MODE", "stream")
    monkeypatch.setenv("CAMERA_TLS_VERIFY", "0")
    monkeypatch.setenv("CAMERA_TLS_CA", "/certs/esp32.pem")
    monkeypatch.setenv("CAMERA_AUTH", "user:pass")
    importlib.reload(cfg)
    try:
        c = cfg.load_config()
        assert c.camera_url == "https://esp32cam.local/capture"
        assert c.camera_http_mode == "stream"
        assert c.camera_tls_verify is False
        assert c.camera_tls_ca == "/certs/esp32.pem"
        assert c.camera_auth == "user:pass"
    finally:
        # Restore module defaults so later tests aren't affected by the reload.
        for k in ("CAMERA_URL", "CAMERA_HTTP_MODE", "CAMERA_TLS_VERIFY",
                  "CAMERA_TLS_CA", "CAMERA_AUTH"):
            monkeypatch.delenv(k, raising=False)
        importlib.reload(cfg)
