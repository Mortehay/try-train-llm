# Dashboard Capture / Recognizer Toggles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two dashboard switches — Video Capture and AI Recognizer — that control the recognizer at runtime, with `make dashboard` coming up with both OFF and the camera released.

**Architecture:** The `CaptureLoop` gains two flags: `capture_enabled` gates the outer loop (owns/releases the camera), `recognize_enabled` gates the inner per-frame recognition (thumbnails still stream in preview). The recognizer exposes `POST /control` + reports the flags on `/status`; initial flags come from env (`CAPTURE_AUTOSTART`/`RECOGNIZE_AUTOSTART`, default on). The browser drives them same-origin through the web service (`POST /control` → recognizer), and reads current state from the Phase-2 `/health` poll.

**Tech Stack:** FastAPI + `httpx` (already a web dependency); React 19 + TypeScript; Vitest + React Testing Library.

## Global Constraints

- **Scope:** only the recognizer service, the web service, the frontend, and `compose`/`Makefile` change. No new dependencies.
- **Two-layer gating:** `capture_enabled` owns the camera (outer loop; off → source closed, thread idles); `recognize_enabled` gates recognition (inner). Preview (capture on, recognize off) pushes thumbnails but runs no `process_frame`/`push_event`/describe trigger.
- **`CaptureLoop` flag defaults are `True`** (backward compatible — existing loop tests unchanged); the app wires initial values from config.
- **Config:** `capture_autostart` (`CAPTURE_AUTOSTART`, default `True`) and `recognize_autostart` (`RECOGNIZE_AUTOSTART`, default `True`). `make serve` keeps auto-start; `make dashboard` sets both to `0`.
- **Recognizer control API:** `POST /control` body `{"capture"?: bool, "recognize"?: bool}` (omitted field unchanged) returns `{"capture": bool, "recognize": bool}`; `GET /status` additionally reports `capture`/`recognize`.
- **Web:** `POST /control` (same-origin) forwards the body to the recognizer and returns its response; HTTP 502 when the recognizer is unreachable. The `/health` recognizer entry surfaces `capture`/`recognize` from the same `/status` call it already makes.
- **Frontend:** two switches in the header; the AI Recognizer switch is disabled while capture is off; a click optimistically updates, converges on the health poll, and reverts on a failed post.
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` from `src/web/frontend/`.

---

### Task 1: CaptureLoop capture/recognize flags

**Files:**
- Modify: `src/recognizer/capture_loop.py`
- Test: `tests/test_capture_loop_toggles.py` (new)

**Interfaces:**
- Produces: `CaptureLoop(..., capture_enabled: bool = True, recognize_enabled: bool = True)` with those as settable attributes. `_run` idles (closing the source) while `capture_enabled` is false; `_consume` breaks when capture is disabled, always pushes throttled thumbnails, and only runs `process_frame`/`push_event`/the trigger when `recognize_enabled`.

- [ ] **Step 1: Write the failing toggle tests**

Create `tests/test_capture_loop_toggles.py`:

```python
import numpy as np

from common.frames import ArrayFrameSource, FrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Rec:
    def __init__(self):
        self.calls = 0

    def process_frame(self, frame):
        self.calls += 1
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


def _patch(monkeypatch):
    events, frames = [], []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", events.append)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame", frames.append)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda frame: "thumb")
    return events, frames


def test_preview_mode_thumbnails_but_no_recognition(monkeypatch):
    events, frames = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME, FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False)
    loop._consume()
    assert events == []          # recognition gated off
    assert rec.calls == 0        # process_frame never called
    assert len(frames) >= 1      # thumbnails still stream in preview


def test_full_mode_pushes_events(monkeypatch):
    events, _ = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert rec.calls == 1 and len(events) == 1


def test_consume_no_op_when_capture_disabled(monkeypatch):
    events, frames = _patch(monkeypatch)
    rec = _Rec()
    loop = CaptureLoop(rec, ArrayFrameSource([FRAME, FRAME]), fps=0,
                       capture_enabled=False)
    assert loop._consume() is False
    assert rec.calls == 0 and events == [] and frames == []


class _ClosingSource(FrameSource):
    def __init__(self):
        self.closed = 0

    def __iter__(self):
        return iter(())

    def close(self):
        self.closed += 1


class _OneShotStop:
    """A stand-in for the loop's stop Event: the first wait() ends the loop."""

    def __init__(self):
        self._s = False
        self.waits = 0

    def is_set(self):
        return self._s

    def set(self):
        self._s = True

    def wait(self, t):
        self.waits += 1
        self._s = True
        return True


def test_run_idles_and_releases_source_when_capture_off():
    src = _ClosingSource()
    loop = CaptureLoop(_Rec(), src, fps=0, capture_enabled=False)
    loop._stop = _OneShotStop()
    loop._run()
    assert src.closed >= 1        # camera released while paused
    assert loop._stop.waits == 1  # idled once, then stopped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_toggles.py -q`
Expected: FAIL — `CaptureLoop.__init__()` has no `capture_enabled`/`recognize_enabled` (TypeError).

- [ ] **Step 3: Refactor `CaptureLoop`**

Replace the `CaptureLoop` class body in `src/recognizer/capture_loop.py` (keep the module docstring/imports/`_log`) with:

```python
class CaptureLoop:
    def __init__(self, recognizer: Recognizer, source: FrameSource, fps: float = 2.0,
                 trigger=None, reconnect: bool = False,
                 backoff=(1.0, 2.0, 5.0, 10.0),
                 capture_enabled: bool = True, recognize_enabled: bool = True):
        self.recognizer = recognizer
        self.source = source
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.trigger = trigger  # optional DescribeTrigger; fires on "me" detections
        # When ``reconnect`` is set, a failed open or a dropped stream is retried
        # with backoff instead of killing the loop.
        self.reconnect = reconnect
        self.backoff = tuple(backoff) or (1.0,)
        # Runtime toggles (set from the request thread, read at the frame boundary;
        # plain bools are atomic under CPython). ``capture_enabled`` owns the camera
        # (outer loop); ``recognize_enabled`` gates per-frame recognition (inner).
        self.capture_enabled = capture_enabled
        self.recognize_enabled = recognize_enabled
        self._idle_poll = 0.2
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thumb = FrameThrottle(interval=1.0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="capture-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        attempt = 0
        try:
            while not self._stop.is_set():
                if not self.capture_enabled:
                    self.source.close()               # release the camera while paused
                    self._stop.wait(self._idle_poll)  # idle; wakes on stop()
                    attempt = 0
                    continue
                produced = False
                try:
                    produced = self._consume()
                except Exception as exc:  # open failure or read error
                    _log.warning("capture loop error: %s", exc)
                finally:
                    self.source.close()  # release the camera before retry/idle
                if self._stop.is_set():
                    break
                if not self.capture_enabled:
                    continue                          # toggled off mid-run -> idle
                if not self.reconnect:
                    break
                # A healthy run that ended reconnects fast; repeated open failures back off.
                attempt = 0 if produced else attempt + 1
                delay = self.backoff[min(attempt, len(self.backoff) - 1)]
                _log.warning("camera unavailable; reconnecting in %.1fs", delay)
                self._stop.wait(delay)
        finally:
            if self.trigger is not None:
                self.trigger.close()

    def _consume(self) -> bool:
        """Iterate the source once. Returns True if any frame was consumed."""
        produced = False
        for frame in self.source:
            if self._stop.is_set() or not self.capture_enabled:
                break
            produced = True
            if self._thumb.due():
                try:
                    telemetry.push_frame(encode_thumbnail(frame))
                except Exception:
                    pass  # skip a bad frame; never break the loop
            if self.recognize_enabled:
                pred = self.recognizer.process_frame(frame)
                telemetry.push_event(pred)
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
            if self.interval:
                time.sleep(self.interval)
        return produced

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
```

- [ ] **Step 4: Run the new tests and the existing loop tests**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_toggles.py tests/test_capture_loop_telemetry.py tests/test_capture_loop_reconnect.py -q`
Expected: PASS (new toggle tests + the existing loop tests, which pass unchanged because the flags default to `True`).

- [ ] **Step 5: Commit**

```bash
git add src/recognizer/capture_loop.py tests/test_capture_loop_toggles.py
git commit -m "feat(recognizer): capture_enabled/recognize_enabled flags on the capture loop"
```

---

### Task 2: Config autostart + recognizer control endpoint + ops wiring

**Files:**
- Modify: `src/common/config.py`, `src/recognizer/app.py`, `compose/docker-compose.yml`, `Makefile`
- Test: `tests/test_config.py`, `tests/test_recognizer_app.py`

**Interfaces:**
- Consumes: `CaptureLoop(..., capture_enabled, recognize_enabled)` (Task 1).
- Produces: `Config.capture_autostart` / `Config.recognize_autostart`; recognizer `POST /control` (body `{capture?, recognize?}` → `{capture, recognize}`) and `GET /status` reporting `capture`/`recognize`. `create_app` always builds `app.state.loop`; `start_loop` only gates the background thread.

- [ ] **Step 1: Write the failing config test**

Add to `tests/test_config.py`:

```python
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
```

- [ ] **Step 2: Run config tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -q`
Expected: FAIL — `Config` has no `capture_autostart`/`recognize_autostart`.

- [ ] **Step 3: Add the config fields**

In `src/common/config.py`, inside the `Config` dataclass, add after the `# Capture` block (the `camera_index`/`fps` lines):

```python
    # Runtime capture/recognition auto-start. The dashboard sets these to 0 so the
    # UI toggles start OFF; `make serve` leaves them on.
    capture_autostart: bool = _bool("CAPTURE_AUTOSTART", True)
    recognize_autostart: bool = _bool("RECOGNIZE_AUTOSTART", True)
```

- [ ] **Step 4: Run config tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -q`
Expected: PASS.

- [ ] **Step 5: Write the failing recognizer control tests**

Add to `tests/test_recognizer_app.py`:

```python
def test_control_toggles_and_status_reports(fake_embedder, reference):
    client, _ = _client(fake_embedder, reference)
    r = client.post("/control", json={"capture": False, "recognize": False})
    assert r.json() == {"capture": False, "recognize": False}
    assert client.get("/status").json()["capture"] is False
    r2 = client.post("/control", json={"capture": True})  # recognize left unchanged
    body = r2.json()
    assert body["capture"] is True and body["recognize"] is False
    assert client.get("/status").json()["recognize"] is False
```

- [ ] **Step 6: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_recognizer_app.py::test_control_toggles_and_status_reports -q`
Expected: FAIL — `/control` returns 404 (route not defined).

- [ ] **Step 7: Rewrite `create_app` in `src/recognizer/app.py`**

Replace the `create_app` function (leave the imports and `_default_app` as-is) with:

```python
def create_app(recognizer: Optional[Recognizer] = None,
               frame_source: Optional[FrameSource] = None,
               config: Optional[Config] = None,
               start_loop: bool = True) -> FastAPI:
    config = config or load_config()

    from common import telemetry
    telemetry.configure("recognizer", config.web_ingest_url, config.telemetry_enabled)

    if recognizer is None:
        npz = Path(config.models_dir) / f"{config.artifact_version}.npz"
        if not npz.exists():
            raise SystemExit(
                f"[!] No enrolled artifact at {npz}.\n"
                f"    Run `make enroll` (from images in ./workspace/enroll) or "
                f"`make enroll-webcam` to create it before serving."
            )
        artifact = load_artifact(config.models_dir, config.artifact_version)
        embedder = InsightFaceEmbedder(model_name=config.model_name,
                                       det_size=config.det_size,
                                       root=config.models_dir)
        recognizer = Recognizer(embedder, artifact.reference, artifact.threshold)

    app = FastAPI(title="recognize-me recognizer")
    app.state.recognizer = recognizer

    # The loop is always built (so /control and /status can report its flags); the
    # background thread only starts when start_loop is set. Initial flags come from
    # config so `make serve` auto-starts and the dashboard can start OFF.
    source = frame_source or WebcamFrameSource(index=config.camera_index)
    trigger = None
    if config.vlm_enabled:
        trigger = DescribeTrigger(
            client=VLMClient(config.vlm_url),
            on_result=recognizer.set_description,
            interval=config.describe_interval,
        )
    loop = CaptureLoop(recognizer, source, fps=config.fps, trigger=trigger,
                       reconnect=True,
                       capture_enabled=config.capture_autostart,
                       recognize_enabled=config.recognize_autostart)
    app.state.loop = loop

    if start_loop:
        @app.on_event("startup")
        def _startup() -> None:
            loop.start()

        @app.on_event("shutdown")
        def _shutdown() -> None:
            loop.stop()

    def _control_state() -> dict:
        lp = app.state.loop
        if lp is None:
            return {"capture": False, "recognize": False}
        return {"capture": lp.capture_enabled, "recognize": lp.recognize_enabled}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict:
        return {**app.state.recognizer.status(), **_control_state()}

    @app.post("/control")
    def control(patch: dict) -> dict:
        lp = app.state.loop
        if lp is not None:
            if "capture" in patch:
                lp.capture_enabled = bool(patch["capture"])
            if "recognize" in patch:
                lp.recognize_enabled = bool(patch["recognize"])
        return _control_state()

    @app.get("/predict")
    def predict_endpoint() -> dict:
        """Latest prediction from the live loop (computed continuously)."""
        return app.state.recognizer.status()

    @app.get("/description")
    def description() -> dict:
        """Latest VLM description (event-driven; None until the first 'me' detection)."""
        return {"description": app.state.recognizer.description}

    @app.get("/metrics")
    def metrics() -> dict:
        return app.state.recognizer.metrics()

    return app
```

- [ ] **Step 8: Run the recognizer app tests**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_recognizer_app.py -q`
Expected: PASS (the new control test plus the existing route tests, which are unaffected by the extra `/status` keys).

- [ ] **Step 9: Wire the env for compose + `make dashboard`**

In `compose/docker-compose.yml`, under the `recognizer:` service's `environment:` list, add:

```yaml
      - CAPTURE_AUTOSTART=${CAPTURE_AUTOSTART:-1}
      - RECOGNIZE_AUTOSTART=${RECOGNIZE_AUTOSTART:-1}
```

In `Makefile`, change the `dashboard` target's command to set both off (so the UI toggles start OFF):

```makefile
dashboard: build-recognizer build-web
	CAPTURE_AUTOSTART=0 RECOGNIZE_AUTOSTART=0 TELEMETRY_ENABLED=1 \
		docker compose -f compose/docker-compose.yml up recognizer web
```

(`make serve` sets neither, so the recognizer service defaults them to `1` and keeps auto-starting.)

- [ ] **Step 10: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 11: Commit**

```bash
git add src/common/config.py src/recognizer/app.py compose/docker-compose.yml Makefile \
        tests/test_config.py tests/test_recognizer_app.py
git commit -m "feat(recognizer): POST /control + /status flags + env-driven autostart; dashboard starts OFF"
```

---

### Task 3: Web `/control` proxy + `/health` capture/recognize flags

**Files:**
- Modify: `src/web/health.py`, `src/web/app.py`
- Test: `tests/test_health.py`, `tests/test_web_app.py`

**Interfaces:**
- Consumes: the recognizer `POST /control` and `/status` `capture`/`recognize` (Task 2).
- Produces: `HealthAggregator.post_control(patch: dict) -> dict` (forwards to `{recognizer_url}/control`); web `POST /control` returning the recognizer's state (502 on unreachable); the `/health` recognizer entry includes `capture`/`recognize`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_health.py`:

```python
def test_recognizer_entry_includes_control_flags():
    agg = _agg({
        "/status": {"ready": True, "capture": True, "recognize": False},
        "/metrics": {"frames_processed": 1, "me_detections": 0},
        "/healthz": {"model_ready": True},
    })
    report = asyncio.run(agg.gather(0))
    rec = {s["name"]: s for s in report["services"]}["recognizer"]
    assert rec["capture"] is True and rec["recognize"] is False
```

Add to `tests/test_web_app.py`:

```python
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py tests/test_web_app.py -q`
Expected: FAIL — `post_control` missing / `/control` 404 / recognizer entry has no `capture`.

- [ ] **Step 3: Extend `HealthAggregator` (`src/web/health.py`)**

In `_recognizer`, add the two flags to the returned dict (between `ready` and `frames_processed`):

```python
                "ready": bool(status.get("ready", False)),
                "capture": bool(status.get("capture", False)),
                "recognize": bool(status.get("recognize", False)),
                "frames_processed": metrics.get("frames_processed", 0),
```

Add a `post_control` method to the `HealthAggregator` class (after `_get_json`):

```python
    async def post_control(self, patch: dict) -> dict:
        """Forward a control patch to the recognizer's POST /control and return its state."""
        url = f"{self.recognizer_url}/control"
        if self._client is not None:
            resp = await self._client.post(url, json=patch, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(url, json=patch)
            resp.raise_for_status()
            return resp.json()
```

- [ ] **Step 4: Add `POST /control` to the web app (`src/web/app.py`)**

Add `HTTPException` to the FastAPI import:

```python
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
```

Add the route next to `/health` (before `_mount_frontend` is called):

```python
    @app.post("/control")
    async def control(patch: dict) -> dict:
        try:
            return await aggregator.post_control(patch)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py tests/test_web_app.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/web/health.py src/web/app.py tests/test_health.py tests/test_web_app.py
git commit -m "feat(web): POST /control proxy to recognizer + capture/recognize in /health"
```

---

### Task 4: Frontend control toggles

**Files:**
- Create: `src/web/frontend/src/components/ControlToggles.tsx`
- Modify: `src/web/frontend/src/health.ts`, `.../components/Header.tsx`, `.../App.tsx`
- Test: `.../src/components/__tests__/controltoggles.test.tsx`

**Interfaces:**
- Consumes: the web `POST /control` and `/health` `capture`/`recognize` (Task 3); `ServiceHealth` (`health.ts`).
- Produces: `ServiceHealth` gains `capture?`/`recognize?`; `ControlToggles({recognizer, postControl})`; `Header` gains an optional `children` slot.

- [ ] **Step 1: Add the health fields**

In `src/web/frontend/src/health.ts`, add to `ServiceHealth`:

```ts
  capture?: boolean;
  recognize?: boolean;
```

(so the interface reads `name, up, ready?, capture?, recognize?, model_ready?, frames_processed?, me_detections?, clients?`).

- [ ] **Step 2: Write the failing `ControlToggles` tests**

Create `src/web/frontend/src/components/__tests__/controltoggles.test.tsx`:

```tsx
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ControlToggles } from "../ControlToggles";
import type { ServiceHealth } from "../../health";

function rec(over: Partial<ServiceHealth> = {}): ServiceHealth {
  return { name: "recognizer", up: true, capture: false, recognize: false, ...over };
}

describe("ControlToggles", () => {
  it("reflects capture/recognize from health state", () => {
    render(<ControlToggles recognizer={rec({ capture: true })} postControl={vi.fn()} />);
    expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByLabelText("AI Recognizer")).toHaveAttribute("aria-pressed", "false");
  });

  it("disables the AI Recognizer switch when capture is off", () => {
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={vi.fn()} />);
    expect(screen.getByLabelText("AI Recognizer")).toBeDisabled();
  });

  it("posts the flipped field and optimistically updates on click", async () => {
    const postControl = vi.fn(async () => ({ capture: true, recognize: false }));
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    fireEvent.click(screen.getByLabelText("Video Capture"));
    expect(postControl).toHaveBeenCalledWith({ capture: true });
    await waitFor(() =>
      expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "true"));
  });

  it("reverts the optimistic state when the post fails", async () => {
    const postControl = vi.fn(async () => {
      throw new Error("502");
    });
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    fireEvent.click(screen.getByLabelText("Video Capture"));
    await waitFor(() =>
      expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "false"));
  });
});
```

- [ ] **Step 3: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/controltoggles.test.tsx`
Expected: FAIL — `ControlToggles` does not exist.

- [ ] **Step 4: Implement `ControlToggles`**

Create `src/web/frontend/src/components/ControlToggles.tsx`:

```tsx
import { useEffect, useState } from "react";
import type { ServiceHealth } from "../health";

export interface ControlState {
  capture: boolean;
  recognize: boolean;
}

export function ControlToggles({
  recognizer,
  postControl,
}: {
  recognizer?: ServiceHealth;
  postControl: (patch: Partial<ControlState>) => Promise<ControlState>;
}) {
  const up = !!recognizer?.up;
  const healthCapture = !!recognizer?.capture;
  const healthRecognize = !!recognizer?.recognize;

  // Optimistic overrides, held per field until the health poll confirms them.
  const [pending, setPending] = useState<Partial<ControlState>>({});
  const capture = pending.capture ?? healthCapture;
  const recognize = pending.recognize ?? healthRecognize;

  useEffect(() => {
    setPending((p) => {
      const next = { ...p };
      if (p.capture !== undefined && healthCapture === p.capture) delete next.capture;
      if (p.recognize !== undefined && healthRecognize === p.recognize) delete next.recognize;
      return next;
    });
  }, [healthCapture, healthRecognize]);

  const toggle = async (patch: Partial<ControlState>) => {
    setPending((p) => ({ ...p, ...patch }));
    try {
      await postControl(patch);
    } catch {
      setPending((p) => {
        const next = { ...p };
        for (const k of Object.keys(patch) as (keyof ControlState)[]) delete next[k];
        return next;
      });
    }
  };

  return (
    <div className="flex items-center gap-2">
      <Toggle label="Video Capture" on={capture} disabled={!up}
              onClick={() => toggle({ capture: !capture })} />
      <Toggle label="AI Recognizer" on={recognize} disabled={!up || !capture}
              onClick={() => toggle({ recognize: !recognize })} />
    </div>
  );
}

function Toggle({ label, on, disabled, onClick }: {
  label: string;
  on: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      className={`px-2 py-[2px] rounded-[10px] border text-[11px] ${
        on ? "bg-[#373] border-[#4a4] text-[#dfe]" : "bg-[#733] border-[#a44] text-[#fee]"
      } ${disabled ? "opacity-40 cursor-not-allowed" : "cursor-pointer"}`}
    >
      {label}: {on ? "on" : "off"}
    </button>
  );
}
```

- [ ] **Step 5: Run the `ControlToggles` tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/controltoggles.test.tsx`
Expected: PASS (4 passed).

- [ ] **Step 6: Add a `children` slot to `Header`**

Replace `src/web/frontend/src/components/Header.tsx` with:

```tsx
import type { ReactNode } from "react";
import type { ConnStatus } from "../types";

const LABEL: Record<ConnStatus, string> = {
  connecting: "connecting…",
  connected: "connected",
  disconnected: "disconnected — retrying",
};

export function Header({ status, children }: { status: ConnStatus; children?: ReactNode }) {
  const connected = status === "connected";
  return (
    <header className="flex items-center gap-3 px-[14px] py-[8px] bg-[#1e1e1e] border-b border-[#333]">
      <strong>recognize-me</strong>
      <span
        role="status"
        className={`text-xs px-2 py-[2px] rounded-[10px] ${connected ? "bg-[#373]" : "bg-[#733]"}`}
      >
        {LABEL[status]}
      </span>
      {children ? <div className="ml-auto">{children}</div> : null}
    </header>
  );
}
```

- [ ] **Step 7: Wire the toggles into `App`**

Replace `src/web/frontend/src/App.tsx` with:

```tsx
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { ControlToggles, type ControlState } from "./components/ControlToggles";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";

async function postControl(patch: Partial<ControlState>): Promise<ControlState> {
  const resp = await fetch("/control", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!resp.ok) throw new Error(`control failed: ${resp.status}`);
  return (await resp.json()) as ControlState;
}

export default function App() {
  const { status, events, logs, frame } = useTelemetrySocket();
  const { services } = useHealth();
  const recognizer = services.find((s) => s.name === "recognizer");
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status}>
        <ControlToggles recognizer={recognizer} postControl={postControl} />
      </Header>
      <HealthBar services={services} />
      <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px)] box-border">
        <CameraPane frame={frame} latest={latest} />
        <EventsPane events={events} />
        <LogsPane logs={logs} />
      </div>
    </div>
  );
}
```

- [ ] **Step 8: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (including the App smoke test — `ControlToggles` renders with `recognizer` undefined and both switches disabled, since the setup stub makes `fetch` reject so `services` stays empty); `npm run build` type-checks and writes `dist/`.

- [ ] **Step 9: Commit**

```bash
git add src/web/frontend/src/health.ts src/web/frontend/src/components/ControlToggles.tsx \
        src/web/frontend/src/components/__tests__/controltoggles.test.tsx \
        src/web/frontend/src/components/Header.tsx src/web/frontend/src/App.tsx
git commit -m "feat(web): header Video Capture / AI Recognizer toggles"
```

---

## Self-Review notes

- **Spec coverage:**
  - Loop decoupling (capture gates camera/outer, recognize gates inner, preview thumbnails) → Task 1.
  - Env-driven initial state (`CAPTURE_AUTOSTART`/`RECOGNIZE_AUTOSTART`, default on; dashboard off) + recognizer `POST /control` + `/status` flags → Task 2 (incl. compose + `make dashboard`).
  - Web `POST /control` proxy (502 on unreachable) + `/health` `capture`/`recognize` → Task 3.
  - `ControlToggles` in the header, recognizer disabled when capture off, optimistic + converge + revert → Task 4.
  - Acceptance 1–2 (dashboard both off, camera released; preview then recognition) → Tasks 1–2 behavior + Task 2 ops; 3 (recognizer disabled when capture off) → Task 4; 4 (state on reload / multi-dashboard) → Task 3 `/health` + Task 4 convergence; 5 (`make serve` unchanged) → Task 2 defaults; 6 (suites) → each task's runs.
- **Placeholder scan:** none — every step has concrete code and exact commands.
- **Type consistency:** `capture_enabled`/`recognize_enabled` are named identically across the loop (Task 1), `create_app` wiring (Task 2), and the loop's flag reads. The control payload `{capture, recognize}` matches across recognizer `POST /control` (Task 2), `HealthAggregator.post_control` (Task 3), web `POST /control` (Task 3), and `ControlState`/`postControl` (Task 4). `ServiceHealth.capture`/`recognize` (Task 4 `health.ts`) match the keys the aggregator emits (Task 3). `Header`'s new optional `children` is backward-compatible (existing `<Header status=…/>` callers unaffected).
