# Dashboard Phase 3 — Detection Gallery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retain a short history of recent "me" detections (thumbnail + optional SmolVLM caption + confidence) and show them as a newest-first horizontal filmstrip under the dashboard's 3-pane grid.

**Architecture:** A new `detection` telemetry type flows like `event`/`log`/`frame`: emitted by the recognizer's capture loop on a throttled "me" frame, retained by the web `Collector` in a bounded ring buffer, streamed over the existing `/ws` and included in the snapshot; the React socket hook accumulates a capped `detections` list and a `GalleryStrip` renders it.

**Tech Stack:** FastAPI; React 19 + TypeScript; Vitest + React Testing Library.

## Global Constraints

- **New telemetry type only** — no change to recognition classification or the describe trigger; the recognizer/vlm services are otherwise untouched.
- **Detection envelope (exact):** `{"type": "detection", "ts": <float>, "source": <str>, "jpeg_b64": <str>, "description": <str|null>, "confidence": <float>}`.
- **Capture point (integration):** the emit goes INSIDE the `if self.recognize_enabled:` block of `_consume` in `src/recognizer/capture_loop.py` (the loop was refactored by the toggles feature). A detection is emitted when `pred.has_face and pred.is_me` and a **5.0s** gallery throttle is due; `description` is `self.recognizer.description` (latest known, may be `None`); wrapped in try/except so a bad frame never breaks the loop.
- **Ring buffer cap 20** on both the collector and the frontend hook.
- **Layout:** a fixed `h-[120px]` filmstrip under the grid; the grid height becomes `calc(100vh-46px-32px-120px)` (header 46 + health bar 32 + gallery 120).
- **No new dependencies.**
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` from `src/web/frontend/`.

---

### Task 1: Backend detection pipeline (telemetry → capture loop → collector → ingest)

**Files:**
- Modify: `src/common/telemetry.py`, `src/recognizer/capture_loop.py`, `src/web/collector.py`, `src/web/app.py`
- Test: `tests/test_telemetry.py`, `tests/test_capture_loop_gallery.py` (new), `tests/test_web_collector.py`, `tests/test_web_app.py`

**Interfaces:**
- Produces: `detection_envelope(source, jpeg_b64, description, confidence, ts) -> dict`; `push_detection(jpeg_b64, description, confidence)`; the capture loop's throttled emit; `Collector` retains `detections` (cap 20) and includes them in `snapshot()`; `/ingest` accepts `type:"detection"`.

- [ ] **Step 1: Write the failing telemetry tests**

Add to `tests/test_telemetry.py` (it already imports `telemetry as tel` and the envelope helpers):

```python
def test_detection_envelope_shape():
    from common.telemetry import detection_envelope
    env = detection_envelope("recognizer", "AABB", "at a desk", 0.82, ts=4.0)
    assert env == {"type": "detection", "ts": 4.0, "source": "recognizer",
                   "jpeg_b64": "AABB", "description": "at a desk", "confidence": 0.82}


def test_push_detection_noop_when_unconfigured():
    tel.reset()
    tel.push_detection("AABB", None, 0.5)   # must not raise


def test_configure_enables_push_detection():
    seen = []
    tel.reset()
    tel.configure("recognizer", ingest_url="http://x/ingest", enabled=True,
                  clock=lambda: 9.0)
    tel._client.stop()
    tel._client.transport = seen.append
    tel.push_detection("AABB", "hi", 0.7)
    assert tel._client._drain_once(0.1)
    assert seen[0] == {"type": "detection", "ts": 9.0, "source": "recognizer",
                       "jpeg_b64": "AABB", "description": "hi", "confidence": 0.7}
    tel.reset()
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: FAIL — `detection_envelope`/`push_detection` do not exist.

- [ ] **Step 3: Add the envelope + push helper**

In `src/common/telemetry.py`, add after `frame_envelope`:

```python
def detection_envelope(source: str, jpeg_b64: str, description: Optional[str],
                       confidence: float, ts: float) -> dict:
    return {"type": "detection", "ts": ts, "source": source, "jpeg_b64": jpeg_b64,
            "description": description, "confidence": confidence}
```

Add after `push_frame`:

```python
def push_detection(jpeg_b64: str, description: Optional[str], confidence: float) -> None:
    if _client is None:
        return
    _client.send(detection_envelope(_source, jpeg_b64, description, confidence, _clock()))
```

- [ ] **Step 4: Run telemetry tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: PASS.

- [ ] **Step 5: Write the failing capture-loop gallery test**

Create `tests/test_capture_loop_gallery.py`:

```python
import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _RecMe:
    description = "a person at a desk"

    def process_frame(self, frame):
        return Prediction(is_me=True, distance=0.1, confidence=0.9, has_face=True)


class _RecNotMe:
    description = None

    def process_frame(self, frame):
        return Prediction(is_me=False, distance=0.8, confidence=0.2, has_face=True)


def _patch(monkeypatch):
    detections = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame", lambda f: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_detection",
                        lambda jpeg, desc, conf: detections.append((jpeg, desc, conf)))
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda frame: "thumb")
    return detections


def test_me_frame_emits_gallery_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert detections == [("thumb", "a person at a desk", 0.9)]


def test_not_me_frame_emits_no_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecNotMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    loop._consume()
    assert detections == []


def test_preview_mode_emits_no_detection(monkeypatch):
    detections = _patch(monkeypatch)
    loop = CaptureLoop(_RecMe(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False)
    loop._consume()
    assert detections == []   # recognition gated off -> no me-detection -> no gallery item
```

- [ ] **Step 6: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_gallery.py -q`
Expected: FAIL — `push_detection` not called (no gallery emit yet), so `test_me_frame_emits_gallery_detection` fails.

- [ ] **Step 7: Add the throttled emit to the capture loop**

In `src/recognizer/capture_loop.py`, in `__init__`, add a second throttle right after the `self._thumb = FrameThrottle(interval=1.0)` line:

```python
        self._gallery = FrameThrottle(interval=5.0)  # detection gallery entries
```

In `_consume`, extend the `if self.recognize_enabled:` block to emit a gallery detection (add the `if pred.has_face ...` block after the trigger call):

```python
            if self.recognize_enabled:
                pred = self.recognizer.process_frame(frame)
                telemetry.push_event(pred)
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
                if pred.has_face and pred.is_me and self._gallery.due():
                    try:
                        telemetry.push_detection(encode_thumbnail(frame),
                                                 self.recognizer.description,
                                                 pred.confidence)
                    except Exception:
                        pass  # a bad frame must never break the loop
```

- [ ] **Step 8: Run the gallery + existing loop tests**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_gallery.py tests/test_capture_loop_toggles.py tests/test_capture_loop_telemetry.py tests/test_capture_loop_reconnect.py -q`
Expected: PASS — the new gallery tests plus the existing loop tests (unaffected: their fake recognizers either lack `.description` or run without `encode_thumbnail` stubbed, so the emit's try/except swallows and no detection is produced in those tests).

- [ ] **Step 9: Write the failing collector + ingest tests**

Add to `tests/test_web_collector.py`:

```python
def test_detections_retained_capped_and_in_snapshot():
    from web.collector import Collector
    c = Collector()
    for i in range(25):
        c.record({"type": "detection", "ts": i, "jpeg_b64": "x",
                  "description": None, "confidence": 0.5})
    snap = c.snapshot()
    assert len(snap["detections"]) == 20
    assert snap["detections"][-1]["ts"] == 24   # newest kept, oldest evicted
```

Add to `tests/test_web_app.py`:

```python
def test_ingest_accepts_detection_and_it_reaches_snapshot():
    client = _client()
    client.post("/ingest", json={"type": "detection", "ts": 1, "jpeg_b64": "x",
                                 "description": None, "confidence": 0.5})
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["detections"][-1]["jpeg_b64"] == "x"
```

- [ ] **Step 10: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_collector.py tests/test_web_app.py -q`
Expected: FAIL — `snapshot()` has no `detections`, and `/ingest` drops `type:"detection"`.

- [ ] **Step 11: Extend the collector and the ingest allow-list**

In `src/web/collector.py`, add a detections buffer. Change `__init__`:

```python
    def __init__(self, max_events: int = 200, max_logs: int = 500,
                 max_detections: int = 20):
        self._events = deque(maxlen=max_events)
        self._logs = deque(maxlen=max_logs)
        self._detections = deque(maxlen=max_detections)
        self._frame = None
```

Add a branch in `record` (after the `frame` branch):

```python
        elif kind == "detection":
            self._detections.append(item)
```

Add `detections` to `snapshot`:

```python
    def snapshot(self) -> dict:
        return {"type": "snapshot", "events": list(self._events),
                "logs": list(self._logs), "frame": self._frame,
                "detections": list(self._detections)}
```

In `src/web/app.py`, add `"detection"` to the allow-list:

```python
_ALLOWED = {"log", "event", "frame", "detection"}
```

- [ ] **Step 12: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 13: Commit**

```bash
git add src/common/telemetry.py src/recognizer/capture_loop.py src/web/collector.py \
        src/web/app.py tests/test_telemetry.py tests/test_capture_loop_gallery.py \
        tests/test_web_collector.py tests/test_web_app.py
git commit -m "feat(dashboard): detection telemetry type — throttled me-detection gallery items"
```

---

### Task 2: Frontend types + socket hook accumulation

**Files:**
- Modify: `src/web/frontend/src/types.ts`, `.../src/hooks/useTelemetrySocket.ts`
- Test: `.../src/hooks/__tests__/useTelemetrySocket.test.ts`

**Interfaces:**
- Consumes: the `detection` envelope + snapshot `detections` (Task 1).
- Produces: `DetectionItem` type; `useTelemetrySocket` returns `detections: DetectionItem[]` (newest-first, capped 20).

- [ ] **Step 1: Add the `DetectionItem` type**

In `src/web/frontend/src/types.ts`, add after `FrameItem`:

```ts
export interface DetectionItem {
  type: "detection";
  ts: number;
  source: string;
  jpeg_b64: string;
  description?: string | null;
  confidence: number;
}
```

Extend `Snapshot` with `detections` and add `DetectionItem` to `WsMessage`:

```ts
export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
  detections: DetectionItem[];
}

export type WsMessage = Prediction | LogItem | FrameItem | DetectionItem | Snapshot;
```

- [ ] **Step 2: Write the failing hook tests**

Add to `src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts` (reuse the file's existing `setup()`/`act` harness):

```ts
it("prepends detection messages and caps at 20", () => {
  const { view, sockets } = setup();
  act(() => {
    for (let i = 0; i < 25; i++)
      sockets[0].emit({ type: "detection", ts: i, source: "recognizer",
                        jpeg_b64: "x", description: null, confidence: 0.5 });
  });
  expect(view.result.current.detections).toHaveLength(20);
  expect(view.result.current.detections[0].ts).toBe(24); // newest first
});

it("populates detections from a snapshot", () => {
  const { view, sockets } = setup();
  act(() => sockets[0].emit({
    type: "snapshot", events: [], logs: [], frame: null,
    detections: [{ type: "detection", ts: 1, source: "recognizer",
                   jpeg_b64: "a", description: "hi", confidence: 0.8 }],
  }));
  expect(view.result.current.detections).toHaveLength(1);
  expect(view.result.current.detections[0].description).toBe("hi");
});
```

- [ ] **Step 3: Run to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useTelemetrySocket.test.ts`
Expected: FAIL — `result.current.detections` is undefined.

- [ ] **Step 4: Add detections to the hook**

In `src/web/frontend/src/hooks/useTelemetrySocket.ts`:

Add the import and a cap constant:

```ts
import type {
  ConnStatus,
  DetectionItem,
  FrameItem,
  LogItem,
  Prediction,
  WsMessage,
} from "../types";
```

```ts
const MAX_DETECTIONS = 20;
```

Add to the `TelemetryState` interface:

```ts
  detections: DetectionItem[];
```

Add state inside the hook (next to the other `useState`s):

```ts
  const [detections, setDetections] = useState<DetectionItem[]>([]);
```

In `apply`, handle the snapshot's `detections` and the live `detection` message:

```ts
        case "snapshot":
          setEvents((msg.events ?? []).slice(-MAX_EVENTS).reverse());
          setLogs((msg.logs ?? []).slice(-MAX_LOGS));
          setFrame(msg.frame ?? null);
          setDetections((msg.detections ?? []).slice(-MAX_DETECTIONS).reverse());
          break;
```

```ts
        case "detection":
          setDetections((prev) => [msg, ...prev].slice(0, MAX_DETECTIONS));
          break;
```

Return `detections`:

```ts
  return { status, events, logs, frame, detections };
```

- [ ] **Step 5: Run the hook tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useTelemetrySocket.test.ts`
Expected: PASS (all prior hook tests + the two new ones).

- [ ] **Step 6: Commit**

```bash
git add src/web/frontend/src/types.ts src/web/frontend/src/hooks/useTelemetrySocket.ts \
        src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts
git commit -m "feat(web): accumulate detections in the telemetry socket hook"
```

---

### Task 3: Frontend `GalleryStrip` + App layout

**Files:**
- Create: `src/web/frontend/src/components/GalleryStrip.tsx`
- Modify: `src/web/frontend/src/App.tsx`
- Test: `.../src/components/__tests__/gallerystrip.test.tsx`

**Interfaces:**
- Consumes: `DetectionItem` (Task 2 types) and `useTelemetrySocket().detections` (Task 2 hook); `fmtTime` from `../format`.
- Produces: `GalleryStrip({detections})` rendered under the grid.

- [ ] **Step 1: Write the failing `GalleryStrip` tests**

Create `src/web/frontend/src/components/__tests__/gallerystrip.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { GalleryStrip } from "../GalleryStrip";
import type { DetectionItem } from "../../types";

function det(over: Partial<DetectionItem> = {}): DetectionItem {
  return { type: "detection", ts: 1, source: "recognizer", jpeg_b64: "AAA",
           description: "a person", confidence: 0.82, ...over };
}

describe("GalleryStrip", () => {
  it("renders a detection card with thumbnail and description", () => {
    render(<GalleryStrip detections={[det()]} />);
    expect(screen.getByAltText(/detection/i)).toHaveAttribute(
      "src", "data:image/jpeg;base64,AAA");
    expect(screen.getByText("a person")).toBeInTheDocument();
  });

  it("shows an em dash for a detection with no description", () => {
    render(<GalleryStrip detections={[det({ description: null })]} />);
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("shows a placeholder when there are no detections", () => {
    render(<GalleryStrip detections={[]} />);
    expect(screen.getByText(/no detections yet/i)).toBeInTheDocument();
  });
});
```

- [ ] **Step 2: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/gallerystrip.test.tsx`
Expected: FAIL — `GalleryStrip` does not exist.

- [ ] **Step 3: Implement `GalleryStrip`**

Create `src/web/frontend/src/components/GalleryStrip.tsx`:

```tsx
import type { DetectionItem } from "../types";
import { fmtTime } from "../format";

export function GalleryStrip({ detections }: { detections: DetectionItem[] }) {
  return (
    <div className="h-[120px] box-border flex gap-[8px] items-stretch overflow-x-auto px-[10px] py-[6px] bg-[#161616] border-t border-[#2a2a2a]">
      {detections.length === 0 ? (
        <span className="text-[#666] text-[12px] self-center">no detections yet</span>
      ) : (
        detections.map((d, i) => (
          <div
            key={`${d.ts}-${i}`}
            className="flex-none w-[140px] flex flex-col bg-[#1b1b1b] border border-[#303030] rounded-[6px] overflow-hidden"
          >
            <img
              alt={`detection ${fmtTime(d.ts)}`}
              src={`data:image/jpeg;base64,${d.jpeg_b64}`}
              className="w-full h-[64px] object-cover bg-black"
            />
            <div className="px-[6px] py-[2px] text-[10px] text-[#9ab]">
              {fmtTime(d.ts)} · {(d.confidence ?? 0).toFixed(2)}
            </div>
            <div className="px-[6px] pb-[4px] text-[10px] text-[#8cd] italic truncate">
              {d.description ? d.description : "—"}
            </div>
          </div>
        ))
      )}
    </div>
  );
}
```

- [ ] **Step 4: Run the `GalleryStrip` tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/gallerystrip.test.tsx`
Expected: PASS (3 passed).

- [ ] **Step 5: Wire `GalleryStrip` into `App`**

Replace `src/web/frontend/src/App.tsx` with (adds the `detections` destructure, the `GalleryStrip` import + render, and the grid-height change; everything else — the header toggles, health bar, panes — is unchanged):

```tsx
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { ControlToggles, type ControlState } from "./components/ControlToggles";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";
import { GalleryStrip } from "./components/GalleryStrip";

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
  const { status, events, logs, frame, detections } = useTelemetrySocket();
  const { services } = useHealth();
  const recognizer = services.find((s) => s.name === "recognizer");
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status}>
        <ControlToggles recognizer={recognizer} postControl={postControl} />
      </Header>
      <HealthBar services={services} />
      <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px-120px)] box-border">
        <CameraPane frame={frame} latest={latest} />
        <EventsPane events={events} />
        <LogsPane logs={logs} />
      </div>
      <GalleryStrip detections={detections} />
    </div>
  );
}
```

- [ ] **Step 6: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (including the App smoke test — `GalleryStrip` renders the "no detections yet" placeholder for the empty initial state); `npm run build` type-checks and writes `dist/`.

- [ ] **Step 7: Commit**

```bash
git add src/web/frontend/src/components/GalleryStrip.tsx \
        src/web/frontend/src/components/__tests__/gallerystrip.test.tsx \
        src/web/frontend/src/App.tsx
git commit -m "feat(web): detection gallery filmstrip under the dashboard grid"
```

---

## Self-Review notes

- **Spec coverage:**
  - New `detection` telemetry type + envelope shape → Task 1 (`detection_envelope`/`push_detection`).
  - Throttled capture on "me" frames, description = latest known, inside the recognize_enabled block → Task 1 capture-loop emit (integration note honored).
  - Collector ring buffer (cap 20) + snapshot + `/ingest` allow-list → Task 1.
  - `DetectionItem` type + hook accumulation (cap 20, newest-first, snapshot) → Task 2.
  - `GalleryStrip` filmstrip (thumbnail + `time · conf` + caption/"—" + empty placeholder) + App layout (`calc(100vh-46px-32px-120px)`, `h-[120px]`) → Task 3.
  - Acceptance 1–5 → Task 1 emit/retain, Task 2 hook, Task 3 render/layout; both suites via each task's runs.
- **Placeholder scan:** none — every step has concrete code and exact commands.
- **Type consistency:** the detection payload keys (`ts`, `source`, `jpeg_b64`, `description`, `confidence`) match across `detection_envelope` (Task 1), `DetectionItem` (Task 2), and `GalleryStrip` (Task 3). `Snapshot.detections` (Task 2) matches `collector.snapshot()["detections"]` (Task 1). The hook returns `detections` (Task 2) and `App`/`GalleryStrip` consume it (Task 3). Caps are 20 on both the collector (Task 1) and the hook `MAX_DETECTIONS` (Task 2).
