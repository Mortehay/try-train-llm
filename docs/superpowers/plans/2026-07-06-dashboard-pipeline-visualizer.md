# Dashboard — AI Pipeline Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a third **Pipeline** tab that renders the recognition flow (Camera → Face detect → Embedding → Match → Decision) as a horizontal strip, driven by the existing telemetry socket + the recognizer threshold, with a left→right pulse per event and clear idle states.

**Architecture:** A `PipelineView` component reflects the latest telemetry `event` (+ `frame`, `threshold`, `capture`/`recognize` from `/health`). Each stage lights and annotates from that event; a keyed CSS-keyframe overlay pulses on each new `event.ts`. The only backend change is surfacing `threshold` in the `/health` recognizer entry. No new dependency, no new telemetry type.

**Tech Stack:** FastAPI (one-line `/health` change); React 19 + TypeScript; Tailwind v4; Vitest + React Testing Library.

## Global Constraints

- **Match rule mirrors the backend exactly:** `is_me = distance <= threshold`, `confidence = 1 - distance` (`src/common/matching.py`). The Match bar colors green iff `distance <= threshold`.
- **Data source:** the existing `/ws` telemetry (`events[0]`, `frame`) and the `/health` recognizer entry (`threshold`, `capture`, `recognize`). No new stream/type.
- **Threshold surfacing:** `/health` recognizer entry adds `"threshold": metrics.get("threshold")`; `ServiceHealth` gains `threshold?: number`.
- **Five stages, exact labels:** `Camera`, `Face detect`, `Embedding`, `Match`, `Decision`.
- **Decision badges (exact):** `ME` (me), `NOT ME` (not-me), `NO FACE` (no-face), plus confidence as `NN%`.
- **Idle states:** capture-off → "capture is off — turn it on from the Live tab"; capture-on + recognize-off → "recognizer off — no inference"; recognizing + no event → "waiting for the first frame…".
- **Guards:** `distance`/`confidence` default via `?? 0`; a missing `threshold` hides the Match marker and shows raw distance. A partial event never throws.
- **Layout:** full-height `h-[calc(100vh-46px-32px)]`, consistent with the header(46)+healthbar(32) budget. No new dependency.
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` and `npm run build` from `src/web/frontend/`.

---

### Task 1: Surface the recognizer threshold in `/health`

**Files:**
- Modify: `src/web/health.py`, `src/web/frontend/src/health.ts`
- Test: `tests/test_health.py`

**Interfaces:**
- Produces: the `/health` recognizer entry includes `"threshold"` (from `/metrics`); `ServiceHealth.threshold?: number`.

- [ ] **Step 1: Update the failing health test**

In `tests/test_health.py`, `test_all_services_up`: add `threshold` to the fake `/metrics` route and to the expected recognizer dict. Change that test to:

```python
def test_all_services_up():
    agg = _agg({
        "/status": {"ready": True},
        "/metrics": {"frames_processed": 5, "me_detections": 2, "threshold": 0.35},
        "/healthz": {"model_ready": True},
    })
    report = asyncio.run(agg.gather(3))
    svc = {s["name"]: s for s in report["services"]}
    assert svc["recognizer"] == {"name": "recognizer", "up": True, "ready": True,
                                 "capture": False, "recognize": False,
                                 "frames_processed": 5, "me_detections": 2,
                                 "threshold": 0.35}
    assert svc["vlm"] == {"name": "vlm", "up": True, "model_ready": True}
    assert svc["web"] == {"name": "web", "up": True, "clients": 3}
    assert "ts" in report
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py::test_all_services_up -q`
Expected: FAIL — the returned recognizer dict has no `threshold` key.

- [ ] **Step 3: Add threshold to the recognizer entry**

In `src/web/health.py`, `_recognizer`, add the `threshold` key to the returned dict (after `me_detections`):

```python
            return {
                "name": "recognizer",
                "up": True,
                "ready": bool(status.get("ready", False)),
                "capture": bool(status.get("capture", False)),
                "recognize": bool(status.get("recognize", False)),
                "frames_processed": metrics.get("frames_processed", 0),
                "me_detections": metrics.get("me_detections", 0),
                "threshold": metrics.get("threshold"),
            }
```

- [ ] **Step 4: Extend the frontend type**

In `src/web/frontend/src/health.ts`, add `threshold?: number;` to `ServiceHealth` (after `me_detections?`):

```ts
export interface ServiceHealth {
  name: string;
  up: boolean;
  ready?: boolean;
  capture?: boolean;
  recognize?: boolean;
  model_ready?: boolean;
  frames_processed?: number;
  me_detections?: number;
  threshold?: number;
  clients?: number;
}
```

- [ ] **Step 5: Run the backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py -q`
Expected: PASS (the `test_vlm_down_and_missing_metrics_default_to_zero` case, whose `/metrics` is `{}`, now yields `threshold=None` but asserts only specific keys, so it stays green).

- [ ] **Step 6: Type-check the frontend**

Run (from `src/web/frontend/`): `npx tsc --noEmit`
Expected: PASS (type-only addition).

- [ ] **Step 7: Commit**

```bash
git add src/web/health.py src/web/frontend/src/health.ts tests/test_health.py
git commit -m "feat(web): surface recognizer threshold in /health"
```

---

### Task 2: `PipelineView` component

**Files:**
- Create: `src/web/frontend/src/components/PipelineView.tsx`
- Modify: `src/web/frontend/src/index.css` (pulse keyframe)
- Test: `src/web/frontend/src/components/__tests__/pipelineview.test.tsx` (new)

**Interfaces:**
- Consumes: `Prediction`, `FrameItem` (types.ts); `threshold`/`capture`/`recognize` from the recognizer `ServiceHealth`.
- Produces: `PipelineView({ event, frame, threshold, capture, recognize })`.

- [ ] **Step 1: Add the pulse keyframe**

In `src/web/frontend/src/index.css`, append after the `@import "tailwindcss";` line:

```css
@keyframes pipeline-flow {
  0% { transform: translateX(-40px); opacity: 0.7; }
  100% { transform: translateX(320px); opacity: 0; }
}
.pipeline-pulse {
  animation: pipeline-flow 600ms ease-out;
  background: linear-gradient(90deg, transparent, rgba(120, 200, 255, 0.35), transparent);
}
```

- [ ] **Step 2: Write the failing `PipelineView` tests**

Create `src/web/frontend/src/components/__tests__/pipelineview.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PipelineView } from "../PipelineView";
import type { FrameItem, Prediction } from "../../types";

function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true,
           is_me: true, confidence: 0.9, distance: 0.1, ...over };
}
const frame: FrameItem = { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA" };

describe("PipelineView", () => {
  it("renders the five stage labels when capturing + recognizing", () => {
    render(<PipelineView event={ev()} frame={frame} threshold={0.35} capture recognize />);
    for (const label of ["Camera", "Face detect", "Embedding", "Match", "Decision"]) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
  });

  it("shows the ME verdict + confidence for a me-event within threshold", () => {
    render(<PipelineView event={ev({ is_me: true, distance: 0.1, confidence: 0.9 })}
                         frame={frame} threshold={0.35} capture recognize />);
    expect(screen.getByText("ME")).toBeInTheDocument();
    expect(screen.getByText("90%")).toBeInTheDocument();
  });

  it("shows NO FACE for a no-face event", () => {
    render(<PipelineView event={ev({ has_face: false, is_me: false })}
                         frame={frame} threshold={0.35} capture recognize />);
    expect(screen.getByText("NO FACE")).toBeInTheDocument();
  });

  it("shows the capture-off idle state", () => {
    render(<PipelineView event={null} frame={null} capture={false} recognize={false} />);
    expect(screen.getByText(/capture is off/i)).toBeInTheDocument();
  });

  it("shows the recognizer-off preview state when capturing but not recognizing", () => {
    render(<PipelineView event={null} frame={frame} capture recognize={false} />);
    expect(screen.getByText(/recognizer off/i)).toBeInTheDocument();
  });
});
```

- [ ] **Step 3: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/pipelineview.test.tsx`
Expected: FAIL — `PipelineView` does not exist.

- [ ] **Step 4: Implement `PipelineView`**

Create `src/web/frontend/src/components/PipelineView.tsx`:

```tsx
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { FrameItem, Prediction } from "../types";

function Stage({ label, active, children }: { label: string; active: boolean; children: ReactNode }) {
  return (
    <div className={`flex flex-col items-center gap-[6px] w-[150px] ${active ? "opacity-100" : "opacity-40"}`}>
      <div className="text-[11px] uppercase tracking-wide text-[#9ab]">{label}</div>
      <div className="w-full min-h-[92px] flex items-center justify-center bg-[#1b1b1b] border border-[#303030] rounded-[6px] p-[6px]">
        {children}
      </div>
    </div>
  );
}

function Connector() {
  return <div className="self-center w-[22px] h-[2px] bg-[#3a3a3a]" />;
}

function MatchBar({ distance, threshold }: { distance: number; threshold?: number }) {
  const within = threshold != null && distance <= threshold;
  const max = Math.max(threshold != null ? threshold * 2 : 1, distance, 0.01);
  const distPct = Math.min(100, (distance / max) * 100);
  const thrPct = threshold != null ? Math.min(100, (threshold / max) * 100) : null;
  return (
    <div className="w-full text-[10px] text-[#9ab]">
      <div className="relative h-[8px] bg-[#111] rounded-[4px] mb-[6px]">
        <div
          className={`absolute top-0 left-0 h-full rounded-[4px] ${within ? "bg-[#6f6]" : "bg-[#f96]"}`}
          style={{ width: `${distPct}%` }}
        />
        {thrPct != null ? (
          <div className="absolute top-[-2px] h-[12px] w-[2px] bg-[#8cd]" style={{ left: `${thrPct}%` }} />
        ) : null}
      </div>
      <div>
        dist {distance.toFixed(3)}
        {threshold != null ? ` / thr ${threshold.toFixed(3)}` : ""}
      </div>
    </div>
  );
}

const VERDICTS: Record<string, { label: string; cls: string }> = {
  me: { label: "ME", cls: "bg-[#373] text-white" },
  "not-me": { label: "NOT ME", cls: "bg-[#763] text-white" },
  "no-face": { label: "NO FACE", cls: "bg-[#444] text-[#aaa]" },
};

function Verdict({ verdict, confidence }: { verdict: string; confidence: number }) {
  const v = VERDICTS[verdict];
  if (!v) return <span className="text-[11px] text-[#666]">—</span>;
  return (
    <div className="flex flex-col items-center gap-[3px]">
      <span className={`text-[12px] px-[8px] py-[2px] rounded-[6px] ${v.cls}`}>{v.label}</span>
      <span className="text-[10px] text-[#9ab]">{Math.round(confidence * 100)}%</span>
    </div>
  );
}

export function PipelineView({
  event,
  frame,
  threshold,
  capture,
  recognize,
}: {
  event: Prediction | null;
  frame: FrameItem | null;
  threshold?: number;
  capture?: boolean;
  recognize?: boolean;
}) {
  // Restart the pulse overlay on each new event (keyed remount of an empty span,
  // so the stages themselves never remount — no thumbnail flicker).
  const [pulseKey, setPulseKey] = useState(0);
  const lastTs = useRef<number | null>(null);
  useEffect(() => {
    if (event && event.ts !== lastTs.current) {
      lastTs.current = event.ts;
      setPulseKey((k) => k + 1);
    }
  }, [event]);

  const wrap =
    "h-[calc(100vh-46px-32px)] flex flex-col items-center justify-center gap-[12px] p-[10px] box-border";

  if (!capture) {
    return (
      <div className={`${wrap} text-[#666] text-[13px]`}>
        capture is off — turn it on from the Live tab
      </div>
    );
  }

  const recognizing = !!recognize;
  const hasFace = !!event?.has_face;
  const isMe = !!event?.is_me;
  const conf = event?.confidence ?? 0;
  const dist = event?.distance ?? 0;
  const verdict = !recognizing
    ? "off"
    : !event
      ? "wait"
      : !hasFace
        ? "no-face"
        : isMe
          ? "me"
          : "not-me";

  return (
    <div className={wrap}>
      <div className="relative flex items-stretch gap-[4px]">
        <span key={pulseKey} className="pointer-events-none absolute inset-0 pipeline-pulse" />
        <Stage label="Camera" active={!!capture}>
          {frame ? (
            <img
              alt="camera frame"
              src={`data:image/jpeg;base64,${frame.jpeg_b64}`}
              className="max-h-[80px] object-contain rounded-[4px]"
            />
          ) : (
            <span className="text-[10px] text-[#666]">no frame</span>
          )}
        </Stage>
        <Connector />
        <Stage label="Face detect" active={recognizing && hasFace}>
          <span className="text-[12px]">{!recognizing ? "—" : hasFace ? "face" : "none"}</span>
        </Stage>
        <Connector />
        <Stage label="Embedding" active={recognizing && hasFace}>
          <span className="text-[11px] text-[#8cd]">
            {recognizing && hasFace ? "512-d vector" : "—"}
          </span>
        </Stage>
        <Connector />
        <Stage label="Match" active={recognizing && hasFace}>
          {recognizing && hasFace ? (
            <MatchBar distance={dist} threshold={threshold} />
          ) : (
            <span className="text-[10px] text-[#666]">—</span>
          )}
        </Stage>
        <Connector />
        <Stage label="Decision" active={recognizing}>
          <Verdict verdict={verdict} confidence={conf} />
        </Stage>
      </div>
      {!recognizing ? (
        <div className="text-[#777] text-[12px]">recognizer off — no inference</div>
      ) : !event ? (
        <div className="text-[#777] text-[12px]">waiting for the first frame…</div>
      ) : null}
    </div>
  );
}
```

- [ ] **Step 5: Run the `PipelineView` tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/pipelineview.test.tsx`
Expected: PASS (5 passed).

- [ ] **Step 6: Commit**

```bash
git add src/web/frontend/src/components/PipelineView.tsx \
        src/web/frontend/src/components/__tests__/pipelineview.test.tsx \
        src/web/frontend/src/index.css
git commit -m "feat(web): PipelineView — animated recognition-flow strip"
```

---

### Task 3: Header third tab + App wiring

**Files:**
- Modify: `src/web/frontend/src/components/Header.tsx`, `src/web/frontend/src/App.tsx`
- Test: `src/web/frontend/src/components/__tests__/header.test.tsx`

**Interfaces:**
- Consumes: `PipelineView` (Task 2), the recognizer `ServiceHealth.threshold` (Task 1).
- Produces: `Header` supports a `"pipeline"` view; `App` renders `<PipelineView>` for it.

- [ ] **Step 1: Add the failing Header test cases**

Add to `src/web/frontend/src/components/__tests__/header.test.tsx` (inside the existing `describe("Header tabs", ...)` block):

```tsx
  it("renders all three tabs and selects pipeline when active", () => {
    render(<Header status="connected" view="pipeline" onViewChange={() => {}} />);
    expect(screen.getByRole("tab", { name: /live/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /metrics/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /pipeline/i })).toHaveAttribute("aria-selected", "true");
  });

  it("calls onViewChange('pipeline') when the pipeline tab is clicked", () => {
    const onViewChange = vi.fn();
    render(<Header status="connected" view="live" onViewChange={onViewChange} />);
    screen.getByRole("tab", { name: /pipeline/i }).click();
    expect(onViewChange).toHaveBeenCalledWith("pipeline");
  });
```

- [ ] **Step 2: Run to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/header.test.tsx`
Expected: FAIL — there is no `pipeline` tab.

- [ ] **Step 3: Generalize the Header tabs to three**

In `src/web/frontend/src/components/Header.tsx`, change the `View` type and the tab list:

```tsx
type View = "live" | "metrics" | "pipeline";
```

and change the mapped array from `(["live", "metrics"] as const)` to:

```tsx
          {(["live", "metrics", "pipeline"] as const).map((v) => (
```

(everything else in `Header` is unchanged — the `capitalize` class renders "Pipeline".)

- [ ] **Step 4: Run the Header tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/header.test.tsx`
Expected: PASS (the prior tab tests + the two new ones).

- [ ] **Step 5: Wire `PipelineView` into `App`**

In `src/web/frontend/src/App.tsx`:

Add the import (after the `MetricsView` import):

```tsx
import { PipelineView } from "./components/PipelineView";
```

Widen the view state:

```tsx
  const [view, setView] = useState<"live" | "metrics" | "pipeline">("live");
```

Replace the body's view branch (the `{view === "live" ? (...) : (<MetricsView .../>)}` block) with a three-way branch:

```tsx
      {view === "live" ? (
        <>
          <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px-120px)] box-border">
            <CameraPane frame={frame} latest={latest} />
            <EventsPane events={events} />
            <LogsPane logs={logs} />
          </div>
          <GalleryStrip detections={detections} />
        </>
      ) : view === "metrics" ? (
        <MetricsView samples={samples} />
      ) : (
        <PipelineView
          event={latest}
          frame={frame}
          threshold={recognizer?.threshold}
          capture={recognizer?.capture}
          recognize={recognizer?.recognize}
        />
      )}
```

(`recognizer` is already derived as `services.find((s) => s.name === "recognizer")`; `latest` is already `events[0] ?? null`.)

- [ ] **Step 6: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (the existing `App.test.tsx` still renders the title — Live is default); `npm run build` type-checks and bundles.

- [ ] **Step 7: Commit**

```bash
git add src/web/frontend/src/components/Header.tsx \
        src/web/frontend/src/App.tsx \
        src/web/frontend/src/components/__tests__/header.test.tsx
git commit -m "feat(web): Pipeline tab wired into the dashboard nav"
```

---

## Self-Review notes

- **Spec coverage:**
  - Threshold surfaced in `/health` + `ServiceHealth.threshold` → Task 1.
  - Five-stage strip (Camera/Face detect/Embedding/Match/Decision), per-stage data, Match bar mirroring `distance <= threshold`, Decision verdict + confidence, guards → Task 2 (`PipelineView`).
  - Per-event left→right pulse (keyed overlay, CSS keyframe) → Task 2 (index.css + `pulseKey`).
  - Idle states (capture-off / recognizer-off / waiting) → Task 2.
  - Third `Pipeline` tab + App view swap passing event/frame/threshold/capture/recognize → Task 3.
  - Acceptance 1–6 → Task 3 (tab), Task 2 (strip/pulse/idle/guards), Task 1 (threshold); both suites via each task's runs.
- **Placeholder scan:** none — every step has concrete code and exact commands.
- **Type consistency:** `PipelineView` props (`event: Prediction | null`, `frame: FrameItem | null`, `threshold?`, `capture?`, `recognize?`) match what `App` passes (`latest`, `frame`, `recognizer?.threshold`, `recognizer?.capture`, `recognizer?.recognize`). `recognizer?.threshold` is `number | undefined` — matches `threshold?: number` (Task 1). The verdict strings (`me`/`not-me`/`no-face`/`off`/`wait`) map to badges only for the three real verdicts; `off`/`wait` fall through to the "—"/bottom-message paths. Decision labels `ME`/`NOT ME`/`NO FACE` are distinct from the Face-detect body (`face`/`none`), so the no-face test's `getByText("NO FACE")` is unambiguous. The `View` union is `"live"|"metrics"|"pipeline"` in both `Header` and `App` (Task 3).
