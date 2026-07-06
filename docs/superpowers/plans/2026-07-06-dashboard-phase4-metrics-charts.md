# Dashboard Phase 4 — Metrics / Historical Charts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retain a bounded, server-side time-series of derived pipeline rates (fps, detection rate, confidence, describe activity) sampled every ~5s in the web service, and render it as historical recharts line charts on a dedicated Metrics view reachable from a `Live | Metrics` tab toggle.

**Architecture:** A `MetricsSampler` in the web service reads the recognizer's `/metrics` + `/status` on a steady background cadence, converts consecutive cumulative reads into per-interval rates, and keeps them in a ring buffer (cap 720). `GET /metrics/history` returns the buffer; a `useMetricsHistory` poll hook (mirroring `useHealth`) feeds a `MetricsView` of four recharts `LineChart`s. The recognizer and Phases 1–3 are untouched.

**Tech Stack:** FastAPI (asyncio lifespan background task, httpx); React 19 + TypeScript; recharts 3.x (new dep, build-time only); Vitest + React Testing Library.

## Global Constraints

- **`MetricSample` shape (exact):** `{"ts": <float>, "fps": <float>, "me_per_min": <float>, "noface_per_min": <float>, "describe_per_min": <float>, "confidence": <float|null>}`.
- **Rates are deltas** between consecutive cumulative reads over the wall-clock interval; `*_per_min` = per-second rate × 60.
- **Counter reset** (a tracked counter's current value < previous) → that counter's delta is **0** for the interval (no negative spike), and the baseline is re-set.
- **Fetch failure** on a tick → **skip** (no sample appended, baseline unchanged) — a gap, not fake zeros.
- **Ring buffer cap 720** (`METRICS_HISTORY_SIZE`), sample interval **5.0s** (`METRICS_SAMPLE_INTERVAL`), both web-service env with those defaults.
- **`/metrics/history`** returns `{"samples": [...]}` oldest-first, always HTTP 200, empty list until the first delta exists.
- **Recognizer + capture loop + Phases 1–3 unchanged.** All retention is web-side.
- **recharts** is the only new dependency; it bundles into `dist/` at build time (no runtime Node).
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` and `npm run build` from `src/web/frontend/`.

---

### Task 1: Backend metrics sampler + `/metrics/history` endpoint

**Files:**
- Create: `src/web/metrics.py`
- Modify: `src/web/app.py`
- Test: `tests/test_metrics_sampler.py` (new), `tests/test_web_app.py`

**Interfaces:**
- Produces: `MetricsSampler(recognizer_url, client=None, history_size=720, interval=5.0, clock=time.time)` with `async tick()` and `samples() -> list[dict]`; `create_app(..., sampler=None)`; `GET /metrics/history -> {"samples": [...]}`.

- [ ] **Step 1: Write the failing sampler tests**

Create `tests/test_metrics_sampler.py`:

```python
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_metrics_sampler.py -q`
Expected: FAIL — `web.metrics` does not exist.

- [ ] **Step 3: Implement `MetricsSampler`**

Create `src/web/metrics.py`:

```python
"""Server-side sampling of recognizer metrics into a bounded time-series.

A background task reads the recognizer's cumulative counters (/metrics) and
latest prediction (/status) on a steady cadence, converts consecutive reads into
per-interval rates, and retains them in a ring buffer for the dashboard's
historical charts. Every read is best-effort: a failed read skips the tick, and a
counter reset (recognizer restart) yields a zeroed interval, not a negative spike.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

import httpx

_TIMEOUT = 2.0
_COUNTERS = ("frames_processed", "me_detections", "no_face_frames", "describe_count")


class MetricsSampler:
    def __init__(self, recognizer_url: str, client: Optional[Any] = None,
                 history_size: int = 720, interval: float = 5.0,
                 clock=time.time):
        self.recognizer_url = recognizer_url.rstrip("/")
        self.interval = interval
        self._client = client  # injected for tests; else one is created per read
        self._clock = clock
        self._history: deque = deque(maxlen=history_size)
        self._prev: Optional[dict] = None
        self._prev_ts: Optional[float] = None

    def samples(self) -> list:
        return list(self._history)

    async def _get_json(self, url: str) -> Any:
        if self._client is not None:
            resp = await self._client.get(url, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def tick(self) -> None:
        now = self._clock()
        try:
            metrics = await self._get_json(f"{self.recognizer_url}/metrics")
            status = await self._get_json(f"{self.recognizer_url}/status")
        except Exception:
            return  # transient outage: skip, keep baseline (leaves a gap)
        cur = {k: metrics.get(k, 0) for k in _COUNTERS}
        if self._prev is None or self._prev_ts is None:
            self._prev, self._prev_ts = cur, now
            return
        interval = now - self._prev_ts
        if interval <= 0:
            self._prev, self._prev_ts = cur, now
            return
        confidence = status.get("confidence") if status.get("ready") else None
        self._history.append({
            "ts": now,
            "fps": self._rate(cur, "frames_processed", interval),
            "me_per_min": self._rate(cur, "me_detections", interval) * 60,
            "noface_per_min": self._rate(cur, "no_face_frames", interval) * 60,
            "describe_per_min": self._rate(cur, "describe_count", interval) * 60,
            "confidence": confidence,
        })
        self._prev, self._prev_ts = cur, now

    def _rate(self, cur: dict, key: str, interval: float) -> float:
        delta = cur[key] - self._prev[key]
        if delta < 0:  # counter reset (recognizer restart) -> no negative spike
            delta = 0
        return delta / interval
```

- [ ] **Step 4: Run the sampler tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_metrics_sampler.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Write the failing endpoint tests**

Add to `tests/test_web_app.py` (it already imports `TestClient`, `create_app`, `Collector`, and defines `_NO_DIST` + `_client`):

```python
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
```

- [ ] **Step 6: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_web_app.py -q`
Expected: FAIL — `create_app` has no `sampler` param / no `/metrics/history` route.

- [ ] **Step 7: Wire the sampler + endpoint + lifespan into the web app**

In `src/web/app.py`:

Add imports near the top (after the existing `from __future__` line and stdlib imports):

```python
import asyncio
from contextlib import asynccontextmanager, suppress
```

Add the import alongside the other `web.*` imports:

```python
from web.metrics import MetricsSampler
```

Add a module-level loop helper (place it just above `create_app`):

```python
async def _sampler_loop(sampler: MetricsSampler) -> None:
    while True:
        await asyncio.sleep(sampler.interval)
        try:
            await sampler.tick()
        except Exception:
            pass  # a bad tick must never kill the sampler loop
```

Change the `create_app` signature to accept an injectable sampler:

```python
def create_app(collector: Optional[Collector] = None,
               frontend_dist: Optional[Path] = None,
               aggregator: Optional[HealthAggregator] = None,
               sampler: Optional[MetricsSampler] = None) -> FastAPI:
```

Inside `create_app`, after the `aggregator` block (`app.state.aggregator = aggregator`), build the sampler and a lifespan, and construct the app WITH that lifespan. Replace the existing `app = FastAPI(title="recognize-me web")` line so the app is created after the sampler + lifespan exist. The final ordering inside `create_app` is:

```python
    collector = collector or Collector()
    manager = ConnectionManager()
    if aggregator is None:
        aggregator = HealthAggregator(
            os.getenv("RECOGNIZER_URL", "http://localhost:8950"),
            os.getenv("VLM_URL", "http://localhost:8951"),
        )
    if sampler is None:
        sampler = MetricsSampler(
            os.getenv("RECOGNIZER_URL", "http://localhost:8950"),
            history_size=int(os.getenv("METRICS_HISTORY_SIZE", "720")),
            interval=float(os.getenv("METRICS_SAMPLE_INTERVAL", "5.0")),
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(_sampler_loop(sampler))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="recognize-me web", lifespan=lifespan)
    app.state.collector = collector
    app.state.manager = manager
    app.state.aggregator = aggregator
    app.state.sampler = sampler
```

(The old `app.state.collector`/`app.state.manager` assignments that previously sat right after `app = FastAPI(...)` are now folded into the block above — do not leave duplicates.)

Add the endpoint next to the other routes (e.g. after `/health`):

```python
    @app.get("/metrics/history")
    def metrics_history() -> dict:
        return {"samples": sampler.samples()}
```

- [ ] **Step 8: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions. (Existing web tests use `_client()` without a context manager, so the lifespan/background task never starts during tests.)

- [ ] **Step 9: Commit**

```bash
git add src/web/metrics.py src/web/app.py tests/test_metrics_sampler.py tests/test_web_app.py
git commit -m "feat(web): sample recognizer metrics into a retained time-series + /metrics/history"
```

---

### Task 2: Frontend types + `useMetricsHistory` poll hook

**Files:**
- Modify: `src/web/frontend/src/types.ts`
- Create: `src/web/frontend/src/hooks/useMetricsHistory.ts`
- Test: `src/web/frontend/src/hooks/__tests__/useMetricsHistory.test.ts` (new)

**Interfaces:**
- Consumes: `GET /metrics/history` → `{ samples: MetricSample[] }` (Task 1).
- Produces: `MetricSample` / `MetricsHistory` types; `useMetricsHistory(fetcher?) -> { samples: MetricSample[] }`.

- [ ] **Step 1: Add the types**

In `src/web/frontend/src/types.ts`, add (after the existing interfaces):

```ts
export interface MetricSample {
  ts: number;
  fps: number;
  me_per_min: number;
  noface_per_min: number;
  describe_per_min: number;
  confidence: number | null;
}

export interface MetricsHistory {
  samples: MetricSample[];
}
```

- [ ] **Step 2: Write the failing hook tests**

Create `src/web/frontend/src/hooks/__tests__/useMetricsHistory.test.ts`:

```ts
import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useMetricsHistory } from "../useMetricsHistory";

function jsonResponse(data: unknown): Response {
  return { json: async () => data } as unknown as Response;
}

const one = {
  samples: [{ ts: 1, fps: 2, me_per_min: 3, noface_per_min: 1,
              describe_per_min: 0, confidence: 0.8 }],
};

afterEach(() => {
  vi.useRealTimers();
});

describe("useMetricsHistory", () => {
  it("populates samples on a successful poll", async () => {
    const fetcher = vi.fn(async () => jsonResponse(one));
    const { result } = renderHook(() => useMetricsHistory(fetcher));
    await waitFor(() => expect(result.current.samples).toHaveLength(1));
    expect(result.current.samples[0].fps).toBe(2);
  });

  it("keeps the previous samples when a later poll rejects", async () => {
    vi.useFakeTimers();
    const fetcher = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(one))
      .mockRejectedValue(new Error("network"));
    const { result } = renderHook(() => useMetricsHistory(fetcher));
    await vi.advanceTimersByTimeAsync(0);       // flush the initial poll
    expect(result.current.samples).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(5000);    // interval fires -> reject
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(result.current.samples).toHaveLength(1);  // retained
  });

  it("stops polling after unmount", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn(async () => jsonResponse({ samples: [] }));
    const { unmount } = renderHook(() => useMetricsHistory(fetcher));
    expect(fetcher).toHaveBeenCalledTimes(1);   // initial poll fires synchronously
    unmount();
    await vi.advanceTimersByTimeAsync(9000);
    expect(fetcher).toHaveBeenCalledTimes(1);   // interval cleared on unmount
  });
});
```

Note: if React logs `act(...)` warnings around `advanceTimersByTimeAsync`, wrap those calls in `act(async () => { await vi.advanceTimersByTimeAsync(...); })` (`import { act } from "@testing-library/react"`). Warnings alone do not fail the run.

- [ ] **Step 3: Run to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useMetricsHistory.test.ts`
Expected: FAIL — `useMetricsHistory` does not exist.

- [ ] **Step 4: Implement the hook**

Create `src/web/frontend/src/hooks/useMetricsHistory.ts` (mirrors `useHealth`: default fetcher resolved INSIDE the effect, interval poll, cleanup on unmount, keep-last-on-failure):

```ts
import { useEffect, useState } from "react";
import type { MetricSample, MetricsHistory } from "../types";

const POLL_MS = 5000;

export type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;

export function useMetricsHistory(fetcher?: Fetcher): { samples: MetricSample[] } {
  const [samples, setSamples] = useState<MetricSample[]>([]);

  useEffect(() => {
    // Resolve the default INSIDE the effect so the dependency array stays stable.
    const doFetch = fetcher ?? ((url: string, init?: RequestInit) => fetch(url, init));
    let disposed = false;
    const controller = new AbortController();

    const poll = async () => {
      try {
        const resp = await doFetch("/metrics/history", { signal: controller.signal });
        const body = (await resp.json()) as MetricsHistory;
        if (disposed) return;
        setSamples(body.samples ?? []);
      } catch {
        // keep the last samples on a failed poll
      }
    };

    poll();
    const id = setInterval(poll, POLL_MS);
    return () => {
      disposed = true;
      clearInterval(id);
      controller.abort();
    };
  }, [fetcher]);

  return { samples };
}
```

- [ ] **Step 5: Run the hook tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useMetricsHistory.test.ts`
Expected: PASS (3 passed).

- [ ] **Step 6: Commit**

```bash
git add src/web/frontend/src/types.ts \
        src/web/frontend/src/hooks/useMetricsHistory.ts \
        src/web/frontend/src/hooks/__tests__/useMetricsHistory.test.ts
git commit -m "feat(web): useMetricsHistory poll hook + MetricSample types"
```

---

### Task 3: `MetricsView` charts + Header tabs + App wiring (recharts)

**Files:**
- Modify: `src/web/frontend/package.json` (+ `package-lock.json`), `src/web/frontend/src/components/Header.tsx`, `src/web/frontend/src/App.tsx`
- Create: `src/web/frontend/src/components/MetricsView.tsx`
- Test: `src/web/frontend/src/components/__tests__/metricsview.test.tsx` (new), `src/web/frontend/src/components/__tests__/header.test.tsx` (new)

**Interfaces:**
- Consumes: `MetricSample` + `useMetricsHistory().samples` (Task 2); `fmtTime` from `../format`.
- Produces: `MetricsView({ samples })`; `Header` gains `view` / `onViewChange`; `App` gains a `view` state that swaps the body.

- [ ] **Step 1: Add recharts**

Run (from `src/web/frontend/`):

```bash
npm install recharts@^3.9.0
```

Expected: `package.json` gains `"recharts": "^3.9.0"` under `dependencies` and `package-lock.json` updates. (recharts 3.x supports React 19 per its peer deps.) If `^3.9.0` fails to install/build, bump to the latest `3.x` and note it in the report.

- [ ] **Step 2: Write the failing `MetricsView` tests**

Create `src/web/frontend/src/components/__tests__/metricsview.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { MetricsView } from "../MetricsView";
import type { MetricSample } from "../../types";

// jsdom gives recharts' ResponsiveContainer a 0x0 box (it renders nothing and
// warns). Stub it to a fixed-size div. We assert on the section headings + empty
// state we control, not on SVG geometry.
vi.mock("recharts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("recharts")>();
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div style={{ width: 400, height: 200 }}>{children}</div>
    ),
  };
});

function sample(over: Partial<MetricSample> = {}): MetricSample {
  return { ts: 1, fps: 2, me_per_min: 3, noface_per_min: 1,
           describe_per_min: 0, confidence: 0.8, ...over };
}

describe("MetricsView", () => {
  it("renders a titled chart for each series", () => {
    render(<MetricsView samples={[sample()]} />);
    expect(screen.getByText(/throughput/i)).toBeInTheDocument();
    expect(screen.getByText(/detection rate/i)).toBeInTheDocument();
    expect(screen.getByText(/confidence/i)).toBeInTheDocument();
    expect(screen.getByText(/describe activity/i)).toBeInTheDocument();
  });

  it("shows the empty state when there are no samples", () => {
    render(<MetricsView samples={[]} />);
    expect(screen.getByText(/collecting metrics/i)).toBeInTheDocument();
  });
});
```

- [ ] **Step 3: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/metricsview.test.tsx`
Expected: FAIL — `MetricsView` does not exist.

- [ ] **Step 4: Implement `MetricsView`**

Create `src/web/frontend/src/components/MetricsView.tsx`:

```tsx
import type { ReactNode } from "react";
import {
  Line, LineChart, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import type { MetricSample } from "../types";
import { fmtTime } from "../format";

function Chart({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col bg-[#1b1b1b] border border-[#303030] rounded-[6px] p-[8px] min-h-0">
      <h3 className="text-[12px] text-[#9ab] mb-[4px]">{title}</h3>
      <div className="flex-1 min-h-0">{children}</div>
    </div>
  );
}

const AXIS = { fontSize: 10, fill: "#888" } as const;

export function MetricsView({ samples }: { samples: MetricSample[] }) {
  if (samples.length === 0) {
    return (
      <div className="h-[calc(100vh-46px-32px)] flex items-center justify-center text-[#666] text-[13px]">
        collecting metrics…
      </div>
    );
  }
  const data = samples.map((s) => ({ ...s, t: fmtTime(s.ts) }));
  return (
    <div className="grid grid-cols-2 grid-rows-2 gap-[10px] p-[10px] h-[calc(100vh-46px-32px)] box-border">
      <Chart title="Throughput (fps)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="fps" stroke="#6cf" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Detection rate (/min)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="me_per_min" name="me" stroke="#6f6" dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="noface_per_min" name="no-face" stroke="#f96" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Confidence">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis domain={[0, 1]} tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="confidence" stroke="#8cd" dot={false} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Describe activity (/min)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="describe_per_min" stroke="#cc8" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
    </div>
  );
}
```

- [ ] **Step 5: Run the `MetricsView` tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/metricsview.test.tsx`
Expected: PASS (2 passed).

- [ ] **Step 6: Write the failing Header tab tests**

Create `src/web/frontend/src/components/__tests__/header.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Header } from "../Header";

describe("Header tabs", () => {
  it("marks the active view's tab selected", () => {
    render(<Header status="connected" view="live" onViewChange={() => {}} />);
    expect(screen.getByRole("tab", { name: /live/i })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: /metrics/i })).toHaveAttribute("aria-selected", "false");
  });

  it("calls onViewChange when a tab is clicked", () => {
    const onViewChange = vi.fn();
    render(<Header status="connected" view="live" onViewChange={onViewChange} />);
    screen.getByRole("tab", { name: /metrics/i }).click();
    expect(onViewChange).toHaveBeenCalledWith("metrics");
  });

  it("renders no tabs when view/onViewChange are omitted", () => {
    render(<Header status="connected" />);
    expect(screen.queryByRole("tab")).toBeNull();
  });
});
```

- [ ] **Step 7: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/header.test.tsx`
Expected: FAIL — `Header` has no tab controls.

- [ ] **Step 8: Add tabs to `Header`**

Replace `src/web/frontend/src/components/Header.tsx` with (adds `view` / `onViewChange`; the existing brand, status badge, and `children` slot are unchanged):

```tsx
import type { ReactNode } from "react";
import type { ConnStatus } from "../types";

const LABEL: Record<ConnStatus, string> = {
  connecting: "connecting…",
  connected: "connected",
  disconnected: "disconnected — retrying",
};

type View = "live" | "metrics";

export function Header({
  status,
  view,
  onViewChange,
  children,
}: {
  status: ConnStatus;
  view?: View;
  onViewChange?: (v: View) => void;
  children?: ReactNode;
}) {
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
      {view && onViewChange ? (
        <nav className="flex gap-[4px]" role="tablist">
          {(["live", "metrics"] as const).map((v) => (
            <button
              key={v}
              role="tab"
              aria-selected={view === v}
              onClick={() => onViewChange(v)}
              className={`text-xs px-[8px] py-[2px] rounded-[6px] capitalize ${
                view === v ? "bg-[#345] text-white" : "bg-[#262626] text-[#999]"
              }`}
            >
              {v}
            </button>
          ))}
        </nav>
      ) : null}
      {children ? <div className="ml-auto">{children}</div> : null}
    </header>
  );
}
```

- [ ] **Step 9: Run the Header tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/header.test.tsx`
Expected: PASS (3 passed).

- [ ] **Step 10: Wire the view toggle into `App`**

Replace `src/web/frontend/src/App.tsx` with (adds the `view` state, the `useMetricsHistory` hook, the Header tab props, and the body swap; everything else is unchanged):

```tsx
import { useState } from "react";
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { useMetricsHistory } from "./hooks/useMetricsHistory";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { ControlToggles, type ControlState } from "./components/ControlToggles";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";
import { GalleryStrip } from "./components/GalleryStrip";
import { MetricsView } from "./components/MetricsView";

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
  const [view, setView] = useState<"live" | "metrics">("live");
  const { status, events, logs, frame, detections } = useTelemetrySocket();
  const { services } = useHealth();
  const { samples } = useMetricsHistory();
  const recognizer = services.find((s) => s.name === "recognizer");
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status} view={view} onViewChange={setView}>
        <ControlToggles recognizer={recognizer} postControl={postControl} />
      </Header>
      <HealthBar services={services} />
      {view === "live" ? (
        <>
          <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px-120px)] box-border">
            <CameraPane frame={frame} latest={latest} />
            <EventsPane events={events} />
            <LogsPane logs={logs} />
          </div>
          <GalleryStrip detections={detections} />
        </>
      ) : (
        <MetricsView samples={samples} />
      )}
    </div>
  );
}
```

- [ ] **Step 11: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (the existing `App.test.tsx` still renders the title — Live is the default view, and the `useMetricsHistory` poll fails harmlessly without a real endpoint); `npm run build` type-checks and bundles recharts into `dist/`.

- [ ] **Step 12: Commit**

```bash
git add src/web/frontend/package.json src/web/frontend/package-lock.json \
        src/web/frontend/src/components/MetricsView.tsx \
        src/web/frontend/src/components/__tests__/metricsview.test.tsx \
        src/web/frontend/src/components/__tests__/header.test.tsx \
        src/web/frontend/src/components/Header.tsx \
        src/web/frontend/src/App.tsx
git commit -m "feat(web): Metrics view with recharts charts + Live/Metrics tab toggle"
```

---

## Self-Review notes

- **Spec coverage:**
  - Server-side sampler + delta rates + counter-reset + skip-on-failure + cap 720 → Task 1 (`MetricsSampler`).
  - Background task on steady cadence (lifespan) + `/metrics/history` (oldest-first, 200, empty initially) + env params → Task 1.
  - `MetricSample`/`MetricsHistory` types + `useMetricsHistory` poll hook (keep-last-on-failure, cleanup) → Task 2.
  - `MetricsView` four charts (throughput / detection rate me+no-face / confidence / describe) + empty state → Task 3.
  - `Live | Metrics` tab toggle (Header tabs + App view swap) → Task 3.
  - recharts as the single new dep, build-time only → Task 3 Step 1 + build in Step 11.
  - Acceptance 1–6 → Task 1 (sampler/endpoint), Task 2 (hook), Task 3 (view/tabs/build); both suites via each task's runs.
- **Placeholder scan:** none — every step has concrete code and exact commands.
- **Type consistency:** the `MetricSample` keys (`ts`, `fps`, `me_per_min`, `noface_per_min`, `describe_per_min`, `confidence`) match across the backend sample dict (Task 1), the `MetricSample` TS type (Task 2), and `MetricsView`'s `dataKey`s (Task 3). `MetricsHistory.samples` (Task 2) matches the endpoint's `{"samples": [...]}` (Task 1). `useMetricsHistory` returns `{ samples }` (Task 2), consumed by `App` → `MetricsView` (Task 3). The `View` union (`"live" | "metrics"`) is identical in `Header` and `App` (Task 3). Cap 720 is the collector-side `history_size` default (Task 1); the frontend does not re-cap (it renders whatever the endpoint returns).
