# Dashboard Phase 2 — Health Panels + Filter/Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add live per-service health panels and client-side filter/search to the React dashboard, with the only backend change being a best-effort `/health` aggregator on the web service.

**Architecture:** A new `HealthAggregator` on the web service fans out (concurrently, with per-call timeouts) to recognizer/vlm and always returns 200; a React `useHealth` hook polls `/health` every 3s and a `HealthBar` renders it under the header. Filter/search is pure client-side: `filters.ts` functions applied inside `LogsPane`/`EventsPane` from local state. Recognizer and vlm services are untouched.

**Tech Stack:** FastAPI + `httpx.AsyncClient` (already a web dependency); React 19 + TypeScript; Vitest + React Testing Library.

## Global Constraints

- **Only the web service and the frontend change.** Recognizer and vlm services are untouched; no new WS message types (health rides its own `/health` poll).
- **`/health` is best-effort:** always returns HTTP 200, even when every downstream is down. Each downstream call is bounded by a **2s timeout**; recognizer and vlm are fetched **concurrently**.
- **Health payload shape (exact):** `{"ts": <float>, "services": [ {name, up, ...} ]}` where recognizer adds `ready`/`frames_processed`/`me_detections`, vlm adds `model_ready`, web adds `clients`; a down service is `{"name": <n>, "up": false}` only.
- **Filter/search is client-side only** — no backend calls, operating on already-streamed logs/events; the `useTelemetrySocket` hook and its caps (200/500) are unchanged.
- **Health bar goes under the header** (not a 4th pane). Poll interval **3000ms**. The grid height becomes `calc(100vh-46px-32px)` (header 46px + bar 32px).
- **Hooks resolve their default fetcher/socket INSIDE the effect** (never as a default parameter) so the effect dependency array stays stable and does not re-run per render.
- **No new dependencies** (backend uses existing `httpx`; frontend uses existing React Testing Library `fireEvent`).
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` from `src/web/frontend/`.

---

### Task 1: Backend `/health` aggregator (web service)

**Files:**
- Create: `src/web/health.py`
- Modify: `src/web/app.py` (add `ConnectionManager.count()`, read env, construct aggregator, add `GET /health`)
- Modify: `compose/docker-compose.yml` (add `RECOGNIZER_URL`/`VLM_URL` to the `web` service)
- Test: `tests/test_health.py` (new), `tests/test_web_app.py` (add one `/health` test)

**Interfaces:**
- Produces: `HealthAggregator(recognizer_url: str, vlm_url: str, client=None)` with `async def gather(client_count: int) -> dict`. `create_app` gains `aggregator: Optional[HealthAggregator] = None` (defaults to one built from `RECOGNIZER_URL`/`VLM_URL` env). `ConnectionManager.count() -> int`.

- [ ] **Step 1: Write the failing aggregator tests**

Create `tests/test_health.py`:

```python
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
        "/metrics": {"frames_processed": 5, "me_detections": 2},
        "/healthz": {"model_ready": True},
    })
    report = asyncio.run(agg.gather(3))
    svc = {s["name"]: s for s in report["services"]}
    assert svc["recognizer"] == {"name": "recognizer", "up": True, "ready": True,
                                 "frames_processed": 5, "me_detections": 2}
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py -q`
Expected: FAIL — `web.health` does not exist (ImportError).

- [ ] **Step 3: Implement the aggregator**

Create `src/web/health.py`:

```python
"""Best-effort health aggregation for the dashboard.

Fans out to the recognizer and vlm services and combines their health into one
payload. Every downstream call is bounded by a timeout and wrapped so a slow or
dead service degrades to ``up: false`` — the aggregate never raises and the
/health endpoint always returns 200.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

import httpx

_TIMEOUT = 2.0


class HealthAggregator:
    def __init__(self, recognizer_url: str, vlm_url: str,
                 client: Optional[Any] = None):
        self.recognizer_url = recognizer_url.rstrip("/")
        self.vlm_url = vlm_url.rstrip("/")
        self._client = client  # injected for tests; else one is created per gather

    async def gather(self, client_count: int) -> dict:
        recognizer, vlm = await asyncio.gather(self._recognizer(), self._vlm())
        web = {"name": "web", "up": True, "clients": client_count}
        return {"ts": time.time(), "services": [recognizer, vlm, web]}

    async def _get_json(self, url: str) -> Any:
        if self._client is not None:
            resp = await self._client.get(url, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def _recognizer(self) -> dict:
        try:
            status = await self._get_json(f"{self.recognizer_url}/status")
            metrics = await self._get_json(f"{self.recognizer_url}/metrics")
            return {
                "name": "recognizer",
                "up": True,
                "ready": bool(status.get("ready", False)),
                "frames_processed": metrics.get("frames_processed", 0),
                "me_detections": metrics.get("me_detections", 0),
            }
        except Exception:
            return {"name": "recognizer", "up": False}

    async def _vlm(self) -> dict:
        try:
            health = await self._get_json(f"{self.vlm_url}/healthz")
            return {
                "name": "vlm",
                "up": True,
                "model_ready": bool(health.get("model_ready", False)),
            }
        except Exception:
            return {"name": "vlm", "up": False}
```

- [ ] **Step 4: Run aggregator tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Wire `/health` into the web app**

Edit `src/web/app.py`. Add imports near the top (after the existing imports):

```python
import os

from web.health import HealthAggregator
```

Add a `count` method to `ConnectionManager` (inside the class, after `disconnect`):

```python
    def count(self) -> int:
        return len(self._sockets)
```

Change the `create_app` signature and add the aggregator + route. Replace the signature line and add the aggregator construction right after `app.state.manager = manager`:

```python
def create_app(collector: Optional[Collector] = None,
               frontend_dist: Optional[Path] = None,
               aggregator: Optional[HealthAggregator] = None) -> FastAPI:
    collector = collector or Collector()
    manager = ConnectionManager()
    app = FastAPI(title="recognize-me web")
    app.state.collector = collector
    app.state.manager = manager
    if aggregator is None:
        aggregator = HealthAggregator(
            os.getenv("RECOGNIZER_URL", "http://localhost:8950"),
            os.getenv("VLM_URL", "http://localhost:8951"),
        )
    app.state.aggregator = aggregator
```

Add the `/health` route alongside the other routes (e.g. right after the `/healthz` route), BEFORE `_mount_frontend(...)` is called:

```python
    @app.get("/health")
    async def health() -> dict:
        return await aggregator.gather(manager.count())
```

- [ ] **Step 6: Add the `/health` endpoint test**

Add to `tests/test_web_app.py` (keep the existing `_NO_DIST`/`_client` helpers):

```python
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
```

- [ ] **Step 7: Add env to the compose `web` service**

In `compose/docker-compose.yml`, under the `web:` service's `environment:` list (which currently has `WEB_PORT=8960`), add:

```yaml
      - RECOGNIZER_URL=${RECOGNIZER_URL:-http://localhost:8950}
      - VLM_URL=${VLM_URL:-http://localhost:8951}
```

- [ ] **Step 8: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS (all prior tests + `test_health.py` (3) + the new `/health` test), no regressions.

- [ ] **Step 9: Commit**

```bash
git add src/web/health.py src/web/app.py compose/docker-compose.yml \
        tests/test_health.py tests/test_web_app.py
git commit -m "feat(web): best-effort /health aggregator for per-service dashboard status"
```

---

### Task 2: Frontend health bar (`useHealth` + `HealthBar` + App wiring)

**Files:**
- Create: `src/web/frontend/src/health.ts`, `.../src/hooks/useHealth.ts`, `.../src/components/HealthBar.tsx`
- Modify: `src/web/frontend/src/App.tsx`, `src/web/frontend/src/test/setup.ts`
- Test: `.../src/hooks/__tests__/useHealth.test.ts`, `.../src/components/__tests__/healthbar.test.tsx`

**Interfaces:**
- Consumes: nothing from earlier frontend tasks except the App shell.
- Produces: `ServiceHealth`/`HealthReport` types (`health.ts`); `useHealth(fetcher?) -> { services: ServiceHealth[]; ok: boolean }`; `HealthBar({ services })`.

- [ ] **Step 1: Create the health types**

`src/web/frontend/src/health.ts`:

```ts
export interface ServiceHealth {
  name: string;
  up: boolean;
  ready?: boolean;
  model_ready?: boolean;
  frames_processed?: number;
  me_detections?: number;
  clients?: number;
}

export interface HealthReport {
  ts: number;
  services: ServiceHealth[];
}
```

- [ ] **Step 2: Write the failing `useHealth` tests**

`src/web/frontend/src/hooks/__tests__/useHealth.test.ts`:

```ts
import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useHealth } from "../useHealth";

function jsonResponse(data: unknown): Response {
  return { json: async () => data } as unknown as Response;
}

afterEach(() => {
  vi.useRealTimers();
});

describe("useHealth", () => {
  it("populates services on a successful poll", async () => {
    const fetcher = vi.fn(async () =>
      jsonResponse({ ts: 1, services: [{ name: "web", up: true, clients: 2 }] }));
    const { result } = renderHook(() => useHealth(fetcher));
    await waitFor(() => expect(result.current.ok).toBe(true));
    expect(result.current.services).toEqual([{ name: "web", up: true, clients: 2 }]);
  });

  it("sets ok=false when the fetch rejects, without throwing", async () => {
    const fetcher = vi.fn(async () => {
      throw new Error("network");
    });
    const { result } = renderHook(() => useHealth(fetcher));
    await waitFor(() => expect(result.current.ok).toBe(false));
    expect(result.current.services).toEqual([]);
  });

  it("stops polling after unmount", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn(async () => jsonResponse({ ts: 1, services: [] }));
    const { unmount } = renderHook(() => useHealth(fetcher));
    expect(fetcher).toHaveBeenCalledTimes(1); // initial poll fires synchronously
    unmount();
    await vi.advanceTimersByTimeAsync(9000);
    expect(fetcher).toHaveBeenCalledTimes(1); // interval cleared on unmount
  });
});
```

- [ ] **Step 3: Run tests to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useHealth.test.ts`
Expected: FAIL — `useHealth` does not exist.

- [ ] **Step 4: Implement `useHealth`**

`src/web/frontend/src/hooks/useHealth.ts`:

```ts
import { useEffect, useState } from "react";
import type { HealthReport, ServiceHealth } from "../health";

const POLL_MS = 3000;

export type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;

export interface HealthState {
  services: ServiceHealth[];
  ok: boolean;
}

export function useHealth(fetcher?: Fetcher): HealthState {
  const [services, setServices] = useState<ServiceHealth[]>([]);
  const [ok, setOk] = useState(false);

  useEffect(() => {
    // Resolve the default INSIDE the effect so the dependency array stays stable
    // (a default parameter would be a new identity each render).
    const doFetch = fetcher ?? ((url: string, init?: RequestInit) => fetch(url, init));
    let disposed = false;
    const controller = new AbortController();

    const poll = async () => {
      try {
        const resp = await doFetch("/health", { signal: controller.signal });
        const report = (await resp.json()) as HealthReport;
        if (disposed) return;
        setServices(report.services ?? []);
        setOk(true);
      } catch {
        if (disposed) return;
        setOk(false);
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

  return { services, ok };
}
```

- [ ] **Step 5: Run `useHealth` tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/hooks/__tests__/useHealth.test.ts`
Expected: PASS (3 passed).

- [ ] **Step 6: Write the failing `HealthBar` tests**

`src/web/frontend/src/components/__tests__/healthbar.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { HealthBar } from "../HealthBar";

describe("HealthBar", () => {
  it("renders an up service with its signals", () => {
    render(<HealthBar services={[{ name: "recognizer", up: true, ready: true,
      frames_processed: 5, me_detections: 2 }]} />);
    expect(screen.getByText("recognizer")).toBeInTheDocument();
    expect(screen.getByLabelText("up")).toBeInTheDocument();
    expect(screen.getByText(/5f/)).toBeInTheDocument();
  });

  it("renders a down service", () => {
    render(<HealthBar services={[{ name: "vlm", up: false }]} />);
    expect(screen.getByLabelText("down")).toBeInTheDocument();
    expect(screen.getByText("down")).toBeInTheDocument();
  });

  it("shows a waiting state when there are no services yet", () => {
    render(<HealthBar services={[]} />);
    expect(screen.getByText(/waiting/)).toBeInTheDocument();
  });
});
```

- [ ] **Step 7: Run tests to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/healthbar.test.tsx`
Expected: FAIL — `HealthBar` does not exist.

- [ ] **Step 8: Implement `HealthBar`**

`src/web/frontend/src/components/HealthBar.tsx`:

```tsx
import type { ServiceHealth } from "../health";

function signals(s: ServiceHealth): string {
  if (!s.up) return "down";
  switch (s.name) {
    case "recognizer":
      return `${s.ready ? "ready" : "starting"} · ${s.frames_processed ?? 0}f · ${s.me_detections ?? 0} me`;
    case "vlm":
      return s.model_ready ? "model ready" : "loading";
    case "web": {
      const n = s.clients ?? 0;
      return `${n} client${n === 1 ? "" : "s"}`;
    }
    default:
      return "up";
  }
}

export function HealthBar({ services }: { services: ServiceHealth[] }) {
  return (
    <div className="flex items-center gap-4 px-[14px] h-[32px] box-border bg-[#181818] border-b border-[#2a2a2a] text-[12px] overflow-x-auto">
      {services.length === 0 ? (
        <span className="text-[#888]">health: waiting…</span>
      ) : (
        services.map((s) => (
          <span key={s.name} className="flex items-center gap-[6px] whitespace-nowrap">
            <span
              aria-label={s.up ? "up" : "down"}
              className={`inline-block w-[8px] h-[8px] rounded-full ${s.up ? "bg-[#5c5]" : "bg-[#c55]"}`}
            />
            <span className="text-[#bbb]">{s.name}</span>
            <span className="text-[#777]">{signals(s)}</span>
          </span>
        ))
      )}
    </div>
  );
}
```

- [ ] **Step 9: Wire the health bar into `App` and stub fetch in tests**

Replace `src/web/frontend/src/App.tsx` with:

```tsx
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";

export default function App() {
  const { status, events, logs, frame } = useTelemetrySocket();
  const { services } = useHealth();
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status} />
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

Append to `src/web/frontend/src/test/setup.ts` (so the App smoke test — which now renders `useHealth` using the default `fetch` — is deterministic and never hits the network):

```ts
// useHealth's default path calls fetch("/health"); stub it so tests never hit
// the network (individual useHealth tests inject their own fetcher instead).
(globalThis as unknown as { fetch: unknown }).fetch = () =>
  Promise.reject(new Error("no network in tests"));
```

- [ ] **Step 10: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (App smoke + hooks + panes + useHealth + healthbar); `npm run build` type-checks and writes `dist/`.

- [ ] **Step 11: Commit**

```bash
git add src/web/frontend/src/health.ts src/web/frontend/src/hooks/useHealth.ts \
        src/web/frontend/src/hooks/__tests__/useHealth.test.ts \
        src/web/frontend/src/components/HealthBar.tsx \
        src/web/frontend/src/components/__tests__/healthbar.test.tsx \
        src/web/frontend/src/App.tsx src/web/frontend/src/test/setup.ts
git commit -m "feat(web): health bar polling /health with per-service status"
```

---

### Task 3: Filter/search (pure `filters.ts` + LogsPane/EventsPane controls)

**Files:**
- Create: `src/web/frontend/src/filters.ts`, `.../src/components/controlStyles.ts`
- Modify: `src/web/frontend/src/components/Pane.tsx` (add optional `controls` slot), `.../LogsPane.tsx`, `.../EventsPane.tsx`
- Test: `.../src/__tests__/filters.test.ts`, `.../src/components/__tests__/filtering.test.tsx`

**Interfaces:**
- Consumes: `LogItem`/`Prediction` from `../types`.
- Produces: `filterLogs(logs, {level, source, query})`, `filterEvents(events, outcome)`, `outcomeOf(ev)`, and the `LogFilter`/`LevelFilter`/`SourceFilter`/`Outcome` types (`filters.ts`); `Pane` gains an optional `controls?: ReactNode` prop.

- [ ] **Step 1: Write the failing filter tests**

`src/web/frontend/src/__tests__/filters.test.ts`:

```ts
import { describe, expect, it } from "vitest";
import { filterEvents, filterLogs, outcomeOf } from "../filters";
import type { LogItem, Prediction } from "../types";

function log(over: Partial<LogItem> = {}): LogItem {
  return { type: "log", ts: 1, source: "recognizer", level: "INFO", message: "hello", ...over };
}
function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over };
}

describe("filterLogs", () => {
  const logs = [
    log({ level: "INFO", source: "recognizer", message: "camera opened" }),
    log({ level: "ERROR", source: "vlm", message: "boom" }),
    log({ level: "WARNING", source: "web", message: "slow request" }),
  ];
  it("passes all with defaults", () => {
    expect(filterLogs(logs, { level: "all", source: "all", query: "" })).toHaveLength(3);
  });
  it("filters by level", () => {
    expect(filterLogs(logs, { level: "ERROR", source: "all", query: "" })).toEqual([logs[1]]);
  });
  it("filters by source", () => {
    expect(filterLogs(logs, { level: "all", source: "web", query: "" })).toEqual([logs[2]]);
  });
  it("filters by case-insensitive substring query", () => {
    expect(filterLogs(logs, { level: "all", source: "all", query: "CAMERA" })).toEqual([logs[0]]);
  });
  it("combines filters with AND", () => {
    expect(filterLogs(logs, { level: "ERROR", source: "recognizer", query: "" })).toEqual([]);
  });
});

describe("filterEvents / outcomeOf", () => {
  it("maps each outcome", () => {
    expect(outcomeOf(ev({ has_face: false, is_me: false }))).toBe("no-face");
    expect(outcomeOf(ev({ is_me: false }))).toBe("not-me");
    expect(outcomeOf(ev({ is_me: true }))).toBe("me");
  });
  it("filters by outcome", () => {
    const events = [ev({ is_me: true }), ev({ is_me: false }),
                    ev({ has_face: false, is_me: false })];
    expect(filterEvents(events, "me")).toHaveLength(1);
    expect(filterEvents(events, "no-face")).toHaveLength(1);
    expect(filterEvents(events, "all")).toHaveLength(3);
  });
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/__tests__/filters.test.ts`
Expected: FAIL — `../filters` does not exist.

- [ ] **Step 3: Implement `filters.ts`**

`src/web/frontend/src/filters.ts`:

```ts
import type { LogItem, Prediction } from "./types";

export type LevelFilter = "all" | "INFO" | "WARNING" | "ERROR";
export type SourceFilter = "all" | "recognizer" | "vlm" | "web";
export type Outcome = "all" | "me" | "not-me" | "no-face";

export interface LogFilter {
  level: LevelFilter;
  source: SourceFilter;
  query: string;
}

export function filterLogs(logs: LogItem[], f: LogFilter): LogItem[] {
  const q = f.query.trim().toLowerCase();
  return logs.filter((l) => {
    if (f.level !== "all" && l.level !== f.level) return false;
    if (f.source !== "all" && l.source !== f.source) return false;
    if (q && !(l.message ?? "").toLowerCase().includes(q)) return false;
    return true;
  });
}

export function outcomeOf(ev: Prediction): Exclude<Outcome, "all"> {
  if (!ev.has_face) return "no-face";
  return ev.is_me ? "me" : "not-me";
}

export function filterEvents(events: Prediction[], outcome: Outcome): Prediction[] {
  if (outcome === "all") return events;
  return events.filter((ev) => outcomeOf(ev) === outcome);
}
```

- [ ] **Step 4: Run filter tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/__tests__/filters.test.ts`
Expected: PASS (7 passed).

- [ ] **Step 5: Add a shared control style and a `controls` slot on `Pane`**

`src/web/frontend/src/components/controlStyles.ts`:

```ts
// Shared styling for the small filter controls in the pane headers.
export const CONTROL_CLASS =
  "bg-[#222] text-[#ccc] border border-[#333] rounded px-1 py-[1px] text-[11px]";
```

Replace `src/web/frontend/src/components/Pane.tsx` with (adds an optional `controls` region between the title and the scrollable body):

```tsx
import type { ReactNode, Ref } from "react";

export function Pane({
  title,
  children,
  bodyRef,
  controls,
}: {
  title: string;
  children: ReactNode;
  bodyRef?: Ref<HTMLDivElement>;
  controls?: ReactNode;
}) {
  return (
    <div className="bg-[#1b1b1b] border border-[#303030] rounded-[8px] flex flex-col overflow-hidden">
      <h2 className="text-xs uppercase tracking-[.05em] m-0 px-[10px] py-[8px] text-[#999] border-b border-[#2a2a2a]">
        {title}
      </h2>
      {controls ? (
        <div className="px-[10px] py-[6px] border-b border-[#2a2a2a]">{controls}</div>
      ) : null}
      <div ref={bodyRef} className="overflow-auto px-[10px] py-[8px] text-[13px]">
        {children}
      </div>
    </div>
  );
}
```

- [ ] **Step 6: Write the failing pane-filtering tests**

`src/web/frontend/src/components/__tests__/filtering.test.tsx`:

```tsx
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LogsPane } from "../LogsPane";
import { EventsPane } from "../EventsPane";
import type { LogItem, Prediction } from "../../types";

function log(over: Partial<LogItem> = {}): LogItem {
  return { type: "log", ts: 1, source: "recognizer", level: "INFO", message: "hello", ...over };
}
function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over };
}

describe("LogsPane filtering", () => {
  it("filters logs by level", () => {
    render(<LogsPane logs={[log({ level: "INFO", message: "aaa" }),
                            log({ level: "ERROR", message: "bbb" })]} />);
    expect(screen.getByText(/aaa/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("level"), { target: { value: "ERROR" } });
    expect(screen.queryByText(/aaa/)).not.toBeInTheDocument();
    expect(screen.getByText(/bbb/)).toBeInTheDocument();
  });

  it("filters logs by search text", () => {
    render(<LogsPane logs={[log({ message: "camera opened" }),
                            log({ message: "model loaded" })]} />);
    fireEvent.change(screen.getByLabelText("search"), { target: { value: "camera" } });
    expect(screen.getByText(/camera opened/)).toBeInTheDocument();
    expect(screen.queryByText(/model loaded/)).not.toBeInTheDocument();
  });
});

describe("EventsPane filtering", () => {
  it("filters events by outcome", () => {
    render(<EventsPane events={[ev({ is_me: true }), ev({ is_me: false })]} />);
    expect(screen.getByText(/· ME /)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("outcome"), { target: { value: "not-me" } });
    expect(screen.queryByText(/· ME /)).not.toBeInTheDocument();
    expect(screen.getByText(/not me/)).toBeInTheDocument();
  });
});
```

- [ ] **Step 7: Run tests to verify they fail**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/filtering.test.tsx`
Expected: FAIL — LogsPane/EventsPane have no filter controls yet (`getByLabelText("level")` etc. not found).

- [ ] **Step 8: Add controls to `LogsPane`**

Replace `src/web/frontend/src/components/LogsPane.tsx` with:

```tsx
import { useEffect, useMemo, useRef, useState } from "react";
import type { LogItem } from "../types";
import { fmtTime } from "../format";
import { filterLogs, type LevelFilter, type SourceFilter } from "../filters";
import { CONTROL_CLASS } from "./controlStyles";
import { Pane } from "./Pane";

const SRC_CLASS: Record<string, string> = {
  recognizer: "text-[#9cf]",
  vlm: "text-[#fc9]",
  web: "text-[#9f9]",
};
const LVL_CLASS: Record<string, string> = {
  WARNING: "text-[#fd7]",
  ERROR: "text-[#f88]",
};

export function LogsPane({ logs }: { logs: LogItem[] }) {
  const [level, setLevel] = useState<LevelFilter>("all");
  const [source, setSource] = useState<SourceFilter>("all");
  const [query, setQuery] = useState("");
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const shown = useMemo(
    () => filterLogs(logs, { level, source, query }),
    [logs, level, source, query],
  );
  useEffect(() => {
    const el = bodyRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [shown]);
  return (
    <Pane
      title="Logs (recognizer · vlm · web)"
      bodyRef={bodyRef}
      controls={
        <div className="flex gap-[6px] items-center">
          <select aria-label="level" className={CONTROL_CLASS} value={level}
                  onChange={(e) => setLevel(e.target.value as LevelFilter)}>
            <option value="all">level</option>
            <option value="INFO">INFO</option>
            <option value="WARNING">WARNING</option>
            <option value="ERROR">ERROR</option>
          </select>
          <select aria-label="source" className={CONTROL_CLASS} value={source}
                  onChange={(e) => setSource(e.target.value as SourceFilter)}>
            <option value="all">source</option>
            <option value="recognizer">recognizer</option>
            <option value="vlm">vlm</option>
            <option value="web">web</option>
          </select>
          <input aria-label="search" className={`${CONTROL_CLASS} flex-1`} placeholder="search…"
                 value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
      }
    >
      {shown.map((l, i) => (
        <div
          key={`${l.ts}-${i}`}
          className={`font-mono text-[12px] whitespace-pre-wrap py-[1px] ${SRC_CLASS[l.source] ?? ""} ${LVL_CLASS[l.level] ?? ""}`}
        >
          {fmtTime(l.ts)} [{l.source || "?"}] {l.message || ""}
        </div>
      ))}
    </Pane>
  );
}
```

- [ ] **Step 9: Add the outcome control to `EventsPane`**

Replace `src/web/frontend/src/components/EventsPane.tsx` with:

```tsx
import { useMemo, useState } from "react";
import type { Prediction } from "../types";
import { fmtTime } from "../format";
import { filterEvents, type Outcome } from "../filters";
import { CONTROL_CLASS } from "./controlStyles";
import { Pane } from "./Pane";

function who(ev: Prediction): string {
  return ev.has_face ? (ev.is_me ? "ME" : "not me") : "no face";
}

export function EventsPane({ events }: { events: Prediction[] }) {
  const [outcome, setOutcome] = useState<Outcome>("all");
  const shown = useMemo(() => filterEvents(events, outcome), [events, outcome]);
  return (
    <Pane
      title="Recognition feed"
      controls={
        <select aria-label="outcome" className={CONTROL_CLASS} value={outcome}
                onChange={(e) => setOutcome(e.target.value as Outcome)}>
          <option value="all">all</option>
          <option value="me">me</option>
          <option value="not-me">not me</option>
          <option value="no-face">no face</option>
        </select>
      }
    >
      {shown.map((ev, i) => (
        <div key={`${ev.ts}-${i}`} className="py-[4px] border-b border-[#262626]">
          <span>
            {fmtTime(ev.ts)} · {who(ev)} ({(ev.confidence ?? 0).toFixed(2)})
          </span>
          {ev.description ? (
            <div className="text-[#8cd] italic">{ev.description}</div>
          ) : null}
        </div>
      ))}
    </Pane>
  );
}
```

- [ ] **Step 10: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (including the Phase 1 `panes.test.tsx`, which still holds since the filter controls default to "all" and the asserted rows remain visible); `npm run build` type-checks and writes `dist/`.

- [ ] **Step 11: Commit**

```bash
git add src/web/frontend/src/filters.ts src/web/frontend/src/__tests__/filters.test.ts \
        src/web/frontend/src/components/controlStyles.ts \
        src/web/frontend/src/components/Pane.tsx \
        src/web/frontend/src/components/LogsPane.tsx \
        src/web/frontend/src/components/EventsPane.tsx \
        src/web/frontend/src/components/__tests__/filtering.test.tsx
git commit -m "feat(web): client-side filter/search for logs and events"
```

---

## Self-Review notes

- **Spec coverage:**
  - `/health` aggregator, best-effort/200, 2s timeout, concurrent fan-out, exact payload → Task 1 (`health.py` + tests).
  - Env-driven service URLs + compose wiring + `ConnectionManager.count()` → Task 1.
  - `useHealth` poll/failure/cleanup + `HealthBar` under header + grid-height adjust → Task 2.
  - `filters.ts` (level/source/text + outcome) + Logs/Events controls → Task 3.
  - Recognizer/vlm untouched, no new WS types, caps unchanged → enforced by scoping (only web + frontend files touched).
  - Acceptance 1–6 → Task 1 (`/health` 200 even down), Task 2 (live bar, waiting/up/down), Task 3 (instant client-side filtering), both suites via Task 1 Step 8 / Task 2 Step 10 / Task 3 Step 10.
- **Placeholder scan:** none — every step has concrete code and exact commands.
- **Type consistency:** `ServiceHealth`/`HealthReport` defined in Task 2 `health.ts` and consumed unchanged by `useHealth`/`HealthBar`; the backend payload keys (`ready`, `model_ready`, `frames_processed`, `me_detections`, `clients`) match between `health.py` (Task 1) and `ServiceHealth` (Task 2). `LevelFilter`/`SourceFilter`/`Outcome`/`LogFilter` defined in Task 3 `filters.ts` and used identically in `LogsPane`/`EventsPane`. `Pane`'s new optional `controls` prop is backward-compatible (Header/CameraPane pass nothing).
