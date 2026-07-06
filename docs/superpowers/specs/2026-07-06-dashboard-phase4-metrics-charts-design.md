# Dashboard Phase 4 — Metrics / Historical Charts — Design Spec

Design spec · 2026-07-06 · Status: approved (pending implementation plan)

## Context

Phases 1–3 migrated the dashboard to React (Vite, Tailwind v4), added per-service
health + filters, and a live detection gallery. Phase 4 — the final phase of the
four-part decomposition (foundation → frontend features → history/gallery →
**metrics/charts**) — adds **historical charts**: server-retained time-series of
pipeline metrics, shown on a dedicated **Metrics** view reachable from a
`Live | Metrics` tab toggle.

The dashboard already fills the viewport (header + health bar + 3-pane grid +
gallery = 100vh, no scroll), so the charts get their own full-height view rather
than crowding the live layout.

## Goal

Retain a bounded, server-side time-series of derived pipeline rates (throughput,
detection rate, confidence, describe activity) sampled on a steady cadence
independent of any browser, and render it as historical line charts on a separate
Metrics view that survives reloads (history lives in the web service, not the
browser).

## Non-goals

- No disk persistence — the history is an in-memory ring buffer, lost on web-service
  restart (matches the existing `Collector`).
- No per-frame raw history — only interval-derived rates + a confidence reading.
- No alerting, thresholds, or anomaly detection.
- No change to recognition, the capture loop, the recognizer service, or Phases 1–3
  behavior. The recognizer stays a pure inference service; all retention is web-side.

## Approach (chosen: A — web-side sampler + `/metrics/history` poll endpoint)

A background asyncio task in the **web** service reads the recognizer's `/metrics`
(cumulative counters) and `/status` (latest prediction) every 5s, computes
per-interval **deltas** into rates, and appends a `MetricSample` to a ring buffer
(cap 720 ≈ 1 hour). A new `GET /metrics/history` returns the buffer; the Metrics
view polls it every 5s — the same pattern as Phase 2's `useHealth`.

Rejected: (B) delivering samples over the telemetry `/ws` (snapshot + push) — every
browser connect would download up to 720 samples even without opening the Metrics
tab, and it entangles chart data with the live-telemetry socket; (C) recognizer-side
retention — cleanest deltas (local counters, no network hop) but adds a background
thread + endpoint to the inference service and a proxy route to the web service,
more moving parts across two services.

## Data model — `MetricSample`

```
MetricSample = {
  "ts": float,                # sample wall-clock time (seconds)
  "fps": float,               # Δframes_processed / interval_seconds
  "me_per_min": float,        # Δme_detections / interval_seconds * 60
  "noface_per_min": float,    # Δno_face_frames / interval_seconds * 60
  "describe_per_min": float,  # Δdescribe_count / interval_seconds * 60
  "confidence": float | null  # latest prediction confidence from /status; null if not ready
}
```

Rates are deltas between consecutive cumulative reads, not raw counters — that is
what makes them chartable over time. `interval_seconds` is the wall-clock gap
between the current and previous successful sample (nominally 5s).

## Backend — `MetricsSampler` (web service)

A class holding the httpx client, recognizer URL, the previous cumulative snapshot
(`frames_processed`, `me_detections`, `no_face_frames`, `describe_count` + the
previous timestamp), and a `deque(maxlen=history_size)`.

`async tick(now)` logic:

- Fetch recognizer `/metrics` + `/status`.
- **First successful read:** no previous snapshot → store baseline (counters + ts),
  append **no** sample.
- **Normal:** `interval = now - prev_ts`; for each counter `rate = (cur - prev) /
  interval` (× 60 for the per-minute series); read `confidence` from `/status`
  (`null` when `ready` is false); append the `MetricSample`; update baseline.
- **Counter reset** (recognizer restarted → any tracked counter `cur < prev`): treat
  that interval's delta as **0** for the decreased counter(s) and re-baseline, so
  charts never spike negative.
- **Fetch failure** (recognizer unreachable / bad response): **skip** the tick — no
  sample appended, baseline unchanged — so a transient outage leaves a gap rather
  than injecting fake zeros. The task logs and continues; it never dies.

A background task started in the web app's lifespan calls `tick` every
`interval` seconds and is cancelled on shutdown.

`GET /metrics/history` → `{"samples": [MetricSample, ...]}`, oldest-first, always
HTTP 200, empty list until the first delta exists.

Params (web-service env, with defaults): `METRICS_SAMPLE_INTERVAL=5.0`,
`METRICS_HISTORY_SIZE=720`.

## Frontend

- `types.ts`: `MetricSample` (shape above) and `MetricsHistory { samples:
  MetricSample[] }`.
- `hooks/useMetricsHistory.ts`: polls `GET /metrics/history` every 5s (mirrors
  `useHealth` — interval + cleanup on unmount + keep-last-on-failure), returns
  `{ samples: MetricSample[] }`.
- `App.tsx`: a `view` state (`"live" | "metrics"`, default `"live"`); renders the
  existing live layout (Header + HealthBar + grid + GalleryStrip) for `"live"` and
  `<MetricsView>` for `"metrics"`. The header, health bar, and live telemetry socket
  stay mounted; only the body below the header swaps.
- `components/Header.tsx`: gains a **Live | Metrics** tab control (two buttons
  reflecting the active `view`, calling an `onViewChange` callback). Placed so it
  does not disturb the existing connection badge / control toggles slot.
- `components/MetricsView.tsx`: four recharts `LineChart`s inside
  `ResponsiveContainer` — (1) throughput: `fps`; (2) detection rate: `me_per_min`
  and `noface_per_min` as two lines; (3) confidence trend: `confidence`; (4) describe
  activity: `describe_per_min`. X-axis = `ts` (formatted via `fmtTime`). A muted
  "collecting metrics…" empty state when `samples` is empty.
- `package.json`: add `recharts`. It is compiled into `dist/` by the existing
  multi-stage Docker build (node build stage → python runtime); no Node at runtime.

## Error handling

- Sampler: per-tick fetch/parse errors are swallowed (skip the tick, keep baseline);
  the background task is wrapped so an unexpected error is logged and the loop
  continues rather than the task dying silently.
- Endpoint: `/metrics/history` is always 200 (empty list is valid).
- Frontend: a failed poll keeps the last `samples` and does not crash — same posture
  as `useHealth`.

## Testing

**Backend (pytest):**
- `MetricsSampler.tick`: two successive cumulative snapshots + a fake clock → correct
  `fps` / `*_per_min` / `confidence`; first tick appends nothing (baseline only);
  a counter-reset read → that interval zeroed, no negative rate; a fetch failure →
  no sample appended and baseline unchanged; the buffer caps at `maxlen`.
- `GET /metrics/history`: returns samples oldest-first, HTTP 200, empty list before
  the first delta. Injected fake fetch (no real recognizer) + fake clock.

**Frontend (Vitest + RTL):**
- `useMetricsHistory`: polls the endpoint (fake `fetch`) and returns `samples`; a
  failed fetch keeps the previous samples.
- `MetricsView`: renders a chart per series given samples and the empty state for
  `[]`.
- Tab toggle: clicking Metrics switches the body to `MetricsView`; clicking Live
  switches back.
- **Known test risk:** recharts `ResponsiveContainer` measures 0×0 under jsdom and
  renders nothing. Mitigation: in tests, render charts with an explicit
  width/height (or mock `ResponsiveContainer` to a fixed-size div) so assertions
  target series/labels/roles, not pixel layout. Pinned in the plan.

## Acceptance criteria

1. The web service samples recognizer metrics every ~5s into a bounded (cap 720)
   in-memory time-series, on a steady cadence independent of any connected browser.
2. `GET /metrics/history` returns the retained samples (oldest-first, always 200);
   the history survives a browser reload (it lives in the web service).
3. A `Live | Metrics` tab toggles between the existing live dashboard and a
   full-height Metrics view of four charts (throughput, detection rate, confidence,
   describe activity); the empty state shows "collecting metrics…".
4. A recognizer restart (counter reset) does not produce negative spikes; a transient
   recognizer outage leaves a gap, not fake zeros.
5. Recognition, the capture loop, and Phases 1–3 behavior are unchanged.
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Risks / open questions

- **recharts bundle size:** adds ~hundreds of KB to the Vite bundle. Accepted — it is
  build-time only (no runtime Node), and the dashboard is an internal tool.
- **jsdom + ResponsiveContainer:** see the testing note; mitigated by explicit
  test dimensions / mock.
- **Counter-reset detection is per-counter:** a reset is inferred from `cur < prev`.
  Genuine monotonic counters make false resets impossible; the only effect of a
  missed/extra reset is one zeroed interval. Accepted.
- **Sampler vs. browser cadence:** retention is driven by the server-side 5s task,
  so history accrues even with no dashboard open; the poll only reads it. Intended.
- None blocking.
