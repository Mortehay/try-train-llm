---
name: senior-react-developer
description: Senior React engineering expertise for building and reviewing React UIs — function components, hooks, TypeScript, real-time/WebSocket data, component decomposition, and testing. Use when building, migrating, or reviewing React frontends (e.g. the telemetry dashboard), deciding component boundaries or state strategy, or wiring live data streams into a UI.
---

# Senior React Developer

Build React UIs the way a senior engineer would: small, typed, testable components with data flow you can trace. Optimize for the reader of the code, not cleverness.

## When to use

- Building or migrating a React UI (this repo's dashboard: vanilla JS → React).
- Deciding component boundaries, state ownership, or a data-fetching/streaming strategy.
- Reviewing React code for correctness, re-render cost, or accessibility.

## Core practices

- **Function components + hooks only.** No class components. Prefer composition over inheritance or config-object components.
- **TypeScript by default.** Type props and the shapes crossing the network boundary (telemetry envelopes, WS messages). `any` is a smell; model the union.
- **One responsibility per component.** A component either fetches/derives data or renders it — split when both grow. If you can't name it in a noun phrase, it does too much.
- **State lives at the lowest common owner.** Lift only as far as needed. Reach for context/stores only when prop-drilling genuinely hurts; don't add Redux/Zustand for three values.
- **Derive, don't duplicate.** Compute from props/state during render instead of mirroring into extra state that can drift. `useMemo` only for measured cost.
- **Effects are for synchronization with the outside world**, not for reacting to renders. Every `useEffect` that opens a resource (WebSocket, timer, subscription) MUST return a cleanup that closes it. Guard against setState-after-unmount.
- **Keys are stable identity**, never array index for lists that reorder or grow (telemetry logs/events).
- **Accessibility is not optional:** semantic elements, labels, focus order, `aria-live` for streaming regions.

## Real-time data (this project)

The dashboard consumes a telemetry WebSocket (events, logs, a thumbnail frame). Senior-grade handling:

- Encapsulate the socket in one hook (e.g. `useTelemetrySocket`) that owns connect/reconnect/backoff and exposes typed state — components stay dumb.
- **Reconnect with backoff** on close/error; never leave a dead socket. Surface connection status in the UI.
- **Bound in-memory buffers** (ring buffer for logs/events) so a long-running tab can't grow unbounded — mirror the server's collector caps.
- Batch/throttle high-frequency updates so the render loop isn't starved.

## Testing

- **React Testing Library + Vitest.** Test behavior through the DOM the user sees, not implementation details or internal state.
- Test hooks via a component that uses them, or `renderHook`. Fake the socket/transport — never hit a real server in unit tests.
- Every bug fix gets a failing test first.

## Red flags — stop and reconsider

- A `useEffect` with no cleanup that opens a socket/timer/listener.
- Derived data copied into `useState` and kept in sync by hand.
- A component over ~200 lines or taking a dozen props — it wants splitting.
- Reaching for a global state library before prop-drilling actually hurts.
- Index-as-key on a list that grows or reorders.
- Untyped `message.data` from the WebSocket flowing into render.
