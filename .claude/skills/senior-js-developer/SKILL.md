---
name: senior-js-developer
description: Senior JavaScript/TypeScript expertise independent of any framework — modern language features, async correctness, module boundaries, browser APIs (WebSocket, DOM, fetch), bundling/build choices, and testing. Use for vanilla-JS or Node work, async/concurrency bugs, WebSocket/streaming clients, or deciding no-build vs bundler tradeoffs.
---

# Senior JS Developer

Framework-agnostic JavaScript/TypeScript done well: correct async, clear module boundaries, and code that survives being read six months later.

## When to use

- Vanilla-JS or Node code (the current dashboard is vanilla JS).
- Async/concurrency bugs, race conditions, unhandled rejections.
- WebSocket/streaming clients, DOM/browser-API work.
- Choosing between a no-build setup and a bundler (Vite/esbuild), or ESM vs CommonJS.

## Core practices

- **Prefer TypeScript**, or at minimum JSDoc types on public functions. Types are the cheapest documentation and the earliest bug catch.
- **ESM, small modules.** One clear responsibility per file; export a narrow surface. Files that change together live together.
- **Async correctness:**
  - Always `await` or explicitly `.catch()` a promise — never a floating promise.
  - `Promise.all` for independent work; sequential `await` only when there's a real dependency.
  - Every `async` boundary has an error path; unhandled rejections are bugs, not warnings.
- **Immutability by default.** `const`; copy-on-write for objects/arrays you pass around. Mutation is local and deliberate.
- **Guard the network boundary.** Data from `fetch`/WebSocket is untrusted `unknown` until validated/narrowed — never assume shape.
- **No dead abstractions.** YAGNI. Don't add a framework, state lib, or build step until the pain is real.

## Browser & streaming

- **WebSocket lifecycle:** handle `open`/`message`/`close`/`error`; reconnect with capped exponential backoff; clean up listeners on teardown. A silent dead socket is the classic dashboard bug.
- **Backpressure:** high-frequency messages must not thrash the DOM — batch with `requestAnimationFrame` or a throttle, and bound any in-memory buffer.
- **DOM:** build nodes, don't string-concatenate HTML with untrusted data (XSS). Use `textContent` over `innerHTML` for dynamic values.

## Build & tooling

- Default to **no build** for something tiny; reach for **Vite** when you want JSX/TS, HMR, and a real dependency tree. State the tradeoff explicitly rather than defaulting to a toolchain.
- Pin versions; keep the dependency count low (matches this repo's philosophy).

## Testing

- **Vitest** (or node:test) with fast, isolated unit tests. Fake timers for backoff/throttle logic; fake the transport for socket code.
- Test the contract (inputs → outputs / observable effects), not internals.

## Red flags

- A floating promise or an `async` function whose rejection nobody handles.
- `innerHTML` with values that came off the network.
- A WebSocket with no reconnect and no cleanup.
- An unbounded array that accumulates every message forever.
- Adding a bundler or dependency "to be safe" with no concrete need.
