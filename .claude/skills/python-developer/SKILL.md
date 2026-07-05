---
name: python-developer
description: Senior Python engineering expertise for this project's backend — FastAPI services, type hints, dependency-injected testable design, pytest with fakes, threading/daemon loops, lazy heavy imports, and best-effort telemetry. Use when writing or reviewing Python services, designing for testability without a camera/model, or debugging concurrency and resource lifecycle.
---

# Python Developer

Write Python the way this codebase already does: typed, small, injectable, and tested with fakes so nothing needs a camera, a model download, or a network to run.

## When to use

- Building or reviewing FastAPI services (recognizer, vlm, web collector).
- Making code testable without hardware/models (inject sources, embedders, clients).
- Debugging threads, daemon loops, resource cleanup, or best-effort telemetry.

## Core practices (match existing patterns)

- **Type hints everywhere**, `from __future__ import annotations` at the top of modules. Model interfaces with `typing.Protocol` (see `FrameSource`, `Describer`) so fakes satisfy them structurally.
- **Dependency injection over globals.** `create_app(recognizer=None, frame_source=None, config=None)` — production builds the real thing from config; tests pass fakes. Never reach for a hidden singleton where an argument works.
- **Lazy heavy imports.** Import `cv2`, `torch`, `insightface`, `transformers` *inside* the function/method that needs them, not at module top — keeps the unit tests import-light and fast.
- **Config from the environment, one source.** Parse env into a typed `Config` once (`load_config`); pass it down. No scattered `os.getenv`.
- **Small modules, one responsibility.** A file that has grown to do capture + recognition + telemetry wants splitting.

## Concurrency & lifecycle

- Background work runs on **daemon threads**; the web server stays responsive. Own a `threading.Event` for stop and use `event.wait(delay)` for **interruptible** sleeps (not bare `time.sleep`) so shutdown is prompt.
- **Resource loops self-heal.** A transient failure (camera busy, connection refused) retries with backoff instead of dying permanently — see the recognizer capture loop. Release the resource before retrying.
- Every acquired resource (VideoCapture, file, socket) has a matching release, ideally in `finally` or a context manager.

## Telemetry / best-effort side channels

- Observability must **never block or break** the hot path: bounded queue + drop-on-overflow + daemon worker. A dead collector degrades to silence, not a crash. Swallow-and-log at the boundary; don't let a bad frame kill the loop.

## Testing

- **pytest**, run via `make test` (`uv run --with pytest ...`) — no camera, no model, no GPU.
- Inject fakes: `ArrayFrameSource`, a fake embedder/client, `FakeClock`, an inline executor for deterministic timing.
- Test observable behavior and contracts. Every bug fix starts with a failing test.
- Keep tests hermetic: no real network, no real filesystem beyond tmp, no sleeps that make suites slow (use fake clocks/`event.wait(0)`).

## Red flags

- A heavy import (`cv2`/`torch`) at module top level, dragged into unit tests.
- `time.sleep` in a loop that should wake on shutdown.
- A capture/serve loop that dies permanently on a transient error.
- Telemetry or logging that can raise into and kill the main path.
- A new global/singleton where an injected argument would keep it testable.
- `os.getenv` sprinkled through modules instead of a parsed `Config`.
