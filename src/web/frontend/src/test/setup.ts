import "@testing-library/jest-dom/vitest";
import { afterEach } from "vitest";
import { cleanup } from "@testing-library/react";

// Vitest globals are off (tests import describe/it/expect explicitly), so
// Testing Library's automatic afterEach(cleanup) never self-registers.
// Without this, DOM from one test leaks into the next in the same file.
afterEach(() => {
  cleanup();
});

class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  onopen: ((e?: unknown) => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  readyState = MockWebSocket.OPEN;
  constructor(public url: string) {}
  send(): void {}
  close(): void {
    this.readyState = MockWebSocket.CLOSED;
  }
}
// jsdom has no WebSocket; provide a no-op so components using the hook mount.
(globalThis as unknown as { WebSocket: unknown }).WebSocket = MockWebSocket;

// useHealth's default path calls fetch("/health"); stub it so tests never hit
// the network (individual useHealth tests inject their own fetcher instead).
(globalThis as unknown as { fetch: unknown }).fetch = () =>
  Promise.reject(new Error("no network in tests"));
