import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useTelemetrySocket } from "../useTelemetrySocket";

class FakeSocket {
  onopen: ((e?: unknown) => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  send(): void {}
  close(): void {
    this.closed = true;
  }
  emit(msg: unknown): void {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }
}

function setup() {
  const sockets: FakeSocket[] = [];
  const make = (): WebSocket => {
    const s = new FakeSocket();
    sockets.push(s);
    return s as unknown as WebSocket;
  };
  const view = renderHook(() => useTelemetrySocket(make));
  return { view, sockets };
}

function ev(ts: number, over: Partial<Record<string, unknown>> = {}) {
  return {
    type: "event", ts, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over,
  };
}

afterEach(() => {
  vi.useRealTimers();
});

describe("useTelemetrySocket", () => {
  it("starts in connecting and turns connected on open", () => {
    const { view, sockets } = setup();
    expect(view.result.current.status).toBe("connecting");
    act(() => sockets[0].onopen?.());
    expect(view.result.current.status).toBe("connected");
  });

  it("populates state from a snapshot, newest event first", () => {
    const { view, sockets } = setup();
    act(() => sockets[0].emit({
      type: "snapshot",
      events: [ev(1), ev(2)],
      logs: [{ type: "log", ts: 1, source: "web", level: "INFO", message: "a" }],
      frame: { type: "frame", ts: 3, source: "recognizer", jpeg_b64: "AAA" },
    }));
    expect(view.result.current.events.map((e) => e.ts)).toEqual([2, 1]);
    expect(view.result.current.logs).toHaveLength(1);
    expect(view.result.current.frame?.jpeg_b64).toBe("AAA");
  });

  it("prepends live events and caps at 200", () => {
    const { view, sockets } = setup();
    act(() => {
      for (let i = 0; i < 205; i++) sockets[0].emit(ev(i));
    });
    expect(view.result.current.events).toHaveLength(200);
    expect(view.result.current.events[0].ts).toBe(204); // newest first
  });

  it("appends live logs and caps at 500", () => {
    const { view, sockets } = setup();
    act(() => {
      for (let i = 0; i < 505; i++) {
        sockets[0].emit({ type: "log", ts: i, source: "web", level: "INFO", message: `m${i}` });
      }
    });
    const logs = view.result.current.logs;
    expect(logs).toHaveLength(500);
    expect(logs[logs.length - 1].message).toBe("m504"); // newest last
  });

  it("reconnects after close, opening a new socket", () => {
    vi.useFakeTimers();
    const { sockets } = setup();
    act(() => sockets[0].onclose?.());
    act(() => vi.advanceTimersByTime(2000));
    expect(sockets.length).toBe(2);
  });

  it("closes the socket on unmount and ignores later messages", () => {
    const { view, sockets } = setup();
    view.unmount();
    expect(sockets[0].closed).toBe(true);
    expect(() => sockets[0].emit(ev(9))).not.toThrow();
  });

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

  it("hydrates learning from snapshot and updates on learning messages", () => {
    const { view, sockets } = setup();
    const learned = { gallery_size: 3, committed: 1, metric: 0.5, has_learned_file: true };
    act(() => sockets[0].emit({
      type: "snapshot", events: [], logs: [], frame: null, detections: [],
      learning: {
        type: "learning", ts: 1, source: "recognizer", learn_enabled: true,
        studying: false, pending: [], negatives: 0, learned,
      },
    }));
    expect(view.result.current.learning?.learned.committed).toBe(1);

    act(() => sockets[0].emit({
      type: "learning", ts: 2, source: "recognizer", learn_enabled: true,
      studying: true, pending: [{ id: "s1", thumb: "x", confidence: 0.9, novelty: 0.2 }],
      negatives: 4, learned,
    }));
    expect(view.result.current.learning?.studying).toBe(true);
    expect(view.result.current.learning?.pending.length).toBe(1);
  });
});
