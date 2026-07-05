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
