import { act, renderHook, waitFor } from "@testing-library/react";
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
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);     // flush the initial poll
    });
    expect(result.current.samples).toHaveLength(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);  // interval fires -> reject
    });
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
