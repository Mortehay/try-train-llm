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
