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
