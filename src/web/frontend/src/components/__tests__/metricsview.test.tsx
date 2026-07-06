import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { MetricsView } from "../MetricsView";
import type { MetricSample } from "../../types";

// jsdom gives recharts' ResponsiveContainer a 0x0 box (it renders nothing and
// warns). Stub it to a fixed-size div. We assert on the section headings + empty
// state we control, not on SVG geometry.
vi.mock("recharts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("recharts")>();
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div style={{ width: 400, height: 200 }}>{children}</div>
    ),
  };
});

function sample(over: Partial<MetricSample> = {}): MetricSample {
  return { ts: 1, fps: 2, me_per_min: 3, noface_per_min: 1,
           describe_per_min: 0, confidence: 0.8, ...over };
}

describe("MetricsView", () => {
  it("renders a titled chart for each series", () => {
    render(<MetricsView samples={[sample()]} />);
    expect(screen.getByText(/throughput/i)).toBeInTheDocument();
    expect(screen.getByText(/detection rate/i)).toBeInTheDocument();
    expect(screen.getByText(/confidence/i)).toBeInTheDocument();
    expect(screen.getByText(/describe activity/i)).toBeInTheDocument();
  });

  it("shows the empty state when there are no samples", () => {
    render(<MetricsView samples={[]} />);
    expect(screen.getByText(/collecting metrics/i)).toBeInTheDocument();
  });
});
