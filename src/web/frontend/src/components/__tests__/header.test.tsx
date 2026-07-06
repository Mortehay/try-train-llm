import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Header } from "../Header";

describe("Header tabs", () => {
  it("marks the active view's tab selected", () => {
    render(<Header status="connected" view="live" onViewChange={() => {}} />);
    expect(screen.getByRole("tab", { name: /live/i })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: /metrics/i })).toHaveAttribute("aria-selected", "false");
  });

  it("calls onViewChange when a tab is clicked", () => {
    const onViewChange = vi.fn();
    render(<Header status="connected" view="live" onViewChange={onViewChange} />);
    screen.getByRole("tab", { name: /metrics/i }).click();
    expect(onViewChange).toHaveBeenCalledWith("metrics");
  });

  it("renders no tabs when view/onViewChange are omitted", () => {
    render(<Header status="connected" />);
    expect(screen.queryByRole("tab")).toBeNull();
  });

  it("renders all three tabs and selects pipeline when active", () => {
    render(<Header status="connected" view="pipeline" onViewChange={() => {}} />);
    expect(screen.getByRole("tab", { name: /live/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /metrics/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /pipeline/i })).toHaveAttribute("aria-selected", "true");
  });

  it("calls onViewChange('pipeline') when the pipeline tab is clicked", () => {
    const onViewChange = vi.fn();
    render(<Header status="connected" view="live" onViewChange={onViewChange} />);
    screen.getByRole("tab", { name: /pipeline/i }).click();
    expect(onViewChange).toHaveBeenCalledWith("pipeline");
  });
});
