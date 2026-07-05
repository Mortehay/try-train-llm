import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { HealthBar } from "../HealthBar";

describe("HealthBar", () => {
  it("renders an up service with its signals", () => {
    render(<HealthBar services={[{ name: "recognizer", up: true, ready: true,
      frames_processed: 5, me_detections: 2 }]} />);
    expect(screen.getByText("recognizer")).toBeInTheDocument();
    expect(screen.getByLabelText("up")).toBeInTheDocument();
    expect(screen.getByText(/5f/)).toBeInTheDocument();
  });

  it("renders a down service", () => {
    render(<HealthBar services={[{ name: "vlm", up: false }]} />);
    expect(screen.getByLabelText("down")).toBeInTheDocument();
    expect(screen.getByText("down")).toBeInTheDocument();
  });

  it("shows a waiting state when there are no services yet", () => {
    render(<HealthBar services={[]} />);
    expect(screen.getByText(/waiting/)).toBeInTheDocument();
  });
});
