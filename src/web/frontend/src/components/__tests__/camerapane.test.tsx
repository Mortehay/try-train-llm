import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CameraPane } from "../CameraPane";
import type { FrameItem } from "../../types";

function frame(over: Partial<FrameItem> = {}): FrameItem {
  return { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA", ...over };
}

describe("CameraPane overlay", () => {
  it("renders a labeled box per detection", () => {
    const f = frame({ boxes: [
      { bbox: [0.1, 0.1, 0.5, 0.5], label: "person", confidence: 0.82 },
      { bbox: [0.6, 0.6, 0.8, 0.8], label: "cup", confidence: 0.5 },
    ] });
    render(<CameraPane frame={f} latest={null} />);
    expect(screen.getByText(/person/)).toBeInTheDocument();
    expect(screen.getByText(/cup/)).toBeInTheDocument();
    expect(screen.getAllByTestId("detection-box")).toHaveLength(2);
  });

  it("renders no boxes when there are none", () => {
    render(<CameraPane frame={frame()} latest={null} />);
    expect(screen.queryByTestId("detection-box")).toBeNull();
  });
});
