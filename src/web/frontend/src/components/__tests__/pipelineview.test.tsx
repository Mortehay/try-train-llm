import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PipelineView } from "../PipelineView";
import type { FrameItem, Prediction } from "../../types";

function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true,
           is_me: true, confidence: 0.9, distance: 0.1, ...over };
}
const frame: FrameItem = { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA" };

describe("PipelineView", () => {
  it("renders the five stage labels when capturing + recognizing", () => {
    render(<PipelineView event={ev()} frame={frame} threshold={0.35} capture recognize />);
    for (const label of ["Camera", "Face detect", "Embedding", "Match", "Decision"]) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
  });

  it("shows the ME verdict + confidence for a me-event within threshold", () => {
    render(<PipelineView event={ev({ is_me: true, distance: 0.1, confidence: 0.9 })}
                         frame={frame} threshold={0.35} capture recognize />);
    expect(screen.getByText("ME")).toBeInTheDocument();
    expect(screen.getByText("90%")).toBeInTheDocument();
  });

  it("shows NO FACE for a no-face event", () => {
    render(<PipelineView event={ev({ has_face: false, is_me: false })}
                         frame={frame} threshold={0.35} capture recognize />);
    expect(screen.getByText("NO FACE")).toBeInTheDocument();
  });

  it("shows the capture-off idle state", () => {
    render(<PipelineView event={null} frame={null} capture={false} recognize={false} />);
    expect(screen.getByText(/capture is off/i)).toBeInTheDocument();
  });

  it("shows the recognizer-off preview state when capturing but not recognizing", () => {
    render(<PipelineView event={null} frame={frame} capture recognize={false} />);
    expect(screen.getByText(/recognizer off/i)).toBeInTheDocument();
  });

  it("shows the waiting-idle state when capturing + recognizing but no event yet", () => {
    render(<PipelineView event={null} frame={frame} capture recognize />);
    expect(screen.getByText(/waiting for the first frame/i)).toBeInTheDocument();
  });

  it("degrades gracefully when threshold is missing, still showing the raw distance", () => {
    render(<PipelineView event={ev({ distance: 0.1 })} frame={frame} capture recognize />);
    expect(screen.getByText(/dist 0\.100/)).toBeInTheDocument();
    expect(screen.queryByText(/thr/)).toBeNull();
  });
});
