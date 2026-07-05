import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Header } from "../Header";
import { CameraPane } from "../CameraPane";
import { EventsPane } from "../EventsPane";
import { LogsPane } from "../LogsPane";
import type { FrameItem, LogItem, Prediction } from "../../types";

function pred(over: Partial<Prediction> = {}): Prediction {
  return {
    type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.91, distance: 0.1, description: null, ...over,
  };
}

describe("Header", () => {
  it("shows connected state", () => {
    render(<Header status="connected" />);
    expect(screen.getByText("connected")).toBeInTheDocument();
  });
  it("shows a retrying state when disconnected", () => {
    render(<Header status="disconnected" />);
    expect(screen.getByText(/retrying/)).toBeInTheDocument();
  });
});

describe("CameraPane", () => {
  it("renders ME with confidence", () => {
    render(<CameraPane frame={null} latest={pred()} />);
    expect(screen.getByText(/ME/)).toHaveTextContent("0.91");
  });
  it("renders not me", () => {
    render(<CameraPane frame={null} latest={pred({ is_me: false })} />);
    expect(screen.getByText("not me")).toBeInTheDocument();
  });
  it("renders no face", () => {
    render(<CameraPane frame={null} latest={pred({ has_face: false, is_me: false })} />);
    expect(screen.getByText("no face")).toBeInTheDocument();
  });
  it("shows the frame image when present", () => {
    const frame: FrameItem = { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA" };
    render(<CameraPane frame={frame} latest={null} />);
    expect(screen.getByAltText("camera")).toHaveAttribute(
      "src", "data:image/jpeg;base64,AAA");
  });
  it("renders ME without throwing when confidence is missing from the event", () => {
    const latest = {
      type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
      distance: 0.1, description: null,
    } as unknown as Prediction;
    render(<CameraPane frame={null} latest={latest} />);
    expect(screen.getByText(/ME/)).toBeInTheDocument();
  });
});

describe("EventsPane", () => {
  it("renders an event row and its description", () => {
    render(<EventsPane events={[pred({ description: "a person waving" })]} />);
    expect(screen.getByText(/ME/)).toBeInTheDocument();
    expect(screen.getByText("a person waving")).toBeInTheDocument();
  });
});

describe("LogsPane", () => {
  it("renders a log line with its message", () => {
    const log: LogItem = { type: "log", ts: 1, source: "vlm", level: "WARNING", message: "slow" };
    render(<LogsPane logs={[log]} />);
    expect(screen.getByText(/\[vlm\] slow/)).toBeInTheDocument();
  });
});
