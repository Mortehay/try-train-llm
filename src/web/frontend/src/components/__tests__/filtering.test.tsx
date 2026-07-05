import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LogsPane } from "../LogsPane";
import { EventsPane } from "../EventsPane";
import type { LogItem, Prediction } from "../../types";

function log(over: Partial<LogItem> = {}): LogItem {
  return { type: "log", ts: 1, source: "recognizer", level: "INFO", message: "hello", ...over };
}
function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over };
}

describe("LogsPane filtering", () => {
  it("filters logs by level", () => {
    render(<LogsPane logs={[log({ level: "INFO", message: "aaa" }),
                            log({ level: "ERROR", message: "bbb" })]} />);
    expect(screen.getByText(/aaa/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("level"), { target: { value: "ERROR" } });
    expect(screen.queryByText(/aaa/)).not.toBeInTheDocument();
    expect(screen.getByText(/bbb/)).toBeInTheDocument();
  });

  it("filters logs by search text", () => {
    render(<LogsPane logs={[log({ message: "camera opened" }),
                            log({ message: "model loaded" })]} />);
    fireEvent.change(screen.getByLabelText("search"), { target: { value: "camera" } });
    expect(screen.getByText(/camera opened/)).toBeInTheDocument();
    expect(screen.queryByText(/model loaded/)).not.toBeInTheDocument();
  });
});

describe("EventsPane filtering", () => {
  it("filters events by outcome", () => {
    render(<EventsPane events={[ev({ is_me: true }), ev({ is_me: false })]} />);
    expect(screen.getByText(/· ME /)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("outcome"), { target: { value: "not-me" } });
    expect(screen.queryByText(/· ME /)).not.toBeInTheDocument();
    expect(screen.getByText(/not me/)).toBeInTheDocument();
  });
});
