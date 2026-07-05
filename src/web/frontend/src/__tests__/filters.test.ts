import { describe, expect, it } from "vitest";
import { filterEvents, filterLogs, outcomeOf } from "../filters";
import type { LogItem, Prediction } from "../types";

function log(over: Partial<LogItem> = {}): LogItem {
  return { type: "log", ts: 1, source: "recognizer", level: "INFO", message: "hello", ...over };
}
function ev(over: Partial<Prediction> = {}): Prediction {
  return { type: "event", ts: 1, source: "recognizer", has_face: true, is_me: true,
    confidence: 0.9, distance: 0.1, description: null, ...over };
}

describe("filterLogs", () => {
  const logs = [
    log({ level: "INFO", source: "recognizer", message: "camera opened" }),
    log({ level: "ERROR", source: "vlm", message: "boom" }),
    log({ level: "WARNING", source: "web", message: "slow request" }),
  ];
  it("passes all with defaults", () => {
    expect(filterLogs(logs, { level: "all", source: "all", query: "" })).toHaveLength(3);
  });
  it("filters by level", () => {
    expect(filterLogs(logs, { level: "ERROR", source: "all", query: "" })).toEqual([logs[1]]);
  });
  it("filters by source", () => {
    expect(filterLogs(logs, { level: "all", source: "web", query: "" })).toEqual([logs[2]]);
  });
  it("filters by case-insensitive substring query", () => {
    expect(filterLogs(logs, { level: "all", source: "all", query: "CAMERA" })).toEqual([logs[0]]);
  });
  it("combines filters with AND", () => {
    expect(filterLogs(logs, { level: "ERROR", source: "recognizer", query: "" })).toEqual([]);
  });
});

describe("filterEvents / outcomeOf", () => {
  it("maps each outcome", () => {
    expect(outcomeOf(ev({ has_face: false, is_me: false }))).toBe("no-face");
    expect(outcomeOf(ev({ is_me: false }))).toBe("not-me");
    expect(outcomeOf(ev({ is_me: true }))).toBe("me");
  });
  it("filters by outcome", () => {
    const events = [ev({ is_me: true }), ev({ is_me: false }),
                    ev({ has_face: false, is_me: false })];
    expect(filterEvents(events, "me")).toHaveLength(1);
    expect(filterEvents(events, "no-face")).toHaveLength(1);
    expect(filterEvents(events, "all")).toHaveLength(3);
  });
});
