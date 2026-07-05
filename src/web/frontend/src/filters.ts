import type { LogItem, Prediction } from "./types";

export type LevelFilter = "all" | "INFO" | "WARNING" | "ERROR";
export type SourceFilter = "all" | "recognizer" | "vlm" | "web";
export type Outcome = "all" | "me" | "not-me" | "no-face";

export interface LogFilter {
  level: LevelFilter;
  source: SourceFilter;
  query: string;
}

export function filterLogs(logs: LogItem[], f: LogFilter): LogItem[] {
  const q = f.query.trim().toLowerCase();
  return logs.filter((l) => {
    if (f.level !== "all" && l.level !== f.level) return false;
    if (f.source !== "all" && l.source !== f.source) return false;
    if (q && !(l.message ?? "").toLowerCase().includes(q)) return false;
    return true;
  });
}

export function outcomeOf(ev: Prediction): Exclude<Outcome, "all"> {
  if (!ev.has_face) return "no-face";
  return ev.is_me ? "me" : "not-me";
}

export function filterEvents(events: Prediction[], outcome: Outcome): Prediction[] {
  if (outcome === "all") return events;
  return events.filter((ev) => outcomeOf(ev) === outcome);
}
