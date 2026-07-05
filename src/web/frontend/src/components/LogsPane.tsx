import { useEffect, useMemo, useRef, useState } from "react";
import type { LogItem } from "../types";
import { fmtTime } from "../format";
import { filterLogs, type LevelFilter, type SourceFilter } from "../filters";
import { CONTROL_CLASS } from "./controlStyles";
import { Pane } from "./Pane";

const SRC_CLASS: Record<string, string> = {
  recognizer: "text-[#9cf]",
  vlm: "text-[#fc9]",
  web: "text-[#9f9]",
};
const LVL_CLASS: Record<string, string> = {
  WARNING: "text-[#fd7]",
  ERROR: "text-[#f88]",
};

export function LogsPane({ logs }: { logs: LogItem[] }) {
  const [level, setLevel] = useState<LevelFilter>("all");
  const [source, setSource] = useState<SourceFilter>("all");
  const [query, setQuery] = useState("");
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const shown = useMemo(
    () => filterLogs(logs, { level, source, query }),
    [logs, level, source, query],
  );
  useEffect(() => {
    const el = bodyRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [shown]);
  return (
    <Pane
      title="Logs (recognizer · vlm · web)"
      bodyRef={bodyRef}
      controls={
        <div className="flex gap-[6px] items-center">
          <select aria-label="level" className={CONTROL_CLASS} value={level}
                  onChange={(e) => setLevel(e.target.value as LevelFilter)}>
            <option value="all">level</option>
            <option value="INFO">INFO</option>
            <option value="WARNING">WARNING</option>
            <option value="ERROR">ERROR</option>
          </select>
          <select aria-label="source" className={CONTROL_CLASS} value={source}
                  onChange={(e) => setSource(e.target.value as SourceFilter)}>
            <option value="all">source</option>
            <option value="recognizer">recognizer</option>
            <option value="vlm">vlm</option>
            <option value="web">web</option>
          </select>
          <input aria-label="search" className={`${CONTROL_CLASS} flex-1`} placeholder="search…"
                 value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
      }
    >
      {shown.map((l, i) => (
        <div
          key={`${l.ts}-${i}`}
          className={`font-mono text-[12px] whitespace-pre-wrap py-[1px] ${SRC_CLASS[l.source] ?? ""} ${LVL_CLASS[l.level] ?? ""}`}
        >
          {fmtTime(l.ts)} [{l.source || "?"}] {l.message || ""}
        </div>
      ))}
    </Pane>
  );
}
