import { useEffect, useRef } from "react";
import type { LogItem } from "../types";
import { fmtTime } from "../format";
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
  const bodyRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = bodyRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [logs]);
  return (
    <Pane title="Logs (recognizer · vlm · web)" bodyRef={bodyRef}>
      {logs.map((l, i) => (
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
