import type { ReactNode } from "react";
import type { ConnStatus } from "../types";

const LABEL: Record<ConnStatus, string> = {
  connecting: "connecting…",
  connected: "connected",
  disconnected: "disconnected — retrying",
};

type View = "live" | "metrics" | "pipeline" | "learning";

export function Header({
  status,
  view,
  onViewChange,
  children,
}: {
  status: ConnStatus;
  view?: View;
  onViewChange?: (v: View) => void;
  children?: ReactNode;
}) {
  const connected = status === "connected";
  return (
    <header className="flex items-center gap-3 px-[14px] py-[8px] bg-[#1e1e1e] border-b border-[#333]">
      <strong>recognize-me</strong>
      <span
        role="status"
        className={`text-xs px-2 py-[2px] rounded-[10px] ${connected ? "bg-[#373]" : "bg-[#733]"}`}
      >
        {LABEL[status]}
      </span>
      {view && onViewChange ? (
        <nav className="flex gap-[4px]" role="tablist">
          {(["live", "metrics", "pipeline", "learning"] as const).map((v) => (
            <button
              key={v}
              role="tab"
              aria-selected={view === v}
              onClick={() => onViewChange(v)}
              className={`text-xs px-[8px] py-[2px] rounded-[6px] capitalize ${
                view === v ? "bg-[#345] text-white" : "bg-[#262626] text-[#999]"
              }`}
            >
              {v}
            </button>
          ))}
        </nav>
      ) : null}
      {children ? <div className="ml-auto">{children}</div> : null}
    </header>
  );
}
