import type { ConnStatus } from "../types";

const LABEL: Record<ConnStatus, string> = {
  connecting: "connecting…",
  connected: "connected",
  disconnected: "disconnected — retrying",
};

export function Header({ status }: { status: ConnStatus }) {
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
    </header>
  );
}
