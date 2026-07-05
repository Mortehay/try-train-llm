import type { ServiceHealth } from "../health";

function signals(s: ServiceHealth): string {
  if (!s.up) return "down";
  switch (s.name) {
    case "recognizer":
      return `${s.ready ? "ready" : "starting"} · ${s.frames_processed ?? 0}f · ${s.me_detections ?? 0} me`;
    case "vlm":
      return s.model_ready ? "model ready" : "loading";
    case "web": {
      const n = s.clients ?? 0;
      return `${n} client${n === 1 ? "" : "s"}`;
    }
    default:
      return "up";
  }
}

export function HealthBar({ services }: { services: ServiceHealth[] }) {
  return (
    <div className="flex items-center gap-4 px-[14px] h-[32px] box-border bg-[#181818] border-b border-[#2a2a2a] text-[12px] overflow-x-auto">
      {services.length === 0 ? (
        <span className="text-[#888]">health: waiting…</span>
      ) : (
        services.map((s) => (
          <span key={s.name} className="flex items-center gap-[6px] whitespace-nowrap">
            <span
              aria-label={s.up ? "up" : "down"}
              className={`inline-block w-[8px] h-[8px] rounded-full ${s.up ? "bg-[#5c5]" : "bg-[#c55]"}`}
            />
            <span className="text-[#bbb]">{s.name}</span>
            <span className="text-[#777]">{signals(s)}</span>
          </span>
        ))
      )}
    </div>
  );
}
