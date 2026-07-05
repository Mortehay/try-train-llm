import type { Prediction } from "../types";
import { fmtTime } from "../format";
import { Pane } from "./Pane";

function who(ev: Prediction): string {
  return ev.has_face ? (ev.is_me ? "ME" : "not me") : "no face";
}

export function EventsPane({ events }: { events: Prediction[] }) {
  return (
    <Pane title="Recognition feed">
      {events.map((ev, i) => (
        <div key={`${ev.ts}-${i}`} className="py-[4px] border-b border-[#262626]">
          <span>
            {fmtTime(ev.ts)} · {who(ev)} ({(ev.confidence ?? 0).toFixed(2)})
          </span>
          {ev.description ? (
            <div className="text-[#8cd] italic">{ev.description}</div>
          ) : null}
        </div>
      ))}
    </Pane>
  );
}
