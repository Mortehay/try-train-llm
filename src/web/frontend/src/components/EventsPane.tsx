import { useMemo, useState } from "react";
import type { Prediction } from "../types";
import { fmtTime } from "../format";
import { filterEvents, type Outcome } from "../filters";
import { CONTROL_CLASS } from "./controlStyles";
import { Pane } from "./Pane";

function who(ev: Prediction): string {
  return ev.has_face ? (ev.is_me ? "ME" : "not me") : "no face";
}

export function EventsPane({ events }: { events: Prediction[] }) {
  const [outcome, setOutcome] = useState<Outcome>("all");
  const shown = useMemo(() => filterEvents(events, outcome), [events, outcome]);
  return (
    <Pane
      title="Recognition feed"
      controls={
        <select aria-label="outcome" className={CONTROL_CLASS} value={outcome}
                onChange={(e) => setOutcome(e.target.value as Outcome)}>
          <option value="all">all</option>
          <option value="me">me</option>
          <option value="not-me">not-me</option>
          <option value="no-face">no-face</option>
        </select>
      }
    >
      {shown.map((ev, i) => (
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
