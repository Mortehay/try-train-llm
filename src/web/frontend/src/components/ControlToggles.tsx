import { useEffect, useState } from "react";
import type { ServiceHealth } from "../health";

export interface ControlState {
  capture: boolean;
  recognize: boolean;
  detect: boolean;
}

export function ControlToggles({
  recognizer,
  postControl,
}: {
  recognizer?: ServiceHealth;
  postControl: (patch: Partial<ControlState>) => Promise<ControlState>;
}) {
  const up = !!recognizer?.up;
  const healthCapture = !!recognizer?.capture;
  const healthRecognize = !!recognizer?.recognize;
  const healthDetect = !!recognizer?.detect;

  // Optimistic overrides, held per field until the health poll confirms them.
  const [pending, setPending] = useState<Partial<ControlState>>({});
  const capture = pending.capture ?? healthCapture;
  const recognize = pending.recognize ?? healthRecognize;
  const detect = pending.detect ?? healthDetect;

  useEffect(() => {
    setPending((p) => {
      const next = { ...p };
      if (p.capture !== undefined && healthCapture === p.capture) delete next.capture;
      if (p.recognize !== undefined && healthRecognize === p.recognize) delete next.recognize;
      if (p.detect !== undefined && healthDetect === p.detect) delete next.detect;
      return next;
    });
  }, [healthCapture, healthRecognize, healthDetect]);

  const toggle = async (patch: Partial<ControlState>) => {
    setPending((p) => ({ ...p, ...patch }));
    try {
      await postControl(patch);
    } catch {
      setPending((p) => {
        const next = { ...p };
        for (const k of Object.keys(patch) as (keyof ControlState)[]) {
          if (next[k] === patch[k]) delete next[k];
        }
        return next;
      });
    }
  };

  return (
    <div className="flex items-center gap-2">
      <Toggle label="Video Capture" on={capture} disabled={!up}
              onClick={() => toggle({ capture: !capture })} />
      <Toggle label="AI Recognizer" on={recognize} disabled={!up || !capture}
              onClick={() => toggle({ recognize: !recognize })} />
      <Toggle label="Object detection" on={detect} disabled={!up || !capture}
              onClick={() => toggle({ detect: !detect })} />
    </div>
  );
}

function Toggle({ label, on, disabled, onClick }: {
  label: string;
  on: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      className={`px-2 py-[2px] rounded-[10px] border text-[11px] ${
        on ? "bg-[#373] border-[#4a4] text-[#dfe]" : "bg-[#733] border-[#a44] text-[#fee]"
      } ${disabled ? "opacity-40 cursor-not-allowed" : "cursor-pointer"}`}
    >
      {label}: {on ? "on" : "off"}
    </button>
  );
}
