import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { FrameItem, Prediction } from "../types";

function Stage({ label, active, children }: { label: string; active: boolean; children: ReactNode }) {
  return (
    <div className={`flex flex-col items-center gap-[6px] w-[150px] ${active ? "opacity-100" : "opacity-40"}`}>
      <div className="text-[11px] uppercase tracking-wide text-[#9ab]">{label}</div>
      <div className="w-full min-h-[92px] flex items-center justify-center bg-[#1b1b1b] border border-[#303030] rounded-[6px] p-[6px]">
        {children}
      </div>
    </div>
  );
}

function Connector() {
  return <div className="self-center w-[22px] h-[2px] bg-[#3a3a3a]" />;
}

function MatchBar({ distance, threshold }: { distance: number; threshold?: number }) {
  const within = threshold != null && distance <= threshold;
  const max = Math.max(threshold != null ? threshold * 2 : 1, distance, 0.01);
  const distPct = Math.min(100, (distance / max) * 100);
  const thrPct = threshold != null ? Math.min(100, (threshold / max) * 100) : null;
  return (
    <div className="w-full text-[10px] text-[#9ab]">
      <div className="relative h-[8px] bg-[#111] rounded-[4px] mb-[6px]">
        <div
          className={`absolute top-0 left-0 h-full rounded-[4px] ${within ? "bg-[#6f6]" : "bg-[#f96]"}`}
          style={{ width: `${distPct}%` }}
        />
        {thrPct != null ? (
          <div className="absolute top-[-2px] h-[12px] w-[2px] bg-[#8cd]" style={{ left: `${thrPct}%` }} />
        ) : null}
      </div>
      <div>
        dist {distance.toFixed(3)}
        {threshold != null ? ` / thr ${threshold.toFixed(3)}` : ""}
      </div>
    </div>
  );
}

const VERDICTS: Record<string, { label: string; cls: string }> = {
  me: { label: "ME", cls: "bg-[#373] text-white" },
  "not-me": { label: "NOT ME", cls: "bg-[#763] text-white" },
  "no-face": { label: "NO FACE", cls: "bg-[#444] text-[#aaa]" },
};

function Verdict({ verdict, confidence }: { verdict: string; confidence: number }) {
  const v = VERDICTS[verdict];
  if (!v) return <span className="text-[11px] text-[#666]">—</span>;
  return (
    <div className="flex flex-col items-center gap-[3px]">
      <span className={`text-[12px] px-[8px] py-[2px] rounded-[6px] ${v.cls}`}>{v.label}</span>
      <span className="text-[10px] text-[#9ab]">{Math.max(0, Math.round(confidence * 100))}%</span>
    </div>
  );
}

export function PipelineView({
  event,
  frame,
  threshold,
  capture,
  recognize,
}: {
  event: Prediction | null;
  frame: FrameItem | null;
  threshold?: number;
  capture?: boolean;
  recognize?: boolean;
}) {
  // Restart the pulse overlay on each new event (keyed remount of an empty span,
  // so the stages themselves never remount — no thumbnail flicker).
  const [pulseKey, setPulseKey] = useState(0);
  const lastTs = useRef<number | null>(null);
  useEffect(() => {
    if (event && event.ts !== lastTs.current) {
      lastTs.current = event.ts;
      setPulseKey((k) => k + 1);
    }
  }, [event]);

  const wrap =
    "h-[calc(100vh-46px-32px)] flex flex-col items-center justify-center gap-[12px] p-[10px] box-border";

  if (!capture) {
    return (
      <div className={`${wrap} text-[#666] text-[13px]`}>
        capture is off — turn it on from the Live tab
      </div>
    );
  }

  const recognizing = !!recognize;
  const hasFace = !!event?.has_face;
  const isMe = !!event?.is_me;
  const conf = event?.confidence ?? 0;
  const dist = event?.distance ?? 0;
  const verdict = !recognizing
    ? "off"
    : !event
      ? "wait"
      : !hasFace
        ? "no-face"
        : isMe
          ? "me"
          : "not-me";

  return (
    <div className={wrap}>
      <div className="relative flex items-stretch gap-[4px]">
        <span key={pulseKey} className="pointer-events-none absolute inset-0 pipeline-pulse" />
        <Stage label="Camera" active={!!capture}>
          {frame ? (
            <img
              alt="camera frame"
              src={`data:image/jpeg;base64,${frame.jpeg_b64}`}
              className="max-h-[80px] object-contain rounded-[4px]"
            />
          ) : (
            <span className="text-[10px] text-[#666]">no frame</span>
          )}
        </Stage>
        <Connector />
        <Stage label="Face detect" active={recognizing && hasFace}>
          <span className="text-[12px]">{!recognizing ? "—" : hasFace ? "face" : "none"}</span>
        </Stage>
        <Connector />
        <Stage label="Embedding" active={recognizing && hasFace}>
          <span className="text-[11px] text-[#8cd]">
            {recognizing && hasFace ? "512-d vector" : "—"}
          </span>
        </Stage>
        <Connector />
        <Stage label="Match" active={recognizing && hasFace}>
          {recognizing && hasFace ? (
            <MatchBar distance={dist} threshold={threshold} />
          ) : (
            <span className="text-[10px] text-[#666]">—</span>
          )}
        </Stage>
        <Connector />
        <Stage label="Decision" active={recognizing}>
          <Verdict verdict={verdict} confidence={conf} />
        </Stage>
      </div>
      {!recognizing ? (
        <div className="text-[#777] text-[12px]">recognizer off — no inference</div>
      ) : !event ? (
        <div className="text-[#777] text-[12px]">waiting for the first frame…</div>
      ) : null}
    </div>
  );
}
