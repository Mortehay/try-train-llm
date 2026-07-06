import { useState } from "react";
import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { useMetricsHistory } from "./hooks/useMetricsHistory";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { ControlToggles, type ControlState } from "./components/ControlToggles";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";
import { GalleryStrip } from "./components/GalleryStrip";
import { MetricsView } from "./components/MetricsView";
import { PipelineView } from "./components/PipelineView";
import { LearningView } from "./components/LearningView";
import { StudyingPill } from "./components/StudyingPill";

async function postControl(patch: Partial<ControlState>): Promise<ControlState> {
  const resp = await fetch("/control", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!resp.ok) throw new Error(`control failed: ${resp.status}`);
  return (await resp.json()) as ControlState;
}

async function postLearn(path: string, body: unknown): Promise<void> {
  await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

export default function App() {
  const [view, setView] = useState<"live" | "metrics" | "pipeline" | "learning">("live");
  const { status, events, logs, frame, detections, learning } = useTelemetrySocket();
  const { services } = useHealth();
  const { samples } = useMetricsHistory();
  const recognizer = services.find((s) => s.name === "recognizer");
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status} view={view} onViewChange={setView}>
        <div className="flex items-center gap-2">
          <StudyingPill learning={learning} />
          <ControlToggles recognizer={recognizer} postControl={postControl} />
        </div>
      </Header>
      <HealthBar services={services} />
      {view === "live" ? (
        <>
          <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px-120px)] box-border">
            <CameraPane frame={frame} latest={latest} />
            <EventsPane events={events} />
            <LogsPane logs={logs} />
          </div>
          <GalleryStrip detections={detections} />
        </>
      ) : view === "metrics" ? (
        <MetricsView samples={samples} />
      ) : view === "learning" ? (
        <LearningView
          learning={learning}
          onReject={(id) => postLearn("/learn/discard", { ids: [id] })}
          onCommit={(ids) => postLearn("/learn/commit", { accept: ids })}
          onDiscardAll={() => postLearn("/learn/discard", {})}
        />
      ) : (
        <PipelineView
          event={latest}
          frame={frame}
          threshold={recognizer?.threshold}
          capture={recognizer?.capture}
          recognize={recognizer?.recognize}
        />
      )}
    </div>
  );
}
