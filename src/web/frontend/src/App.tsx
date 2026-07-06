import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { ControlToggles, type ControlState } from "./components/ControlToggles";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";
import { GalleryStrip } from "./components/GalleryStrip";

async function postControl(patch: Partial<ControlState>): Promise<ControlState> {
  const resp = await fetch("/control", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!resp.ok) throw new Error(`control failed: ${resp.status}`);
  return (await resp.json()) as ControlState;
}

export default function App() {
  const { status, events, logs, frame, detections } = useTelemetrySocket();
  const { services } = useHealth();
  const recognizer = services.find((s) => s.name === "recognizer");
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status}>
        <ControlToggles recognizer={recognizer} postControl={postControl} />
      </Header>
      <HealthBar services={services} />
      <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px-120px)] box-border">
        <CameraPane frame={frame} latest={latest} />
        <EventsPane events={events} />
        <LogsPane logs={logs} />
      </div>
      <GalleryStrip detections={detections} />
    </div>
  );
}
