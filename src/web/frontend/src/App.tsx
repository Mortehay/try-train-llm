import { useTelemetrySocket } from "./hooks/useTelemetrySocket";
import { useHealth } from "./hooks/useHealth";
import { Header } from "./components/Header";
import { HealthBar } from "./components/HealthBar";
import { CameraPane } from "./components/CameraPane";
import { EventsPane } from "./components/EventsPane";
import { LogsPane } from "./components/LogsPane";

export default function App() {
  const { status, events, logs, frame } = useTelemetrySocket();
  const { services } = useHealth();
  const latest = events[0] ?? null;
  return (
    <div className="min-h-screen bg-[#141414] text-[#ddd] font-sans">
      <Header status={status} />
      <HealthBar services={services} />
      <div className="grid grid-cols-[260px_1fr_1fr] gap-[10px] p-[10px] h-[calc(100vh-46px-32px)] box-border">
        <CameraPane frame={frame} latest={latest} />
        <EventsPane events={events} />
        <LogsPane logs={logs} />
      </div>
    </div>
  );
}
