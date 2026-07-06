import type { ReactNode } from "react";
import {
  Line, LineChart, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import type { MetricSample } from "../types";
import { fmtTime } from "../format";

function Chart({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col bg-[#1b1b1b] border border-[#303030] rounded-[6px] p-[8px] min-h-0">
      <h3 className="text-[12px] text-[#9ab] mb-[4px]">{title}</h3>
      <div className="flex-1 min-h-0">{children}</div>
    </div>
  );
}

const AXIS = { fontSize: 10, fill: "#888" } as const;

export function MetricsView({ samples }: { samples: MetricSample[] }) {
  if (samples.length === 0) {
    return (
      <div className="h-[calc(100vh-46px-32px)] flex items-center justify-center text-[#666] text-[13px]">
        collecting metrics…
      </div>
    );
  }
  const data = samples.map((s) => ({ ...s, t: fmtTime(s.ts) }));
  return (
    <div className="grid grid-cols-2 grid-rows-2 gap-[10px] p-[10px] h-[calc(100vh-46px-32px)] box-border">
      <Chart title="Throughput (fps)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="fps" stroke="#6cf" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Detection rate (/min)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="me_per_min" name="me" stroke="#6f6" dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="noface_per_min" name="no-face" stroke="#f96" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Confidence">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis domain={[0, 1]} tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="confidence" stroke="#8cd" dot={false} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
      <Chart title="Describe activity (/min)">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="t" tick={AXIS} minTickGap={40} />
            <YAxis tick={AXIS} width={32} />
            <Tooltip />
            <Line type="monotone" dataKey="describe_per_min" stroke="#cc8" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Chart>
    </div>
  );
}
