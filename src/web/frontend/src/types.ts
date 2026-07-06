export type ConnStatus = "connecting" | "connected" | "disconnected";

export interface Prediction {
  type: "event";
  ts: number;
  source: string;
  has_face: boolean;
  is_me: boolean;
  confidence: number;
  distance: number;
  description?: string | null;
}

export interface LogItem {
  type: "log";
  ts: number;
  source: string;
  level: string;
  message: string;
}

export interface DetectionBox {
  bbox: [number, number, number, number];
  label: string;
  confidence: number;
}

export interface FrameItem {
  type: "frame";
  ts: number;
  source: string;
  jpeg_b64: string;
  boxes?: DetectionBox[];
}

export interface DetectionItem {
  type: "detection";
  ts: number;
  source: string;
  jpeg_b64: string;
  description?: string | null;
  confidence: number;
}

export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
  detections: DetectionItem[];
}

export type WsMessage = Prediction | LogItem | FrameItem | DetectionItem | Snapshot;

export interface MetricSample {
  ts: number;
  fps: number;
  me_per_min: number;
  noface_per_min: number;
  describe_per_min: number;
  confidence: number | null;
}

export interface MetricsHistory {
  samples: MetricSample[];
}
