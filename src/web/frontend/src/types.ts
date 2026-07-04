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

export interface FrameItem {
  type: "frame";
  ts: number;
  source: string;
  jpeg_b64: string;
}

export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
}

export type WsMessage = Prediction | LogItem | FrameItem | Snapshot;
