import { useEffect, useState } from "react";
import type {
  ConnStatus,
  DetectionItem,
  FrameItem,
  LearningItem,
  LogItem,
  Prediction,
  WsMessage,
} from "../types";

const MAX_EVENTS = 200;
const MAX_LOGS = 500;
const MAX_DETECTIONS = 20;
const BACKOFF_MS = [1000, 1500, 2500, 4000, 6000, 10000];

export function wsUrl(): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws`;
}

export interface TelemetryState {
  status: ConnStatus;
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
  detections: DetectionItem[];
  learning: LearningItem | null;
}

export function useTelemetrySocket(
  makeSocket?: (url: string) => WebSocket,
): TelemetryState {
  const [status, setStatus] = useState<ConnStatus>("connecting");
  const [events, setEvents] = useState<Prediction[]>([]);
  const [logs, setLogs] = useState<LogItem[]>([]);
  const [frame, setFrame] = useState<FrameItem | null>(null);
  const [detections, setDetections] = useState<DetectionItem[]>([]);
  const [learning, setLearning] = useState<LearningItem | null>(null);

  useEffect(() => {
    // Resolve the default INSIDE the effect. A default parameter would be a
    // fresh function identity each render, re-triggering this effect (and
    // reconnecting the socket) on every render.
    const make = makeSocket ?? ((url: string) => new WebSocket(url));
    let socket: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let disposed = false;

    const apply = (msg: WsMessage) => {
      switch (msg.type) {
        case "snapshot":
          setEvents((msg.events ?? []).slice(-MAX_EVENTS).reverse());
          setLogs((msg.logs ?? []).slice(-MAX_LOGS));
          setFrame(msg.frame ?? null);
          setDetections((msg.detections ?? []).slice(-MAX_DETECTIONS).reverse());
          setLearning(msg.learning ?? null);
          break;
        case "event":
          setEvents((prev) => [msg, ...prev].slice(0, MAX_EVENTS));
          break;
        case "log":
          setLogs((prev) => [...prev, msg].slice(-MAX_LOGS));
          break;
        case "frame":
          setFrame(msg);
          break;
        case "detection":
          setDetections((prev) => [msg, ...prev].slice(0, MAX_DETECTIONS));
          break;
        case "learning":
          setLearning(msg);
          break;
      }
    };

    const connect = () => {
      if (disposed) return;
      setStatus("connecting");
      socket = make(wsUrl());
      socket.onopen = () => {
        if (disposed) return;
        attempt = 0;
        setStatus("connected");
      };
      socket.onmessage = (e: MessageEvent) => {
        if (disposed) return;
        let msg: WsMessage;
        try {
          msg = JSON.parse(e.data as string) as WsMessage;
        } catch {
          return;
        }
        if (msg && typeof msg.type === "string") apply(msg);
      };
      socket.onclose = () => {
        if (disposed) return;
        setStatus("disconnected");
        const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
        attempt += 1;
        retryTimer = setTimeout(connect, delay);
      };
      socket.onerror = () => {
        socket?.close();
      };
    };

    connect();

    return () => {
      disposed = true;
      if (retryTimer) clearTimeout(retryTimer);
      if (socket) {
        socket.onclose = null; // prevent reconnect on intentional close
        socket.close();
      }
    };
  }, [makeSocket]);

  return { status, events, logs, frame, detections, learning };
}
