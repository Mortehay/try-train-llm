export interface ServiceHealth {
  name: string;
  up: boolean;
  ready?: boolean;
  capture?: boolean;
  recognize?: boolean;
  detect?: boolean;
  learn?: boolean;
  model_ready?: boolean;
  frames_processed?: number;
  me_detections?: number;
  threshold?: number;
  clients?: number;
}

export interface HealthReport {
  ts: number;
  services: ServiceHealth[];
}
