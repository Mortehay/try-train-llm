export function fmtTime(ts: number): string {
  return new Date((ts || 0) * 1000).toLocaleTimeString();
}
