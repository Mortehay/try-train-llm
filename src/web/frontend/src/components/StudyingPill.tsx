import type { LearningItem } from "../types";

export function StudyingPill({ learning }: { learning: LearningItem | null }) {
  if (!learning?.learn_enabled) return null;
  const pending = learning.pending.length;
  const studying = learning.studying;
  return (
    <span
      role="status"
      aria-label="studying"
      className={`text-xs px-2 py-[2px] rounded-[10px] ${
        studying ? "bg-[#373] animate-pulse" : "bg-[#345]"
      }`}
    >
      {studying ? "studying…" : "learning"} · {pending} pending
    </span>
  );
}
