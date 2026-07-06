import type { LearningItem } from "../types";

export function LearningView({
  learning,
  onReject,
  onCommit,
  onDiscardAll,
}: {
  learning: LearningItem | null;
  onReject: (id: string) => void;
  onCommit: (ids: string[]) => void;
  onDiscardAll: () => void;
}) {
  const pending = learning?.pending ?? [];
  const learned = learning?.learned;
  return (
    <div className="p-[12px] text-[#ddd]">
      <div className="flex items-center gap-3 mb-[10px] text-[12px] text-[#9ab]">
        <span>gallery: {learned?.gallery_size ?? 0}</span>
        <span>committed: {learned?.committed ?? 0}</span>
        <span>accuracy: {((learned?.metric ?? 0) * 100).toFixed(0)}%</span>
        <span>negatives: {learning?.negatives ?? 0}</span>
        <span>{learned?.has_learned_file ? "learned file ✓" : "no learned file"}</span>
      </div>
      {pending.length === 0 ? (
        <p className="text-[#666] text-[13px]">no candidates pending — turn on Adaptive
          learning and let it watch.</p>
      ) : (
        <>
          <div className="flex flex-wrap gap-[8px] mb-[10px]">
            {pending.map((p) => (
              <div key={p.id}
                   className="w-[140px] bg-[#1b1b1b] border border-[#303030] rounded-[6px] overflow-hidden">
                <img alt={`candidate ${p.id}`}
                     src={`data:image/jpeg;base64,${p.thumb}`}
                     className="w-full h-[80px] object-cover bg-black" />
                <div className="px-[6px] py-[2px] text-[10px] text-[#9ab]">
                  conf {p.confidence.toFixed(2)} · nov {p.novelty.toFixed(2)}
                </div>
                <button type="button" aria-label="reject" onClick={() => onReject(p.id)}
                        className="w-full text-[10px] py-[2px] bg-[#733] text-[#fee]">
                  reject
                </button>
              </div>
            ))}
          </div>
          <div className="flex gap-[8px]">
            <button type="button" onClick={() => onCommit(pending.map((p) => p.id))}
                    className="px-3 py-[3px] rounded-[6px] bg-[#373] text-[#dfe] text-[12px]">
              Commit {pending.length}
            </button>
            <button type="button" onClick={onDiscardAll}
                    className="px-3 py-[3px] rounded-[6px] bg-[#555] text-[#eee] text-[12px]">
              Discard all
            </button>
          </div>
        </>
      )}
    </div>
  );
}
