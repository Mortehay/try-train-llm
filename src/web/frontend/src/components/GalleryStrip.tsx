import type { DetectionItem } from "../types";
import { fmtTime } from "../format";

export function GalleryStrip({ detections }: { detections: DetectionItem[] }) {
  return (
    <div className="h-[120px] box-border flex gap-[8px] items-stretch overflow-x-auto px-[10px] py-[6px] bg-[#161616] border-t border-[#2a2a2a]">
      {detections.length === 0 ? (
        <span className="text-[#666] text-[12px] self-center">no detections yet</span>
      ) : (
        detections.map((d, i) => (
          <div
            key={`${d.ts}-${i}`}
            className="flex-none w-[140px] flex flex-col bg-[#1b1b1b] border border-[#303030] rounded-[6px] overflow-hidden"
          >
            <img
              alt={`detection ${fmtTime(d.ts)}`}
              src={`data:image/jpeg;base64,${d.jpeg_b64}`}
              className="w-full h-[64px] object-cover bg-black"
            />
            <div className="px-[6px] py-[2px] text-[10px] text-[#9ab]">
              {fmtTime(d.ts)} · {(d.confidence ?? 0).toFixed(2)}
            </div>
            <div className="px-[6px] pb-[4px] text-[10px] text-[#8cd] italic truncate">
              {d.description ? d.description : "—"}
            </div>
          </div>
        ))
      )}
    </div>
  );
}
