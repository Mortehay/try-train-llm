import type { FrameItem, Prediction } from "../types";
import { Pane } from "./Pane";

function statusView(latest: Prediction | null): { cls: string; text: string } {
  if (!latest) return { cls: "text-[#888]", text: "—" };
  if (!latest.has_face) return { cls: "text-[#888]", text: "no face" };
  if (latest.is_me) return { cls: "text-[#7fdca0]", text: `ME ✓  ${(latest.confidence ?? 0).toFixed(2)}` };
  return { cls: "text-[#e88]", text: "not me" };
}

export function CameraPane({
  frame,
  latest,
}: {
  frame: FrameItem | null;
  latest: Prediction | null;
}) {
  const s = statusView(latest);
  return (
    <Pane title="Camera">
      <img
        className="w-full bg-black rounded-[4px]"
        alt="camera"
        src={frame && frame.jpeg_b64 ? `data:image/jpeg;base64,${frame.jpeg_b64}` : undefined}
      />
      <div className={`text-[20px] font-bold px-[10px] py-[8px] text-center ${s.cls}`}>
        {s.text}
      </div>
    </Pane>
  );
}
