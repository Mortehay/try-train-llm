import type { DetectionBox, FrameItem, Prediction } from "../types";
import { Pane } from "./Pane";

function statusView(latest: Prediction | null): { cls: string; text: string } {
  if (!latest) return { cls: "text-[#888]", text: "—" };
  if (!latest.has_face) return { cls: "text-[#888]", text: "no face" };
  if (latest.is_me) return { cls: "text-[#7fdca0]", text: `ME ✓  ${(latest.confidence ?? 0).toFixed(2)}` };
  return { cls: "text-[#e88]", text: "not me" };
}

function boxStyle(b: DetectionBox): React.CSSProperties {
  const [x1, y1, x2, y2] = b.bbox;
  return {
    left: `${x1 * 100}%`,
    top: `${y1 * 100}%`,
    width: `${(x2 - x1) * 100}%`,
    height: `${(y2 - y1) * 100}%`,
  };
}

export function CameraPane({
  frame,
  latest,
}: {
  frame: FrameItem | null;
  latest: Prediction | null;
}) {
  const s = statusView(latest);
  const boxes = frame?.boxes ?? [];
  return (
    <Pane title="Camera">
      <div className="relative w-full">
        <img
          className="w-full bg-black rounded-[4px] block"
          alt="camera"
          src={frame && frame.jpeg_b64 ? `data:image/jpeg;base64,${frame.jpeg_b64}` : undefined}
        />
        {boxes.map((b, i) => (
          <div
            key={i}
            data-testid="detection-box"
            className="absolute border-2 border-[#3f6] rounded-[2px] pointer-events-none"
            style={boxStyle(b)}
          >
            <span className="absolute -top-[15px] left-0 text-[9px] leading-none bg-[#3f6] text-black px-[3px] py-[1px] rounded-[2px] whitespace-nowrap">
              {b.label} {Math.round(b.confidence * 100)}%
            </span>
          </div>
        ))}
      </div>
      <div className={`text-[20px] font-bold px-[10px] py-[8px] text-center ${s.cls}`}>
        {s.text}
      </div>
    </Pane>
  );
}
