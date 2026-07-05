import type { ReactNode, Ref } from "react";

export function Pane({
  title,
  children,
  bodyRef,
  controls,
}: {
  title: string;
  children: ReactNode;
  bodyRef?: Ref<HTMLDivElement>;
  controls?: ReactNode;
}) {
  return (
    <div className="bg-[#1b1b1b] border border-[#303030] rounded-[8px] flex flex-col overflow-hidden">
      <h2 className="text-xs uppercase tracking-[.05em] m-0 px-[10px] py-[8px] text-[#999] border-b border-[#2a2a2a]">
        {title}
      </h2>
      {controls ? (
        <div className="px-[10px] py-[6px] border-b border-[#2a2a2a]">{controls}</div>
      ) : null}
      <div ref={bodyRef} className="overflow-auto px-[10px] py-[8px] text-[13px]">
        {children}
      </div>
    </div>
  );
}
