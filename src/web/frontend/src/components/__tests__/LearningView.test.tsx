import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { LearningView } from "../LearningView";
import type { LearningItem } from "../../types";

const learning: LearningItem = {
  type: "learning", ts: 0, source: "recognizer", learn_enabled: true, studying: false,
  pending: [
    { id: "s1", thumb: "AAAA", confidence: 0.91, novelty: 0.22 },
    { id: "s2", thumb: "BBBB", confidence: 0.88, novelty: 0.31 },
  ],
  negatives: 5,
  learned: { gallery_size: 4, committed: 2, metric: 0.83, has_learned_file: true },
};

describe("LearningView", () => {
  it("renders pending thumbnails and learned stats", () => {
    render(<LearningView learning={learning} onReject={() => {}} onCommit={() => {}}
                         onDiscardAll={() => {}} />);
    expect(screen.getAllByRole("img")).toHaveLength(2);
    expect(screen.getByText(/gallery: 4/i)).toBeInTheDocument();
    expect(screen.getByText(/committed: 2/i)).toBeInTheDocument();
  });

  it("rejects a single candidate and commits the kept ids", () => {
    const onReject = vi.fn();
    const onCommit = vi.fn();
    render(<LearningView learning={learning} onReject={onReject} onCommit={onCommit}
                         onDiscardAll={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "reject" })[0]);
    expect(onReject).toHaveBeenCalledWith("s1");
    fireEvent.click(screen.getByRole("button", { name: /commit/i }));
    expect(onCommit).toHaveBeenCalledWith(["s1", "s2"]);
  });

  it("shows an idle message with no pending", () => {
    render(<LearningView learning={{ ...learning, pending: [] }} onReject={() => {}}
                         onCommit={() => {}} onDiscardAll={() => {}} />);
    expect(screen.getByText(/no candidates/i)).toBeInTheDocument();
  });
});
