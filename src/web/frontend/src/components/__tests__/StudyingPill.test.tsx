import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import { StudyingPill } from "../StudyingPill";
import type { LearningItem } from "../../types";

const base: LearningItem = {
  type: "learning", ts: 0, source: "recognizer", learn_enabled: true,
  studying: false, pending: [], negatives: 0,
  learned: { gallery_size: 1, committed: 0, metric: 0, has_learned_file: false },
};

describe("StudyingPill", () => {
  it("renders nothing when learning is off", () => {
    const { container } = render(
      <StudyingPill learning={{ ...base, learn_enabled: false }} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("shows pending count and studying state", () => {
    render(<StudyingPill learning={{
      ...base, studying: true,
      pending: [{ id: "s1", thumb: "x", confidence: 0.9, novelty: 0.2 }],
    }} />);
    expect(screen.getByRole("status", { name: "studying" })).toHaveTextContent("1");
  });
});
