import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { GalleryStrip } from "../GalleryStrip";
import type { DetectionItem } from "../../types";

function det(over: Partial<DetectionItem> = {}): DetectionItem {
  return { type: "detection", ts: 1, source: "recognizer", jpeg_b64: "AAA",
           description: "a person", confidence: 0.82, ...over };
}

describe("GalleryStrip", () => {
  it("renders a detection card with thumbnail and description", () => {
    render(<GalleryStrip detections={[det()]} />);
    expect(screen.getByAltText(/detection/i)).toHaveAttribute(
      "src", "data:image/jpeg;base64,AAA");
    expect(screen.getByText("a person")).toBeInTheDocument();
  });

  it("shows an em dash for a detection with no description", () => {
    render(<GalleryStrip detections={[det({ description: null })]} />);
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("shows a placeholder when there are no detections", () => {
    render(<GalleryStrip detections={[]} />);
    expect(screen.getByText(/no detections yet/i)).toBeInTheDocument();
  });
});
