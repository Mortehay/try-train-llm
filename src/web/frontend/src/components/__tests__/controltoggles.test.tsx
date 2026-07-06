import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ControlToggles } from "../ControlToggles";
import type { ServiceHealth } from "../../health";

function rec(over: Partial<ServiceHealth> = {}): ServiceHealth {
  return { name: "recognizer", up: true, capture: false, recognize: false, ...over };
}

describe("ControlToggles", () => {
  it("reflects capture/recognize from health state", () => {
    render(<ControlToggles recognizer={rec({ capture: true })} postControl={vi.fn()} />);
    expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByLabelText("AI Recognizer")).toHaveAttribute("aria-pressed", "false");
  });

  it("disables the AI Recognizer switch when capture is off", () => {
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={vi.fn()} />);
    expect(screen.getByLabelText("AI Recognizer")).toBeDisabled();
  });

  it("posts the flipped field and optimistically updates on click", async () => {
    const postControl = vi.fn(async () => ({
      capture: true, recognize: false, detect: false, learn: false,
    }));
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    fireEvent.click(screen.getByLabelText("Video Capture"));
    expect(postControl).toHaveBeenCalledWith({ capture: true });
    await waitFor(() =>
      expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "true"));
  });

  it("reverts the optimistic state when the post fails", async () => {
    const postControl = vi.fn(async () => {
      throw new Error("502");
    });
    render(<ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    fireEvent.click(screen.getByLabelText("Video Capture"));
    await waitFor(() =>
      expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "false"));
  });

  it("clears the optimistic override once the health poll catches up", async () => {
    const postControl = vi.fn(async () => ({
      capture: true, recognize: false, detect: false, learn: false,
    }));
    const { rerender } = render(
      <ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    fireEvent.click(screen.getByLabelText("Video Capture"));
    await waitFor(() =>
      expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "true"));
    // health poll now reports capture on -> pending should clear and health drives
    rerender(<ControlToggles recognizer={rec({ capture: true })} postControl={postControl} />);
    // a later health update back to off must be honored (proves pending was cleared)
    rerender(<ControlToggles recognizer={rec({ capture: false })} postControl={postControl} />);
    expect(screen.getByLabelText("Video Capture")).toHaveAttribute("aria-pressed", "false");
  });

  it("renders an Object detection switch, disabled when capture is off", () => {
    render(<ControlToggles recognizer={{ name: "recognizer", up: true, capture: false }}
                           postControl={vi.fn(async () => ({
                             capture: false, recognize: false, detect: false, learn: false,
                           }))} />);
    const t = screen.getByRole("button", { name: "Object detection" });
    expect(t).toBeDisabled();
  });

  it("posts {detect} when the Object detection switch is clicked", async () => {
    const postControl = vi.fn(async () => ({
      capture: true, recognize: false, detect: true, learn: false,
    }));
    render(<ControlToggles recognizer={{ name: "recognizer", up: true, capture: true, detect: false }}
                           postControl={postControl} />);
    screen.getByRole("button", { name: "Object detection" }).click();
    expect(postControl).toHaveBeenCalledWith({ detect: true });
  });

  it("disables the learn toggle when recognition is off", () => {
    render(
      <ControlToggles
        recognizer={{ name: "recognizer", up: true, capture: true,
          recognize: false, learn: false } as ServiceHealth}
        postControl={async (p) => ({ capture: true, recognize: false,
          detect: false, learn: false, ...p })}
      />,
    );
    expect(screen.getByRole("button", { name: "Adaptive learning" })).toBeDisabled();
  });
});
