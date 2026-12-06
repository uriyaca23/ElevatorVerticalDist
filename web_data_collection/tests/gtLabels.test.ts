import { describe, expect, it } from "vitest";
import { gtLabelsAt } from "@/lib/gt";

describe("gtLabelsAt", () => {
  const gt = [
    { start_ms: 100, end_ms: 200, label: "outdoor" },
    { start_ms: 0, end_ms: 100, label: "indoor" },
    { start_ms: 300, end_ms: 400, label: "indoor" },
  ];
  it("labels each time by the interval covering it, null in gaps", () => {
    expect(gtLabelsAt(gt, [-5, 0, 50, 100, 150, 250, 300, 400, 401])).toEqual([
      null, "indoor", "indoor", "outdoor", "outdoor", null, "indoor", "indoor", null,
    ]);
  });
  it("handles no ground truth", () => {
    expect(gtLabelsAt([], [1, 2])).toEqual([null, null]);
  });
});
