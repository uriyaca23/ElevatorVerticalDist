import { describe, expect, it } from "vitest";
import { noiseName, noiseTypesText, summarizeNoise } from "@/lib/noise";

const row = (ms: number, label: string, kind?: string) => ({ start_ms: ms, end_ms: ms, label, ...(kind ? { kind } : {}) });

describe("summarizeNoise", () => {
  it("counts only disturbance rows, by type, in time order", () => {
    const n = summarizeNoise([
      { start_ms: 0, end_ms: 100, label: "indoor", kind: "environment" },
      row(50, "rotation_in_elevator", "disturbance"),
      row(20, "taken_out_of_pocket", "disturbance"),
      row(70, "rotation_in_elevator", "disturbance"),
    ]);
    expect(n.count).toBe(3);
    expect(n.types).toEqual({ rotation_in_elevator: 2, taken_out_of_pocket: 1 });
    expect(n.events.map((e) => e.ms)).toEqual([20, 50, 70]);
    expect(noiseTypesText(n)).toBe("Taken out of pocket, Rotation in elevator ×2");
  });
  it("a GT file with environment rows only (or old rows without kind) is clean", () => {
    expect(summarizeNoise([{ start_ms: 0, end_ms: 9, label: "indoor", kind: "environment" }, { start_ms: 9, end_ms: 12, label: "outdoor" }]).count).toBe(0);
    expect(summarizeNoise([]).count).toBe(0);
  });
  it("names a type the app adds later from its id", () => {
    expect(noiseName("phone_dropped")).toBe("Phone dropped");
  });
});
