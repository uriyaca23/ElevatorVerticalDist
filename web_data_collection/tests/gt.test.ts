import { describe, expect, it, vi } from "vitest";
vi.mock("server-only", () => ({}));
vi.mock("@/lib/clients/firebase", () => ({ bucket: () => null }));
const { parseGtCsv } = await import("@/lib/sensors");

describe("parseGtCsv", () => {
  it("parses the app's ground-truth file", () => {
    const gt = parseGtCsv(
      '"start_timestamp","end_timestamp","label"\n' +
        '"2026-11-25T15:21:29.785+0200","2026-11-25T15:21:31.260+0200","outdoor"\n' +
        '"2026-11-25T15:21:28.760+0200","2026-11-25T15:21:29.785+0200","indoor"\n',
    );
    expect(gt).toEqual([
      { start_ms: Date.parse("2026-11-25T13:21:28.760Z"), end_ms: Date.parse("2026-11-25T13:21:29.785Z"), label: "indoor" },
      { start_ms: Date.parse("2026-11-25T13:21:29.785Z"), end_ms: Date.parse("2026-11-25T13:21:31.260Z"), label: "outdoor" },
    ]);
  });
  it("rejects a file without the expected columns", () => {
    expect(() => parseGtCsv("a,b\n1,2")).toThrow(/start_timestamp/);
  });
});
