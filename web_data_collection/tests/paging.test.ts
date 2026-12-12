import { describe, expect, it } from "vitest";
import { PAGE_ROWS, selectAll } from "@/lib/paging";

/** A fake table of `n` rows behind a server answering at most `cap` rows per request. */
function server(n: number, cap: number, withCount: boolean) {
  const calls: [number, number][] = [];
  const page = (from: number, to: number) => {
    calls.push([from, to]);
    const end = Math.min(to + 1, from + cap, n);
    const data = Array.from({ length: Math.max(0, end - from) }, (_, i) => from + i);
    return Promise.resolve({ data, error: null, count: withCount ? n : null });
  };
  return { page, calls };
}

describe("selectAll", () => {
  it("reads past 1000 rows", async () => {
    const { page, calls } = server(2500, 1000, true);
    const rows = await selectAll<number>(page);
    expect(rows).toEqual(Array.from({ length: 2500 }, (_, i) => i));
    expect(calls).toEqual([[0, 999], [1000, 1999], [2000, 2999]]);
  });

  it("loses nothing when the server caps responses below PAGE_ROWS", async () => {
    for (const withCount of [true, false]) {
      const { page } = server(1234, 250, withCount);
      const rows = await selectAll<number>(page);
      expect(rows).toHaveLength(1234);
      expect(new Set(rows).size).toBe(1234);
    }
  });

  it("stops after one request when the count says it has everything", async () => {
    const { page, calls } = server(546, 1000, true);
    expect(await selectAll<number>(page)).toHaveLength(546);
    expect(calls).toHaveLength(1);
  });

  it("without a count, reads until an empty page (or one shorter than the longest)", async () => {
    const { page, calls } = server(546, 1000, false);
    expect(await selectAll<number>(page)).toHaveLength(546);
    expect(calls).toEqual([[0, PAGE_ROWS - 1], [546, 546 + PAGE_ROWS - 1]]);
  });

  it("handles an empty table and throws on an error", async () => {
    expect(await selectAll<number>(server(0, 1000, false).page)).toEqual([]);
    await expect(
      selectAll(() => Promise.resolve({ data: null, error: { message: "no such table" } })),
    ).rejects.toThrow("no such table");
  });
});
