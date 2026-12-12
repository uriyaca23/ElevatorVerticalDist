import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { readJson } from "@/lib/readJson";

describe("readJson", () => {
  const value = { t0_ms: 1, series: [1, 2, 3], note: "שלום" };
  it("reads plain JSON", async () => {
    expect(await readJson(new Response(JSON.stringify(value)))).toEqual(value);
  });
  it("reads a gzipped body, whatever the headers say", async () => {
    const body = gzipSync(JSON.stringify(value));
    expect(await readJson(new Response(body, { headers: { "Content-Type": "application/octet-stream" } }))).toEqual(value);
    expect(await readJson(new Response(body, { headers: { "Content-Type": "application/json" } }))).toEqual(value);
  });
  it("reads a plain JSON error body", async () => {
    expect(await readJson(new Response(JSON.stringify({ error: "x" }), { status: 502 }))).toEqual({ error: "x" });
  });
});
