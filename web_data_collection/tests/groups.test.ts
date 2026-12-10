import { describe, expect, it } from "vitest";
import { blocksOf, groupBuilding, groupsById, parseGroupId } from "@/lib/groups";
import type { SessionListItem } from "@/lib/types";

describe("parseGroupId", () => {
  it("reads the group from experiment-groups GT descriptions", () => {
    expect(parseGroupId("experiment-groups g20261122-1553-412 · barometer Δh, not snapped · 3/4 phones")).toBe(
      "g20261122-1553-412",
    );
    expect(parseGroupId("experiment-groups g20260415-1506-14 · Floor 3→Floor 7 · 4/4 phones · gt-review split")).toBe(
      "g20260415-1506-14",
    );
  });

  it("ignores other labels", () => {
    expect(parseGroupId(null)).toBeNull();
    expect(parseGroupId("")).toBeNull();
    expect(parseGroupId("hand label")).toBeNull();
    expect(parseGroupId("see experiment-groups g1 · x")).toBeNull();
  });
});

const session = (id: number, group_id: string | null, location?: string) =>
  ({ id, group_id, label_count: 0, approved_at: null, recording_settings: location ? { location } : null }) as SessionListItem;

describe("blocksOf", () => {
  it("gathers each group at its first row and keeps ungrouped sessions as single blocks", () => {
    const sorted = [session(1, "a"), session(2, null), session(3, "b"), session(4, "a"), session(5, "b")];
    const blocks = blocksOf(sorted, groupsById(sorted));
    expect(blocks.map((b) => [b.group?.id ?? null, b.rows.map((r) => r.id)])).toEqual([
      ["a", [1, 4]],
      [null, [2]],
      ["b", [3, 5]],
    ]);
  });

  it("treats a session whose group is unknown as ungrouped", () => {
    expect(blocksOf([session(1, "a")], new Map())).toEqual([{ group: null, rows: [session(1, "a")] }]);
  });
});

describe("groupBuilding", () => {
  it("names the building only when the members agree", () => {
    expect(groupBuilding({ id: "a", members: [session(1, "a", "X"), session(2, "a", "X"), session(3, "a")] })).toBe("X");
    expect(groupBuilding({ id: "a", members: [session(1, "a", "X"), session(2, "a", "Y")] })).toBeNull();
    expect(groupBuilding({ id: "a", members: [session(1, "a")] })).toBeNull();
  });
});
