import { describe, expect, it } from "vitest";
import type { GroupGt, GroupRide, WalkListItem } from "@/lib/groupTypes";
import {
  endFilter,
  groupIntoWalks,
  isExpanded,
  NO_EXPANSION,
  recordMembers,
  setExpanded,
  rideSource,
  walkChips,
  walkPhones,
  walkRidesOnSession,
  walkSearchText,
} from "@/lib/walks";

// Fixtures follow the research repo's records
// (pyramidElevatorApp/data/localData/workspace/groups/<gid>.json) as the
// experiment-groups push writes them to shaft_groups / shaft_group_members.

const LAMDAN = {
  id: "beersheva-lamdan-15",
  name: "יצחק למדן 15 (מגדל מגורים, 27 קומות) / Yitzhak Lamdan 15 residential tower",
  address: "יצחק למדן 15, שכונה ב', באר שבע (Yitzhak Lamdan St 15, Shchuna Bet, Be'er Sheva)",
};

function walk(w: Partial<WalkListItem> & Pick<WalkListItem, "id" | "start_ms" | "end_ms" | "sessionIds">): WalkListItem {
  return {
    legacy: false,
    flags: [],
    duplicates: {},
    building: null,
    temperature_c: null,
    start_floor: null,
    gt_status: "done",
    rides: 0,
    ...w,
  };
}

// 4 phones, 11 Nov 2026.
const W118 = walk({
  id: "g20261111-1347-118",
  start_ms: 1794397672265,
  end_ms: 1794398326391,
  sessionIds: [118, 119, 120, 123],
  building: LAMDAN,
  temperature_c: 24.2,
  start_floor: "Floor 1",
  gt_status: "flagged",
  rides: 5,
});
// 59 and 62 are the same recording uploaded as two rows.
const W51 = walk({
  id: "g20261108-1454-51",
  start_ms: 1794142499853,
  end_ms: 1794143291194,
  sessionIds: [59, 62, 372, 53, 51],
  duplicates: { 59: 62, 62: 59 },
  flags: ["same_phone_twice"],
  building: LAMDAN,
  temperature_c: 20.66,
  start_floor: "Ground Floor",
  rides: 5,
});
// Every session of it is soft-deleted in the web app.
const W277 = walk({
  id: "g20261116-1159-277",
  start_ms: 1794823173470,
  end_ms: 1794823572609,
  sessionIds: [277, 283, 291],
  flags: ["deleted_in_web_app"],
  temperature_c: 23.33,
  start_floor: "",
  gt_status: "failed",
});
// Old lab experiment.
const W16 = walk({
  id: "g20260415-1149-16",
  start_ms: 1776242945790,
  end_ms: 1776246147802,
  legacy: true,
  sessionIds: [19, 29, 28, 16],
  flags: ["duplicate_sensor_data"],
  building: { id: "raanana-hatidhar-2-prima-millennium", name: "מלון פרימה מילניום", address: "התדהר 2, רעננה" },
  gt_status: "flagged",
  rides: 9,
});
// One phone whose clock said 2022.
const W163 = walk({
  id: "g20220903-1343-163",
  start_ms: 1662201786300,
  end_ms: 1662205887969,
  sessionIds: [163],
  flags: ["gt_not_snapped", "implausible_date", "location_from_neighbours", "single"],
  gt_status: "flagged",
  rides: 5,
});
const WALKS = [W51, W16, W277, W163, W118];

describe("groupIntoWalks", () => {
  // Visible sessions in the experiments table's order (277, 283, 291 are deleted;
  // 900 and 901 are in no walk).
  const sessions = [901, 123, 120, 119, 118, 900, 51, 53, 372, 62, 59, 16, 28, 29, 19, 163].map((id) => ({ id }));

  it("orders walks by their first session in the list (newest first when sorted by start, descending)", () => {
    const tree = groupIntoWalks(sessions, WALKS);
    expect(tree.walks.map((n) => n.walk.id)).toEqual([W118.id, W51.id, W16.id, W163.id]);
    expect(tree.walks[0].sessions.map((s) => s.id)).toEqual([123, 120, 119, 118]);
    expect(tree.walks[1].sessions.map((s) => s.id)).toEqual([51, 53, 372, 62, 59]);
  });

  it("follows the list's sort: oldest walks first for start ascending", () => {
    const tree = groupIntoWalks([...sessions].reverse(), WALKS);
    expect(tree.walks.map((n) => n.walk.id)).toEqual([W163.id, W16.id, W51.id, W118.id]);
    expect(tree.walks[3].sessions.map((s) => s.id)).toEqual([118, 119, 120, 123]);
  });

  it("puts a walk where its first session falls when sorted by another column", () => {
    // e.g. sorted by status: one approved session of W16 first, the rest of it later.
    const bystatus = [29, 118, 900, 51, 16, 28, 19, 119].map((id) => ({ id }));
    const tree = groupIntoWalks(bystatus, WALKS);
    expect(tree.walks.map((n) => [n.walk.id, n.sessions.map((s) => s.id)])).toEqual([
      [W16.id, [29, 16, 28, 19]],
      [W118.id, [118, 119]],
      [W51.id, [51]],
    ]);
  });

  it("leaves out a walk whose sessions are all hidden", () => {
    const tree = groupIntoWalks(sessions, WALKS);
    expect(tree.walks.find((n) => n.walk.id === W277.id)).toBeUndefined();
  });

  it("collects sessions in no walk, in the list's order", () => {
    expect(groupIntoWalks(sessions, WALKS).ungrouped.map((s) => s.id)).toEqual([901, 900]);
  });

  it("shows only the listed sessions of a partly hidden or filtered walk", () => {
    const tree = groupIntoWalks([{ id: 119 }, { id: 900 }], WALKS);
    expect(tree.walks.map((n) => [n.walk.id, n.sessions.map((s) => s.id)])).toEqual([[W118.id, [119]]]);
    expect(tree.ungrouped.map((s) => s.id)).toEqual([900]);
  });

  it("handles no walks and no sessions", () => {
    expect(groupIntoWalks(sessions, []).ungrouped).toHaveLength(sessions.length);
    expect(groupIntoWalks([], WALKS)).toEqual({ walks: [], ungrouped: [] });
  });
});

describe("expansion", () => {
  const W = "g20261111-1347-118";
  const U = "ungrouped";

  it("starts walks collapsed and the ungrouped bucket expanded", () => {
    expect(isExpanded(NO_EXPANSION, W, false)).toBe(false);
    expect(isExpanded(NO_EXPANSION, U, false, true)).toBe(true);
  });

  it("expands every row while filtering, and collapses them again when the filter is cleared", () => {
    expect(isExpanded(NO_EXPANSION, W, true)).toBe(true);
    expect(isExpanded(endFilter(NO_EXPANSION), W, false)).toBe(false);
  });

  it("remembers clicks made outside the filter", () => {
    const e = setExpanded(NO_EXPANSION, [W], true, false);
    expect(isExpanded(e, W, false)).toBe(true);
    const closed = setExpanded(NO_EXPANSION, [U], false, false);
    expect(isExpanded(closed, U, false, true)).toBe(false);
    expect(isExpanded(closed, U, true, true)).toBe(true); // a filter opens it anyway
  });

  it("keeps a walk expanded by hand during a filter after the filter is cleared", () => {
    let e = setExpanded(NO_EXPANSION, [W], false, true); // collapsed while filtering
    expect(isExpanded(e, W, true)).toBe(false);
    e = setExpanded(e, [W], true, true); // expanded again by hand
    e = endFilter(e);
    expect(isExpanded(e, W, false)).toBe(true);
    expect(isExpanded(e, "g20261108-1454-51", false)).toBe(false); // opened only by the filter
  });

  it("applies expand / collapse all to the rows given", () => {
    const e = setExpanded(NO_EXPANSION, [W, U], false, true);
    expect(isExpanded(e, W, true)).toBe(false);
    expect(isExpanded(endFilter(e), U, false, true)).toBe(false);
  });
});

describe("walkPhones", () => {
  it("counts a duplicate-row pair once", () => {
    expect(walkPhones(W51)).toBe(4);
    expect(walkPhones(W118)).toBe(4);
  });

  it("counts only visible sessions when given", () => {
    expect(walkPhones(W118, new Set([118, 119, 123]))).toBe(3);
    // One row of the pair hidden: the other still is that phone.
    expect(walkPhones(W51, new Set([59, 372, 53, 51]))).toBe(4);
    expect(walkPhones(W277, new Set([1, 2]))).toBe(0);
  });
});

describe("walkChips", () => {
  it("shows single phone, split upload, old lab and wrong clock only", () => {
    expect(walkChips(W51).map((c) => c.label)).toEqual(["split upload"]);
    expect(walkChips(W16).map((c) => c.label)).toEqual(["old lab"]);
    expect(walkChips(W163).map((c) => c.label)).toEqual(["single phone", "wrong clock"]);
    expect(walkChips(W118)).toEqual([]);
  });
});

describe("walkSearchText", () => {
  it("matches on the id, building name and address", () => {
    expect(walkSearchText(W118)).toContain("g20261111-1347-118");
    expect(walkSearchText(W118)).toContain("yitzhak lamdan");
    expect(walkSearchText(W118)).toContain("שכונה ב'");
    expect(walkSearchText(W277)).toBe("g20261116-1159-277");
  });
});

// g20261109-1601-101: 105's recording stopped during the last ride.
const GT_101: GroupGt = {
  made_at: "2026-12-07T15:20:51+0200",
  building: null,
  plan: null,
  snapped: false,
  start_floor: "",
  start_floor_source: "no floors",
  temperature_c: 15.61,
  gaps_walked: true,
  reference: 101,
  offsets_ms: { "101": 0, "103": 25, "105": -240, "115": -454 },
  rides: [
    {
      start_ms: 1794233214974, end_ms: 1794233228191, direction: "up", height_m: 3.06, from_floor: "", to_floor: "",
      phones: 4, agree: 4, snap_m: null, floor_match: false, flagged: false,
      intervals: {
        "103": [1794233214869, 1794233228167], "105": [1794233214998, 1794233228000],
        "101": [1794233213890, 1794233228891], "115": [1794233214649, 1794233227643],
      },
    },
    {
      start_ms: 1794233252518, end_ms: 1794233266616, direction: "down", height_m: -6.12, from_floor: "", to_floor: "",
      phones: 4, agree: 4, snap_m: null, floor_match: false, flagged: false,
      intervals: {
        "103": [1794233252568, 1794233266461], "105": [1794233251802, 1794233266502],
        "101": [1794233252492, 1794233266792], "115": [1794233252139, 1794233266036],
      },
    },
    {
      start_ms: 1794233269266, end_ms: 1794233283541, direction: "up", height_m: 6.26, from_floor: "", to_floor: "",
      phones: 4, agree: 4, snap_m: null, floor_match: false, flagged: false,
      intervals: {
        "103": [1794233269062, 1794233283567], "105": [1794233269002, 1794233283300],
        "101": [1794233269290, 1794233283493], "115": [1794233268843, 1794233283235],
      },
    },
    {
      start_ms: 1794233306336, end_ms: 1794233321648, direction: "down", height_m: -2.98, from_floor: "", to_floor: "",
      phones: 3, agree: 4, snap_m: null, floor_match: false, flagged: false,
      intervals: {
        "103": [1794233306361, 1794233322257], "101": [1794233306489, 1794233321591],
        "115": [1794233305238, 1794233321194],
      },
    },
  ],
  dropped: ["16:08:26 down -2.98 m: not in 105's GT, its recording stopped during the ride"],
  notes: [],
};

// Two rides of g20261111-1347-118 (snapped to the plan's floors; the second is off by 1.57 m).
const SNAPPED: GroupRide[] = [
  {
    start_ms: 1794397932994, end_ms: 1794397974736, direction: "up", height_m: 78.2, from_floor: "Ground Floor",
    to_floor: "Floor 24", phones: 4, agree: 4, snap_m: 0.66, floor_match: true, flagged: false,
    intervals: { "118": [1794397932814, 1794397975014], "119": [1794397931491, 1794397973193] },
  },
  {
    start_ms: 1794398152780, end_ms: 1794398169640, direction: "down", height_m: -17.48, from_floor: "Floor 8",
    to_floor: "Floor 2", phones: 4, agree: 4, snap_m: 1.57, floor_match: false, flagged: true,
    intervals: { "118": [1794398152811, 1794398169607], "119": [1794398151287, 1794398168104] },
  },
];

describe("walkRidesOnSession", () => {
  it("puts the rides on the session's own clock", () => {
    const rows = walkRidesOnSession(GT_101, 115);
    expect(rows.map((r) => [r.n, r.start_ms, r.end_ms])).toEqual([
      [1, 1794233214649, 1794233227643],
      [2, 1794233252139, 1794233266036],
      [3, 1794233268843, 1794233283235],
      [4, 1794233305238, 1794233321194],
    ]);
    expect(rows[3]).toMatchObject({ direction: "down", height_m: -2.98, phones: 3, agree: 4, source: "barometer", snap_m: null });
  });

  it("leaves out a ride missing from the session's intervals", () => {
    expect(walkRidesOnSession(GT_101, 105).map((r) => r.n)).toEqual([1, 2, 3]);
  });

  it("returns nothing for a session in none of the rides, or no GT", () => {
    expect(walkRidesOnSession(GT_101, 999)).toEqual([]);
    expect(walkRidesOnSession(null, 101)).toEqual([]);
    expect(walkRidesOnSession({ ...GT_101, rides: [] }, 101)).toEqual([]);
  });

  it("says where each height comes from", () => {
    const gt = { ...GT_101, rides: SNAPPED };
    expect(walkRidesOnSession(gt, 119)).toEqual([
      {
        n: 1, start_ms: 1794397931491, end_ms: 1794397973193, direction: "up", height_m: 78.2,
        from_floor: "Ground Floor", to_floor: "Floor 24", source: "floors", phones: 4, agree: 4, snap_m: 0.66,
        flagged: false,
      },
      {
        n: 2, start_ms: 1794398151287, end_ms: 1794398168104, direction: "down", height_m: -17.48,
        from_floor: "Floor 8", to_floor: "Floor 2", source: "barometer", phones: 4, agree: 4, snap_m: 1.57,
        flagged: true,
      },
    ]);
  });
});

describe("rideSource", () => {
  it("is floors only for a floor match with a target floor", () => {
    expect(rideSource({ floor_match: true, to_floor: "Floor 9" })).toBe("floors");
    expect(rideSource({ floor_match: true, to_floor: "" })).toBe("barometer");
    expect(rideSource({ floor_match: false, to_floor: "Floor 2" })).toBe("barometer");
  });
});

describe("recordMembers", () => {
  it("reads the members of the research record", () => {
    const data = {
      group: {
        id: "g20261108-1454-51",
        members: [
          { id: 59, device: "11ed7c38ad66a9bd", device_model: "SM-G973F", username: "shaft-6", start_ms: 1794142499853 },
          { id: 62, device: "11ed7c38ad66a9bd", device_model: "SM-G973F", username: "shaft-6", start_ms: 1794142499853 },
        ],
      },
    };
    const m = recordMembers(data);
    expect([...m.keys()]).toEqual([59, 62]);
    expect(m.get(62)).toEqual({ id: 62, username: "shaft-6", device_model: "SM-G973F", start_ms: 1794142499853 });
  });

  it("tolerates a record without members", () => {
    expect(recordMembers({}).size).toBe(0);
    expect(recordMembers(null).size).toBe(0);
    expect(recordMembers({ group: { members: "x" } }).size).toBe(0);
  });
});
