// Walks ("experiment groups") on the client and the server: grouping the
// experiments list into walks, and a walk's GT rides on one recording's clock.
// Pure functions, no I/O (the rows come from lib/groups.ts).
import type { GroupGt, GroupRide, WalkListItem } from "@/lib/groupTypes";

export interface WalkNode<S> {
  walk: WalkListItem;
  /** The walk's sessions that are in the list, in the list's order. */
  sessions: S[];
}

export interface WalkTree<S> {
  /** In the order of each walk's first session in the list; walks none of
   * whose sessions are in the list are left out. */
  walks: WalkNode<S>[];
  /** Sessions in no walk, in the list's order. */
  ungrouped: S[];
}

/**
 * Sort a list of sessions (the visible ones, possibly filtered and sorted)
 * into walks. A walk takes the place of its first session in the list, so the
 * list's sort orders the walks too (newest first for "start, descending"). A
 * session hidden in the web app is simply not in the list, so a walk of hidden
 * sessions only disappears.
 */
export function groupIntoWalks<S extends { id: number }>(sessions: S[], walks: WalkListItem[]): WalkTree<S> {
  const walkOf = new Map<number, WalkListItem>();
  for (const w of walks) for (const id of w.sessionIds) walkOf.set(id, w);
  const nodes = new Map<string, WalkNode<S>>(); // insertion order = first session's place
  const ungrouped: S[] = [];
  for (const s of sessions) {
    const walk = walkOf.get(s.id);
    if (!walk) ungrouped.push(s);
    else if (nodes.has(walk.id)) nodes.get(walk.id)!.sessions.push(s);
    else nodes.set(walk.id, { walk, sessions: [s] });
  }
  return { walks: [...nodes.values()], ungrouped };
}

/**
 * How many phones recorded the walk: its sessions (only those in `visible`
 * when given), a duplicate-row pair (one recording uploaded as two sessions)
 * counted once.
 */
export function walkPhones(walk: Pick<WalkListItem, "sessionIds" | "duplicates">, visible?: Set<number>): number {
  const ids = visible ? walk.sessionIds.filter((id) => visible.has(id)) : walk.sessionIds;
  const present = new Set(ids);
  return ids.filter((id) => {
    const other = walk.duplicates?.[id];
    return other == null || !present.has(other) || id < other;
  }).length;
}

/**
 * Which rows of the walks tree are expanded. Without a filter, walks start
 * collapsed and the "not in a walk" bucket expanded (`openByDefault`). While
 * the filter box has text, every row shown starts expanded; when it is
 * cleared they fall back, except the ones the user opened or closed by hand
 * (clicks are remembered in `manual` whether filtering or not).
 */
export interface Expansion {
  manual: Readonly<Record<string, boolean>>;
  /** Rows opened or closed by hand while the current filter is on. */
  filtered: Readonly<Record<string, boolean>>;
}

export const NO_EXPANSION: Expansion = { manual: {}, filtered: {} };

export function isExpanded(e: Expansion, key: string, filtering: boolean, openByDefault = false): boolean {
  return filtering ? (e.filtered[key] ?? true) : (e.manual[key] ?? openByDefault);
}

/** The user opened or closed rows: one by a click, or the shown ones by expand / collapse all. */
export function setExpanded(e: Expansion, keys: string[], open: boolean, filtering: boolean): Expansion {
  const patch = Object.fromEntries(keys.map((k) => [k, open]));
  return { manual: { ...e.manual, ...patch }, filtered: filtering ? { ...e.filtered, ...patch } : e.filtered };
}

/** The filter box was emptied: rows the filter opened collapse again. */
export function endFilter(e: Expansion): Expansion {
  return { manual: e.manual, filtered: {} };
}

/** The flags the experiments list shows as chips, with their labels. */
export const WALK_CHIPS: { flag: string; label: string; title: string }[] = [
  { flag: "single", label: "single phone", title: "Recorded on one phone only" },
  { flag: "same_phone_twice", label: "split upload", title: "One recording was uploaded as two session rows" },
  { flag: "legacy", label: "old lab", title: "An old lab experiment (legacy import)" },
  { flag: "implausible_date", label: "wrong clock", title: "The phone's clock was wrong: the date is implausible" },
];

export function walkChips(walk: { flags: string[]; legacy: boolean }): { flag: string; label: string; title: string }[] {
  return WALK_CHIPS.filter((c) => (c.flag === "legacy" ? walk.legacy : walk.flags.includes(c.flag)));
}

/** Lower-cased text a filter box matches a walk on (id, building name, address). */
export function walkSearchText(walk: WalkListItem): string {
  return [walk.id, walk.building?.name, walk.building?.address].filter(Boolean).join(" ").toLowerCase();
}

export type RideSource = "floors" | "barometer";

/** Where a GT ride's height comes from: the plan's floors when it snapped to them, else the barometer. */
export function rideSource(r: Pick<GroupRide, "floor_match" | "to_floor">): RideSource {
  return r.floor_match && r.to_floor ? "floors" : "barometer";
}

/** One GT ride on one recording's clock. */
export interface WalkRideRow {
  /** 1-based number of the ride in the walk's GT (the same on every phone). */
  n: number;
  /** On the recording's own clock (Unix ms). */
  start_ms: number;
  end_ms: number;
  direction: "up" | "down";
  height_m: number;
  from_floor: string;
  to_floor: string;
  source: RideSource;
  phones: number;
  agree: number;
  snap_m: number | null;
  flagged: boolean;
}

/**
 * The walk's GT rides on one session's clock, earliest first. A ride missing
 * from the session's intervals (the recording started or stopped during it)
 * is left out.
 */
export function walkRidesOnSession(gt: GroupGt | null | undefined, sessionId: number): WalkRideRow[] {
  const rows: WalkRideRow[] = [];
  (gt?.rides ?? []).forEach((r, i) => {
    const iv = r.intervals?.[String(sessionId)];
    if (!Array.isArray(iv) || iv.length !== 2 || !Number.isFinite(iv[0]) || !Number.isFinite(iv[1])) return;
    rows.push({
      n: i + 1,
      start_ms: iv[0],
      end_ms: iv[1],
      direction: r.direction,
      height_m: r.height_m,
      from_floor: r.from_floor ?? "",
      to_floor: r.to_floor ?? "",
      source: rideSource(r),
      phones: r.phones,
      agree: r.agree,
      snap_m: r.snap_m ?? null,
      flagged: Boolean(r.flagged),
    });
  });
  return rows.sort((a, b) => a.start_ms - b.start_ms);
}

/** A member as the research record lists it (`data.group.members`): for showing hidden sessions. */
export interface RecordMember {
  id: number;
  username: string | null;
  device_model: string | null;
  start_ms: number | null;
}

/** The members of a walk's research record (`shaft_groups.data`), by session id; tolerant of any shape. */
export function recordMembers(data: Record<string, unknown> | null | undefined): Map<number, RecordMember> {
  const group = data?.group as { members?: unknown } | undefined;
  const out = new Map<number, RecordMember>();
  if (!Array.isArray(group?.members)) return out;
  for (const m of group.members as Record<string, unknown>[]) {
    if (typeof m?.id !== "number") continue;
    out.set(m.id, {
      id: m.id,
      username: typeof m.username === "string" ? m.username : null,
      device_model: typeof m.device_model === "string" ? m.device_model : null,
      start_ms: typeof m.start_ms === "number" ? m.start_ms : null,
    });
  }
  return out;
}
