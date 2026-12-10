// Experiment groups: one walk recorded by several phones at once is several
// sessions. The Python step pyramidElevatorApp/data/experimentGroups writes
// each session's GT rides with the group in the label description:
//   "experiment-groups g20261122-1553-412 · Floor 3→Floor 7 · 4/4 phones"
// Shared by server and client code (no server-only imports here).
import { deviceName } from "@/lib/format";
import type { SessionListItem } from "@/lib/types";

export const GROUP_SOURCE = "experiment-groups";

const GROUP_RE = /^experiment-groups (\S+) ·/;

/** The group id in a label description, or null if the label is not from experiment-groups. */
export function parseGroupId(description: string | null | undefined): string | null {
  return description?.match(GROUP_RE)?.[1] ?? null;
}

export interface SessionGroup {
  id: string;
  /** Not-deleted sessions of the group, in the order given. */
  members: SessionListItem[];
}

/** Earliest start / latest end over the members (ISO strings), for the group header. */
export function groupSpan(g: SessionGroup): { start: string | null; end: string | null } {
  const starts = g.members.map((m) => m.start_time).filter((t): t is string => !!t).sort();
  const ends = g.members.map((m) => m.end_time).filter((t): t is string => !!t).sort();
  return { start: starts[0] ?? null, end: ends.at(-1) ?? null };
}

/** The building, when the members' recording settings name one (legacy imports only). */
export function groupBuilding(g: SessionGroup): string | null {
  const names = new Set(g.members.map((m) => m.recording_settings?.location?.trim()).filter(Boolean));
  return names.size === 1 ? [...names][0]! : null;
}

export function memberSummary(m: SessionListItem): string {
  return `${deviceName(m)} (${m.label_count} ride${m.label_count === 1 ? "" : "s"})`;
}

/** Sessions by group id; sessions without a group are left out. */
export function groupsById(sessions: SessionListItem[]): Map<string, SessionGroup> {
  const out = new Map<string, SessionGroup>();
  for (const s of sessions) {
    if (!s.group_id) continue;
    const g = out.get(s.group_id) ?? { id: s.group_id, members: [] };
    g.members.push(s);
    out.set(s.group_id, g);
  }
  return out;
}

export type ListBlock = { group: SessionGroup | null; rows: SessionListItem[] };

/**
 * Lay already-sorted rows out as blocks: each group gathers its rows at the
 * place of its first row (so groups sort by their best member and members
 * keep the sort inside); a session without a group is a block of its own.
 */
export function blocksOf(sortedRows: SessionListItem[], groups: Map<string, SessionGroup>): ListBlock[] {
  const blocks: ListBlock[] = [];
  const byGroup = new Map<string, ListBlock>();
  for (const s of sortedRows) {
    const group = s.group_id ? groups.get(s.group_id) : undefined;
    if (!group) {
      blocks.push({ group: null, rows: [s] });
      continue;
    }
    let block = byGroup.get(group.id);
    if (!block) {
      block = { group, rows: [] };
      byGroup.set(group.id, block);
      blocks.push(block);
    }
    block.rows.push(s);
  }
  return blocks;
}
