import "server-only";
import { selectAll, supabase } from "@/lib/clients/supabase";
import type { Experiment, WalkTables } from "@/lib/experiments";
import type {
  BuildingRow,
  GroupMemberRow,
  GroupRow,
  PlanRow,
  WalkDetail,
  WalkListItem,
  WalkMember,
} from "@/lib/groupTypes";

// Walks ("experiment groups") are written by the research repo's
// experiment-groups push into the tables of
// supabase/migrations/20261208120000_shaft_groups.sql. Until that migration is
// applied (or without the service key) they are unreadable: any error reading
// them means "no walks", the way lib/sessions.ts treats a missing labels table.
// Reads use retry(false): a missing table answers 503, which supabase-js would
// otherwise retry with backoff for 10–30 s (see lib/review.ts).

type GroupListRow = Pick<
  GroupRow,
  "id" | "start_ms" | "end_ms" | "legacy" | "flags" | "building_id" | "temperature_c" | "start_floor" | "gt_status" | "ride_count"
>;

const GROUP_LIST_COLUMNS = "id,start_ms,end_ms,legacy,flags,building_id,temperature_c,start_floor,gt_status,ride_count";

/** Every walk with its sessions (by session id, hidden ones included); [] when there are none. */
export async function listWalks(exp: Experiment): Promise<WalkListItem[]> {
  const t = exp.walks;
  if (!t) return [];
  const db = supabase();
  let groups: GroupListRow[];
  let members: Pick<GroupMemberRow, "session_id" | "group_id" | "duplicate_of">[];
  let buildings: Pick<BuildingRow, "id" | "name" | "address">[];
  try {
    [groups, members, buildings] = await Promise.all([
      selectAll<GroupListRow>((from, to) =>
        db.from(t.groups).select(GROUP_LIST_COLUMNS, { count: "exact" }).order("id").range(from, to).retry(false),
      ),
      selectAll<Pick<GroupMemberRow, "session_id" | "group_id" | "duplicate_of">>((from, to) =>
        db
          .from(t.members)
          .select("session_id,group_id,duplicate_of", { count: "exact" })
          .order("session_id")
          .range(from, to)
          .retry(false),
      ),
      selectAll<Pick<BuildingRow, "id" | "name" | "address">>((from, to) =>
        db.from(t.buildings).select("id,name,address", { count: "exact" }).order("id").range(from, to).retry(false),
      ),
    ]);
  } catch {
    return [];
  }
  if (!groups.length) return [];

  // Members come ordered by session id.
  const byGroup = new Map<string, number[]>();
  const duplicates = new Map<string, Record<number, number>>();
  for (const m of members) {
    byGroup.set(m.group_id, [...(byGroup.get(m.group_id) ?? []), m.session_id]);
    if (m.duplicate_of != null) {
      duplicates.set(m.group_id, { ...duplicates.get(m.group_id), [m.session_id]: m.duplicate_of });
    }
  }
  const buildingById = new Map(buildings.map((b) => [b.id, b]));

  return groups.map((g) => {
    const b = g.building_id ? buildingById.get(g.building_id) : undefined;
    return {
      id: g.id,
      start_ms: g.start_ms,
      end_ms: g.end_ms,
      legacy: g.legacy,
      flags: g.flags ?? [],
      sessionIds: byGroup.get(g.id) ?? [],
      duplicates: duplicates.get(g.id) ?? {},
      building: b ? { id: b.id, name: b.name, address: b.address } : null,
      temperature_c: g.temperature_c,
      start_floor: g.start_floor,
      gt_status: g.gt_status,
      rides: g.ride_count ?? 0,
    };
  });
}

/**
 * The walk a session belongs to, with all its members, its building and
 * plans; null when the session is in no walk (or the walk tables are unreadable).
 */
export async function getWalkOfSession(exp: Experiment, sessionId: number): Promise<WalkDetail | null> {
  const t = exp.walks;
  if (!t) return null;
  const db = supabase();
  const groupId = await groupIdOf(t, sessionId);
  if (!groupId) return null;
  const [groupRes, membersRes] = await Promise.all([
    db.from(t.groups).select("*").eq("id", groupId).maybeSingle().retry(false),
    db.from(t.members).select("*").eq("group_id", groupId).retry(false),
  ]);
  if (groupRes.error || !groupRes.data || membersRes.error) return null;
  const group = groupRes.data as GroupRow;
  const rows = membersRes.data as GroupMemberRow[];
  const ids = rows.map((m) => m.session_id);

  const [sessions, deleted, building, plans] = await Promise.all([
    sessionSummaries(exp, ids),
    deletedSessions(exp, ids),
    group.building_id ? getBuilding(t, group.building_id) : null,
    group.building_id ? buildingPlans(t, group.building_id) : [],
  ]);
  const plan = group.plan_path
    ? (plans.find((p) => p.path === group.plan_path) ?? (await getPlan(t, group.plan_path)))
    : null;

  const starts = new Map([...sessions].map(([id, s]) => [id, s.start_time]));
  const order = byStart(ids, starts);
  const members: WalkMember[] = rows
    .sort((a, b) => order.indexOf(a.session_id) - order.indexOf(b.session_id))
    .map((m) => ({ ...m, session: deleted.has(m.session_id) ? null : (sessions.get(m.session_id) ?? null) }));
  return { group, members, building, plan, plans };
}

/** The bucket path of the plan the session's walk used, or null. */
export async function walkPlanPath(exp: Experiment, sessionId: number): Promise<string | null> {
  const t = exp.walks;
  if (!t) return null;
  const groupId = await groupIdOf(t, sessionId);
  if (!groupId) return null;
  const { data, error } = await supabase()
    .from(t.groups)
    .select("plan_path")
    .eq("id", groupId)
    .maybeSingle()
    .retry(false);
  if (error || !data) return null;
  return (data as { plan_path: string | null }).plan_path ?? null;
}

async function groupIdOf(t: WalkTables, sessionId: number): Promise<string | null> {
  const { data, error } = await supabase()
    .from(t.members)
    .select("group_id")
    .eq("session_id", sessionId)
    .maybeSingle()
    .retry(false);
  if (error || !data) return null;
  return (data as { group_id: string }).group_id;
}

async function getBuilding(t: WalkTables, id: string): Promise<BuildingRow | null> {
  const { data, error } = await supabase().from(t.buildings).select("*").eq("id", id).maybeSingle().retry(false);
  return error ? null : (data as BuildingRow | null);
}

async function buildingPlans(t: WalkTables, buildingId: string): Promise<PlanRow[]> {
  const { data, error } = await supabase()
    .from(t.plans)
    .select("*")
    .eq("building_id", buildingId)
    .order("path")
    .retry(false);
  return error ? [] : (data as PlanRow[]);
}

async function getPlan(t: WalkTables, path: string): Promise<PlanRow | null> {
  const { data, error } = await supabase().from(t.plans).select("*").eq("path", path).maybeSingle().retry(false);
  return error ? null : (data as PlanRow | null);
}

type SessionSummary = NonNullable<WalkMember["session"]>;

/** The walk's sessions, soft-deleted ones included (the caller hides those). */
async function sessionSummaries(exp: Experiment, ids: number[]): Promise<Map<number, SessionSummary>> {
  if (!ids.length) return new Map();
  const { data, error } = await supabase()
    .from(exp.sessions)
    .select("id,username,device_model,start_time,end_time")
    .in("id", ids);
  if (error) throw new Error(`${exp.sessions}: ${error.message}`);
  return new Map((data as SessionSummary[]).map((s) => [s.id, s]));
}

/** Soft-deleted sessions among `ids`; none while the review table is unreadable (as lib/review.ts). */
async function deletedSessions(exp: Experiment, ids: number[]): Promise<Set<number>> {
  if (!ids.length) return new Set();
  const { data, error } = await supabase()
    .from(exp.review)
    .select("session_id,deleted_at")
    .in("session_id", ids)
    .retry(false);
  if (error) return new Set();
  return new Set(
    (data as { session_id: number; deleted_at: string | null }[]).filter((r) => r.deleted_at).map((r) => r.session_id),
  );
}

/** Session ids earliest first (unknown start times last, then by id). */
function byStart(ids: number[], starts: Map<number, string | null>): number[] {
  const t = (id: number) => {
    const ms = Date.parse(starts.get(id) ?? "");
    return Number.isNaN(ms) ? Infinity : ms;
  };
  return [...ids].sort((a, b) => t(a) - t(b) || a - b);
}
