// Experiment groups ("walks"): most Shaft experiments were recorded on 3–4
// phones at once, so one walk is several sessions. The rows come from the
// tables in supabase/migrations/20261208120000_shaft_groups.sql, written by
// the research repo's experiment-groups `push` step; the web app only reads
// them. Shared by server code and client components.

/** One ride of a walk's GT (`shaft_groups.gt.rides`). */
export interface GroupRide {
  /** On the walk's reference phone's clock (Unix ms). */
  start_ms: number;
  end_ms: number;
  direction: "up" | "down";
  /** Signed height change (m). */
  height_m: number;
  /** "" when the heights were not snapped to the plan's floors. */
  from_floor: string;
  to_floor: string;
  /** Phones that saw the ride, and how many of them agree on its height. */
  phones: number;
  agree: number;
  /** How far from the plan's floor the barometer ended (m); null when not snapped. */
  snap_m: number | null;
  /** True: the height is the floors' difference. False: the barometer's height. */
  floor_match: boolean;
  /** Worth checking by hand. */
  flagged: boolean;
  /** Session id (as a string) → the ride on that recording's own clock; a
   * recording that started or stopped during the ride is missing. */
  intervals: Record<string, [number, number]>;
}

/** A walk's GT summary (`shaft_groups.gt`). The rides themselves are also in
 * shaft_labels, one copy per session. */
export interface GroupGt {
  made_at: string;
  building: string | null;
  plan: string | null;
  /** Heights snapped to the plan's floors. */
  snapped: boolean;
  start_floor: string;
  start_floor_source: string;
  temperature_c: number | null;
  gaps_walked: boolean;
  /** The phone the others' clocks are lined up on. */
  reference: number | null;
  /** Session id → its clock minus the reference phone's (ms). */
  offsets_ms: Record<string, number>;
  rides: GroupRide[];
  /** Rides left out, and why (one line each). */
  dropped: string[];
  notes: string[];
}

/** A floor read off a plan, from the ±0.00 entrance level. */
export interface PlanFloor {
  name: string;
  elevation_m: number;
  page?: number | null;
  note?: string | null;
}

/** public.shaft_buildings */
export interface BuildingRow {
  id: string;
  name: string | null;
  address: string | null;
  city: string | null;
  /** גוש / חלקה */
  block: string | null;
  parcel: string | null;
  lat: number | null;
  lon: number | null;
  plan_status: string | null;
  data: Record<string, unknown>;
  updated_at: string;
}

/** public.shaft_plans: a plan PDF in the experiment's Firebase bucket. */
export interface PlanRow {
  /** Bucket path: web-assets/gramushka/buildings/<file>.pdf */
  path: string;
  building_id: string;
  /** The plan whose floors the GT used. */
  used: boolean;
  /** Lowest first; null when nobody read it. */
  floors: PlanFloor[] | null;
  extraction: Record<string, unknown> | null;
  updated_at: string;
}

/** public.shaft_groups: one walk. */
export interface GroupRow {
  /** g<local YYYYMMDD-HHMM>-<lowest session id> */
  id: string;
  start_ms: number;
  end_ms: number;
  /** The old lab experiments (legacy_import). */
  legacy: boolean;
  flags: string[];
  lat: number | null;
  lon: number | null;
  position_source: string | null;
  started_outdoors: boolean | null;
  site: string | null;
  building_id: string | null;
  plan_path: string | null;
  /** The temperature the GT used, and the weather's (Open-Meteo) at the walk's place and time. */
  temperature_c: number | null;
  weather_c: number | null;
  temperature_source: string | null;
  start_floor: string | null;
  start_floor_source: string | null;
  /** done / flagged / failed / pending */
  gt_status: string | null;
  /** Rides in its GT (gt.rides.length). */
  ride_count: number;
  gt: GroupGt | null;
  data: Record<string, unknown>;
  updated_at: string;
}

/** public.shaft_group_members: which walk a session belongs to. */
export interface GroupMemberRow {
  session_id: number;
  group_id: string;
  device_id: string | null;
  clock_offset_ms: number | null;
  is_reference: boolean;
  /** The same recording uploaded as another session row (its files split between them). */
  duplicate_of: number | null;
  updated_at: string;
}

/** A walk, as the experiments list shows it. */
export interface WalkListItem {
  id: string;
  start_ms: number;
  end_ms: number;
  legacy: boolean;
  flags: string[];
  /** Its sessions, by session id (including ones hidden in the web app). */
  sessionIds: number[];
  /** Session id → the other row of the same recording (`duplicate_of`); only
   * duplicate rows are listed. A pair counts as one phone. */
  duplicates: Record<number, number>;
  building: { id: string; name: string | null; address: string | null } | null;
  temperature_c: number | null;
  start_floor: string | null;
  gt_status: string | null;
  /** Rides in its GT. */
  rides: number;
}

/** A session of a walk, as the walk section lists it. */
export interface WalkMember extends GroupMemberRow {
  /** Null when the session is hidden (soft-deleted) in the web app. */
  session: {
    id: number;
    username: string;
    device_model: string | null;
    start_time: string | null;
    end_time: string | null;
  } | null;
}

/** Everything the experiment page's walk section shows. */
export interface WalkDetail {
  group: GroupRow;
  members: WalkMember[];
  building: BuildingRow | null;
  /** The plan the GT used (group.plan_path), and all of the building's plans. */
  plan: PlanRow | null;
  plans: PlanRow[];
}
