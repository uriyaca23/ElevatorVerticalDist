// The research experiments the site can show. Each one is a fully separate
// dataset: its own Firebase/GCS bucket and its own Supabase tables. Every
// data access goes through one of these objects, so the datasets never mix.
export interface Experiment {
  id: "shaft" | "hohmat";
  name: string;
  /** Firebase Storage bucket with the sensor files (and garamushka PDFs). */
  bucket: string;
  /** Supabase tables. */
  sessions: string;
  labels: string;
  review: string;
  /** The walk ("experiment group") tables, written by the research repo
   * (supabase/migrations/20261208120000_shaft_groups.sql). Experiments
   * without them show no walk UI. */
  walks?: WalkTables;
}

export interface WalkTables {
  groups: string;
  members: string;
  buildings: string;
  plans: string;
}

export const EXPERIMENTS = {
  shaft: {
    id: "shaft",
    name: "Shaft Lab",
    bucket: "nahori-shaft",
    sessions: "shaft_sessions",
    labels: "shaft_labels",
    review: "shaft_session_review",
    walks: {
      groups: "shaft_groups",
      members: "shaft_group_members",
      buildings: "shaft_buildings",
      plans: "shaft_plans",
    },
  },
  hohmat: {
    id: "hohmat",
    name: "Hohmat Lab",
    bucket: "nahori-hohmat",
    sessions: "hohmat_sessions",
    labels: "hohmat_labels",
    review: "hohmat_session_review",
  },
} as const satisfies Record<Experiment["id"], Experiment>;
