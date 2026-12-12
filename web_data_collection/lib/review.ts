import "server-only";
import { selectAll, supabase } from "@/lib/clients/supabase";
import type { Experiment } from "@/lib/experiments";
import type { SessionReview } from "@/lib/types";

const EMPTY: SessionReview = { approved_at: null, approved_by: null, deleted_at: null };

// Before the migration is applied (or without the service key) the table is
// unreadable; every session then reads as "not approved, not deleted".
// Reads use retry(false): a missing table answers 503 (schema-cache reload),
// which supabase-js would otherwise retry with backoff for 10–30 s.
export async function listReviews(exp: Experiment): Promise<Map<number, SessionReview>> {
  const out = new Map<number, SessionReview>();
  const db = supabase();
  const rows = await selectAll<SessionReview & { session_id: number }>((from, to) =>
    db
      .from(exp.review)
      .select("session_id,approved_at,approved_by,deleted_at", { count: "exact" })
      .order("session_id")
      .range(from, to)
      .retry(false),
  ).catch(() => null);
  if (!rows) return out;
  for (const { session_id, ...r } of rows) out.set(session_id, r);
  return out;
}

export async function getReview(exp: Experiment, sessionId: number): Promise<SessionReview> {
  const { data, error } = await supabase()
    .from(exp.review)
    .select("approved_at,approved_by,deleted_at")
    .eq("session_id", sessionId)
    .maybeSingle()
    .retry(false);
  if (error || !data) return EMPTY;
  return data as SessionReview;
}

async function upsert(exp: Experiment, sessionId: number, patch: Record<string, string | null>): Promise<SessionReview> {
  const { error } = await supabase()
    .from(exp.review)
    .upsert({ session_id: sessionId, ...patch, updated_at: new Date().toISOString() }, { onConflict: "session_id" });
  if (error) throw new Error(`${exp.review}: ${error.message}`);
  return getReview(exp, sessionId);
}

export function setApproved(exp: Experiment, sessionId: number, approved: boolean, user: string): Promise<SessionReview> {
  return upsert(exp, sessionId, approved
    ? { approved_at: new Date().toISOString(), approved_by: user }
    : { approved_at: null, approved_by: null });
}

export function markDeleted(exp: Experiment, sessionId: number, user: string): Promise<SessionReview> {
  return upsert(exp, sessionId, { deleted_at: new Date().toISOString(), deleted_by: user });
}
