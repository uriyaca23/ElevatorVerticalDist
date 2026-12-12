import "server-only";
import { selectAll, supabase } from "@/lib/clients/supabase";
import type { Experiment } from "@/lib/experiments";
import { summarizeNoise, type NoiseSummary } from "@/lib/noise";
import { getReview, listReviews } from "@/lib/review";
import { loadGt } from "@/lib/sensors";
import type { SessionListItem, SessionRow } from "@/lib/types";

export async function listSessions(exp: Experiment): Promise<SessionListItem[]> {
  const db = supabase();
  const [data, counts, reviews] = await Promise.all([
    selectAll<SessionRow>((from, to) =>
      db
        .from(exp.sessions)
        .select("*", { count: "exact" })
        .order("start_time", { ascending: false })
        .order("id", { ascending: false })
        .range(from, to),
    ).catch((e: Error) => {
      throw new Error(`${exp.sessions}: ${e.message}`);
    }),
    labelCounts(exp),
    listReviews(exp),
  ]);
  const kept = data.filter((s) => !reviews.get(s.id)?.deleted_at);
  const noise = await Promise.all(kept.map((s) => sessionNoise(exp, s)));
  return kept.map((s, i) => ({
    ...s,
    label_count: counts.get(s.id) ?? 0,
    approved_at: reviews.get(s.id)?.approved_at ?? null,
    noise: noise[i],
  }));
}

/** A session that exists and has not been deleted in the web app, else null. */
export async function getSession(exp: Experiment, id: number): Promise<SessionRow | null> {
  const [{ data, error }, review] = await Promise.all([
    supabase().from(exp.sessions).select("*").eq("id", id).maybeSingle(),
    getReview(exp, id),
  ]);
  if (error) throw new Error(`${exp.sessions}: ${error.message}`);
  if (review.deleted_at) return null;
  return data as SessionRow | null;
}

// Before the labels migration is applied (or without the service key)
// the table is unreadable — the list still renders, just without counts.
// Paged: with the walks' GT pushed there are more labels than one response holds.
async function labelCounts(exp: Experiment): Promise<Map<number, number>> {
  const counts = new Map<number, number>();
  const db = supabase();
  const rows = await selectAll<{ session_id: number }>((from, to) =>
    db.from(exp.labels).select("session_id", { count: "exact" }).order("id").range(from, to).retry(false),
  ).catch(() => null);
  if (!rows) return counts;
  for (const { session_id } of rows) {
    counts.set(session_id, (counts.get(session_id) ?? 0) + 1);
  }
  return counts;
}

// A recording is immutable once uploaded, so its noise is read from the GT file once per
// server process. Only sessions with a GT file (the newer app versions) cost a download.
const noiseCache = new Map<string, NoiseSummary>();

/** The session's noise from its GT file; null when it has none (or it can't be read): unknown. */
export async function sessionNoise(exp: Experiment, s: SessionRow): Promise<NoiseSummary | null> {
  if (!s.files?.gt) return null;
  const key = `${exp.id}:${s.id}:${s.files.gt}`;
  const hit = noiseCache.get(key);
  if (hit) return hit;
  try {
    const gt = await loadGt(exp, s);
    if (!gt) return null;
    const n = summarizeNoise(gt);
    noiseCache.set(key, n);
    return n;
  } catch {
    return null;
  }
}
