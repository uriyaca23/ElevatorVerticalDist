import "server-only";
import { supabase } from "@/lib/clients/supabase";
import type { Experiment } from "@/lib/experiments";
import { GROUP_SOURCE, parseGroupId, type SessionGroup } from "@/lib/groups";
import { summarizeNoise, type NoiseSummary } from "@/lib/noise";
import { getReview, listReviews } from "@/lib/review";
import { loadGt } from "@/lib/sensors";
import type { SessionListItem, SessionRow } from "@/lib/types";

// PostgREST answers at most 1000 rows per request; read whole tables in pages.
const PAGE = 1000;

interface LabelRow {
  session_id: number;
  description: string | null;
}

interface LabelSummary {
  count: number;
  group_id: string | null;
}

export async function listSessions(exp: Experiment): Promise<SessionListItem[]> {
  const db = supabase();
  const data = await readAll<SessionRow>(exp.sessions, (from, to) =>
    db.from(exp.sessions).select("*").order("start_time", { ascending: false }).order("id").range(from, to),
  );
  const [labels, reviews] = await Promise.all([labelSummaries(exp), listReviews(exp)]);
  const kept = data.filter((s) => !reviews.get(s.id)?.deleted_at);
  const noise = await Promise.all(kept.map((s) => sessionNoise(exp, s)));
  return kept.map((s, i) => ({ ...withSummary(s, labels.get(s.id), reviews.get(s.id)?.approved_at ?? null), noise: noise[i] }));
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

/** The not-deleted sessions of `sessionId`'s experiment group (itself included), or null if it has none. */
export async function getSessionGroup(exp: Experiment, sessionId: number): Promise<SessionGroup | null> {
  const db = supabase();
  const own = await db
    .from(exp.labels)
    .select("description")
    .eq("session_id", sessionId)
    .like("description", `${GROUP_SOURCE} %`)
    .limit(1)
    .retry(false);
  const groupId = own.error ? null : parseGroupId((own.data as LabelRow[])[0]?.description);
  if (!groupId) return null;

  // LIKE narrows the read; the exact group comes from parsing (`_` in an id would be a wildcard).
  const pattern = `${GROUP_SOURCE} ${groupId.replace(/[\\%_]/g, (c) => `\\${c}`)} %`;
  const tagged = await readAll<LabelRow>(exp.labels, (from, to) =>
    db.from(exp.labels).select("session_id,description").like("description", pattern).order("id").range(from, to).retry(false),
  );
  const ids = [...new Set(tagged.filter((l) => parseGroupId(l.description) === groupId).map((l) => l.session_id))];
  const [rows, labels, reviews] = await Promise.all([
    db.from(exp.sessions).select("*").in("id", ids).order("start_time").order("id"),
    readAll<LabelRow>(exp.labels, (from, to) =>
      db.from(exp.labels).select("session_id,description").in("session_id", ids).order("id").range(from, to).retry(false),
    ),
    listReviews(exp),
  ]);
  if (rows.error) throw new Error(`${exp.sessions}: ${rows.error.message}`);
  const summaries = summarize(labels);
  const members = (rows.data as SessionRow[])
    .filter((s) => !reviews.get(s.id)?.deleted_at)
    .map((s) => withSummary(s, summaries.get(s.id), reviews.get(s.id)?.approved_at ?? null));
  return { id: groupId, members };
}

function withSummary(s: SessionRow, labels: LabelSummary | undefined, approved_at: string | null): SessionListItem {
  return { ...s, label_count: labels?.count ?? 0, group_id: labels?.group_id ?? null, approved_at, noise: null };
}

// Before the labels migration is applied (or without the service key)
// the table is unreadable — the list still renders, just without counts or groups.
async function labelSummaries(exp: Experiment): Promise<Map<number, LabelSummary>> {
  try {
    return summarize(
      await readAll<LabelRow>(exp.labels, (from, to) =>
        supabase().from(exp.labels).select("session_id,description").order("id").range(from, to).retry(false),
      ),
    );
  } catch {
    return new Map();
  }
}

/** Label count and experiment group per session (the first group seen, if a session somehow has two). */
function summarize(labels: LabelRow[]): Map<number, LabelSummary> {
  const out = new Map<number, LabelSummary>();
  for (const { session_id, description } of labels) {
    const s = out.get(session_id) ?? { count: 0, group_id: null };
    s.count += 1;
    s.group_id ??= parseGroupId(description);
    out.set(session_id, s);
  }
  return out;
}

async function readAll<T>(
  table: string,
  page: (from: number, to: number) => PromiseLike<{ data: unknown; error: { message: string } | null }>,
): Promise<T[]> {
  const out: T[] = [];
  for (let from = 0; ; from += PAGE) {
    const { data, error } = await page(from, from + PAGE - 1);
    if (error) throw new Error(`${table}: ${error.message}`);
    const rows = data as T[];
    out.push(...rows);
    if (rows.length < PAGE) return out;
  }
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
