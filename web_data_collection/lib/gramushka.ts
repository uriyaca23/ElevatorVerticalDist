import "server-only";
import { bucket } from "@/lib/clients/firebase";
import type { Experiment } from "@/lib/experiments";

// Garamushka (building permit plan) PDFs live next to the recordings in the
// experiment's bucket, under a prefix no app username can produce a sensor folder in.
export function gramushkaPath(sessionId: number): string {
  return `web-assets/gramushka/${sessionId}.pdf`;
}

/** Where a session's plan PDF came from: uploaded for it, the legacy import's shared plan, or its walk's building plan. */
export type GramushkaSource = "session" | "shared" | "walk";

const SIGNED_URL_MS = 60 * 60 * 1000;

/**
 * The PDF the experiment page's viewer shows for a session: its bucket path
 * and where it came from, or null if there is none. A PDF uploaded for this
 * session wins; otherwise fall back to the building plan shared by several
 * sessions (`recording_settings.gramushka_path`, set by the legacy import),
 * then to the plan of the session's walk (`shaft_groups.plan_path`).
 */
export async function findGramushka(
  exp: Experiment,
  sessionId: number,
  fallbacks: { shared?: string | null; walk?: string | null } = {},
): Promise<{ path: string; source: GramushkaSource } | null> {
  const candidates: [string | null | undefined, GramushkaSource][] = [
    [gramushkaPath(sessionId), "session"],
    [fallbacks.shared, "shared"],
    [fallbacks.walk, "walk"],
  ];
  const tried = new Set<string>();
  for (const [path, source] of candidates) {
    if (!path || tried.has(path)) continue;
    tried.add(path);
    const [exists] = await bucket(exp.bucket).file(path).exists();
    if (exists) return { path, source };
  }
  return null;
}

/** Short-lived signed read URL of the session's PDF (as findGramushka), or null if there is none. */
export async function gramushkaUrl(
  exp: Experiment,
  sessionId: number,
  fallbacks: { shared?: string | null; walk?: string | null } = {},
): Promise<{ url: string; source: GramushkaSource; path: string } | null> {
  const found = await findGramushka(exp, sessionId, fallbacks);
  if (!found) return null;
  const [url] = await bucket(exp.bucket)
    .file(found.path)
    .getSignedUrl({ action: "read", expires: Date.now() + SIGNED_URL_MS });
  return { url, ...found };
}

/** Short-lived signed read URL of one PDF in the bucket, or null if it is not there. */
export async function signedPdfUrl(exp: Experiment, path: string): Promise<string | null> {
  const file = bucket(exp.bucket).file(path);
  const [exists] = await file.exists();
  if (!exists) return null;
  const [url] = await file.getSignedUrl({ action: "read", expires: Date.now() + SIGNED_URL_MS });
  return url;
}

/**
 * Where the browser should POST the PDF bytes. Plans are 5–25 MB, above
 * Vercel's request-body limit, so the upload goes straight to the Firebase
 * Storage REST endpoint (the same one the phone app writes to; storage.rules
 * allows writes, denies reads).
 */
export function gramushkaUploadUrl(exp: Experiment, sessionId: number): string {
  const name = encodeURIComponent(gramushkaPath(sessionId));
  return `https://firebasestorage.googleapis.com/v0/b/${exp.bucket}/o?name=${name}`;
}
