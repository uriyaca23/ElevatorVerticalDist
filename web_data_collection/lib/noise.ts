import type { GtInterval } from "@/lib/types";

/**
 * Noise = an experiment disturbance the person recording tapped in the app
 * ("הפרעה בניסוי"): a point event in the GT file with `kind = disturbance`,
 * its `label` being the type. Rows of the other kind (`environment`:
 * indoor / outdoor intervals, or no kind at all in older app versions) are
 * not noise. A session with a GT file and no disturbance rows is clean.
 */
export const NOISE_KIND = "disturbance";

/** The types the app writes (MainActivity.DISTURBANCE_TYPES), as shown here. */
export const NOISE_TYPES: Record<string, string> = {
  taken_out_of_pocket: "Taken out of pocket",
  slight_movement_in_elevator: "Slight movement in elevator",
  rotation_in_elevator: "Rotation in elevator",
  returned_to_pocket: "Returned to pocket",
  held_in_front_like_browsing_no_takeout: "Held in front (browsing), not taken out",
};

/** A type the app writes now or later: known ones by name, others from their id. */
export function noiseName(type: string): string {
  if (NOISE_TYPES[type]) return NOISE_TYPES[type];
  const s = type.replace(/_/g, " ").trim();
  return s ? s[0].toUpperCase() + s.slice(1) : "Unknown";
}

export const isNoise = (g: GtInterval): boolean => g.kind === NOISE_KIND;

export interface NoiseEvent {
  ms: number;
  type: string;
}

/** What a session's GT file says about noise; `null` (elsewhere) = no GT file, so unknown. */
export interface NoiseSummary {
  /** Number of noise events: 0 = a clean recording. */
  count: number;
  /** Events per type. */
  types: Record<string, number>;
  /** The events in time order. */
  events: NoiseEvent[];
}

export function summarizeNoise(gt: GtInterval[]): NoiseSummary {
  const events = gt
    .filter(isNoise)
    .map((g) => ({ ms: g.start_ms, type: g.label }))
    .sort((a, b) => a.ms - b.ms);
  const types: Record<string, number> = {};
  for (const e of events) types[e.type] = (types[e.type] ?? 0) + 1;
  return { count: events.length, types, events };
}

/** "Taken out of pocket, Rotation in elevator ×2" */
export function noiseTypesText(n: NoiseSummary): string {
  return Object.entries(n.types)
    .map(([t, c]) => noiseName(t) + (c > 1 ? ` ×${c}` : ""))
    .join(", ");
}
