// Colours for the GPS map, so a class reads the same in the map, its legend
// and its segment list. Slots from the reference data-viz palette, validated as a
// pair (stay↔movement); "unknown" is a neutral that asserts nothing and is
// always also drawn dashed / hatched.
import type { StayClass } from "@/lib/types";

export const STAY_COLOR: Record<StayClass, string> = {
  stay: "#d55181",
  movement: "#2a78d6",
  unknown: "#9a9993",
};

export const STAY_LABEL: Record<StayClass, string> = {
  stay: "stay",
  movement: "movement",
  unknown: "unknown",
};

// Ground truth recorded in the phone app (free-text labels). indoor / outdoor
// are fixed so they read the same in every session; any other label takes the
// next free palette slot. Times no interval covers are "unknown".
const GT_FIXED: Record<string, string> = { indoor: "#4269d0", outdoor: "#efb118" };
const GT_PALETTE = ["#ff725c", "#6cc5b0", "#a463f2", "#ff8ab7", "#97bbf5", "#9c6b4e"];
export const GT_UNKNOWN = "#9a9993";
export function gtColors(labels: string[]): Map<string, string> {
  const m = new Map<string, string>();
  let k = 0;
  for (const l of [...new Set(labels)].sort()) m.set(l, GT_FIXED[l] ?? GT_PALETTE[k++ % GT_PALETTE.length]);
  return m;
}

export const INK = "#0b0b0b";
export const INK_2 = "#52514e";
export const INK_MUTED = "#9a9993";
