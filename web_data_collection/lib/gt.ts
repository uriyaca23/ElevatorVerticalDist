import type { GtInterval } from "@/lib/types";

/**
 * The ground-truth label at each time (epoch ms, ascending), or null where no
 * interval covers it. Intervals are inclusive at both ends; where two
 * overlap, the one that started later wins.
 */
export function gtLabelsAt(gt: GtInterval[], tMs: ArrayLike<number>): (string | null)[] {
  const sorted = [...gt].sort((a, b) => a.start_ms - b.start_ms);
  const out: (string | null)[] = [];
  let k = -1; // last interval with start_ms <= t
  for (let i = 0; i < tMs.length; i++) {
    const t = tMs[i];
    while (k + 1 < sorted.length && sorted[k + 1].start_ms <= t) k++;
    let label: string | null = null;
    for (let j = k; j >= 0; j--) {
      if (sorted[j].end_ms >= t) {
        label = sorted[j].label;
        break;
      }
    }
    out.push(label);
  }
  return out;
}
