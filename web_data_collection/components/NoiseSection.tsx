import { formatClock } from "@/lib/format";
import { noiseName, type NoiseSummary } from "@/lib/noise";
import { NoiseBadge } from "./NoiseBadge";

/** Whether the recording was clean, and when and what each noise event was (the app's "הפרעה בניסוי" taps). */
export function NoiseSection({ noise, timeZone }: { noise: NoiseSummary; timeZone: string }) {
  return (
    <section className="rounded-lg border border-neutral-200 bg-white px-4 py-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold">Noise</h2>
        <NoiseBadge noise={noise} detailed />
      </div>
      {noise.count > 0 && (
        <ol className="mt-2 space-y-0.5 text-xs tabular-nums">
          {noise.events.map((e, i) => (
            <li key={i} className="flex gap-3">
              <span className="w-20 text-neutral-500">{formatClock(e.ms, timeZone)}</span>
              <span>{noiseName(e.type)}</span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
