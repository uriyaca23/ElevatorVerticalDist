import { noiseName, noiseTypesText, type NoiseSummary } from "@/lib/noise";

/** Clean / noisy (with the count and types) / no GT file, so noise unknown. */
export function NoiseBadge({ noise, detailed = false }: { noise: NoiseSummary | null; detailed?: boolean }) {
  if (!noise) return <span className="text-neutral-400" title="No ground-truth file: noise unknown">—</span>;
  if (!noise.count) {
    return <span className="whitespace-nowrap rounded bg-green-50 px-1.5 py-0.5 text-xs font-medium text-green-700">No noise</span>;
  }
  const types = Object.keys(noise.types);
  return (
    <span className="inline-flex flex-wrap items-center gap-1" title={noiseTypesText(noise)}>
      <span className="whitespace-nowrap rounded bg-red-50 px-1.5 py-0.5 text-xs font-medium text-red-700">
        Noise · {noise.count}
      </span>
      {detailed ? (
        types.map((t) => (
          <span key={t} className="whitespace-nowrap rounded bg-neutral-100 px-1.5 py-0.5 text-xs text-neutral-700">
            {noiseName(t)}
            {noise.types[t] > 1 ? ` ×${noise.types[t]}` : ""}
          </span>
        ))
      ) : (
        <span className="max-w-48 truncate text-xs text-neutral-500">{noiseTypesText(noise)}</span>
      )}
    </span>
  );
}
