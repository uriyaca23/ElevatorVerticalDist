// Small badges for walks, shared by the experiments list (client) and the
// experiment page's walk card (server). No hooks: renders on either side.
import { walkChips } from "@/lib/walks";

const GT_STATUS: Record<string, { label: string; className: string; title: string }> = {
  done: { label: "GT done", className: "bg-green-100 text-green-800", title: "Ground truth built, nothing to check" },
  flagged: { label: "GT flagged", className: "bg-amber-100 text-amber-800", title: "Ground truth built; some rides are worth checking by hand" },
  failed: { label: "GT failed", className: "bg-red-100 text-red-700", title: "No ground truth could be built" },
  pending: { label: "GT pending", className: "bg-neutral-100 text-neutral-600", title: "Ground truth not built yet" },
};

export function GtStatusBadge({ status }: { status: string | null }) {
  const s = GT_STATUS[status ?? "pending"] ?? {
    label: `GT ${status}`,
    className: "bg-neutral-100 text-neutral-600",
    title: "",
  };
  return (
    <span title={s.title} className={`whitespace-nowrap rounded px-1.5 py-0.5 text-xs ${s.className}`}>
      {s.label}
    </span>
  );
}

/** The walk flags worth a chip in a list: single phone, split upload, old lab, wrong clock. */
export function WalkChips({ walk }: { walk: { flags: string[]; legacy: boolean } }) {
  return (
    <>
      {walkChips(walk).map((c) => (
        <span
          key={c.flag}
          title={c.title}
          className={`whitespace-nowrap rounded px-1.5 py-0.5 text-xs ${
            c.flag === "implausible_date" ? "bg-amber-100 text-amber-800" : "bg-neutral-100 text-neutral-600"
          }`}
        >
          {c.label}
        </span>
      ))}
    </>
  );
}
