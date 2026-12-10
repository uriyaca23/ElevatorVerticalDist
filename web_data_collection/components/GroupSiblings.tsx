import Link from "next/link";
import type { Experiment } from "@/lib/experiments";
import { formatDateTime } from "@/lib/format";
import { groupBuilding, groupSpan, memberSummary } from "@/lib/groups";
import { getSessionGroup } from "@/lib/sessions";

/** The other phones that recorded the same walk as `sessionId`, as links (nothing if it has no group). */
export async function GroupSiblings({ experiment, sessionId }: { experiment: Experiment; sessionId: number }) {
  const group = await getSessionGroup(experiment, sessionId).catch(() => null);
  if (!group) return null;
  const { start } = groupSpan(group);
  const tz = group.members[0]?.recording_settings?.timezone;
  const building = groupBuilding(group);
  const n = group.members.length;
  return (
    <section className="rounded-lg border border-indigo-200 bg-indigo-50/60 px-4 py-2.5 text-sm">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="font-medium text-neutral-900">
          Same walk · {n} phone{n === 1 ? "" : "s"}
        </span>
        <span className="text-neutral-600">{formatDateTime(start, tz)}</span>
        {building && (
          <span dir="auto" className="text-neutral-700">
            {building}
          </span>
        )}
        <span className="font-mono text-xs text-neutral-400">{group.id}</span>
      </div>
      <ul className="mt-1.5 flex flex-wrap gap-1.5">
        {group.members.map((m) =>
          m.id === sessionId ? (
            <li key={m.id} className="rounded bg-indigo-600 px-2 py-0.5 text-xs text-white" aria-current="page">
              #{m.id} {memberSummary(m)} · this one
            </li>
          ) : (
            <li key={m.id}>
              <Link
                href={`/experiments/${m.id}`}
                className="block rounded border border-indigo-200 bg-white px-2 py-0.5 text-xs text-indigo-800 hover:border-indigo-400 hover:bg-indigo-100"
              >
                #{m.id} {memberSummary(m)}
                {m.approved_at && " ✓"}
              </Link>
            </li>
          ),
        )}
      </ul>
    </section>
  );
}
