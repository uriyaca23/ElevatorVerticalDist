"use client";

import { useRouter } from "next/navigation";
import { Fragment, useMemo, useState } from "react";
import { deviceName, formatBytes, formatDateTime, formatDuration } from "@/lib/format";
import type { WalkListItem } from "@/lib/groupTypes";
import type { SessionListItem } from "@/lib/types";
import {
  endFilter,
  groupIntoWalks,
  isExpanded,
  NO_EXPANSION,
  setExpanded,
  walkPhones,
  walkSearchText,
  type Expansion,
} from "@/lib/walks";
import { NoiseBadge } from "./NoiseBadge";
import { GtStatusBadge, WalkChips } from "./WalkBadges";

type SortKey = "id" | "username" | "start_time" | "duration_sec" | "device" | "total_bytes" | "status" | "noise";

/** Walks: a tree of walks with their recordings. Recordings: the flat list. */
type View = "walks" | "recordings";

/** The tree's last bucket: sessions in no walk. */
const UNGROUPED = "\u0000ungrouped";
const NO_WALKS: WalkListItem[] = [];

const COLUMNS: { key: SortKey | null; label: string; className?: string }[] = [
  { key: "id", label: "ID" },
  { key: "username", label: "User" },
  { key: "start_time", label: "Start" },
  { key: "duration_sec", label: "Duration" },
  { key: "device", label: "Device" },
  { key: null, label: "Sensors" },
  { key: "total_bytes", label: "Size", className: "text-right" },
  { key: null, label: "Note" },
  { key: null, label: "Stop" },
  { key: "noise", label: "Noise" },
  { key: "status", label: "Status" },
];

const SHORT_SENSOR: Record<string, string> = {
  barometer: "baro",
  accel: "acc",
  gyro: "gyro",
  magnetic: "mag",
  orientation: "ori",
};

function sortValue(s: SessionListItem, key: SortKey): string | number {
  if (key === "device") return deviceName(s);
  if (key === "start_time") return s.start_time ?? "";
  // Approved first, then labelled-in-progress, then untouched.
  // Noisy (most events first), then clean, then no GT file (unknown).
  if (key === "noise") return s.noise ? s.noise.count : -1;
  if (key === "status") return (s.approved_at ? 2_000_000 : 0) + s.label_count;
  return (s[key] as string | number | null) ?? 0;
}

function matches(s: SessionListItem, q: string): boolean {
  return [s.id, s.username, s.session_tag, deviceName(s), s.recording_settings?.user_info, s.stop_reason]
    .join(" ")
    .toLowerCase()
    .includes(q);
}

export function ExperimentsTable({ sessions, walks = NO_WALKS }: { sessions: SessionListItem[]; walks?: WalkListItem[] }) {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "start_time", dir: -1 });
  const [view, setView] = useState<View>("walks");
  const [expansion, setExpansion] = useState<Expansion>(NO_EXPANSION);

  const q = query.trim().toLowerCase();
  const sorted = useMemo(
    () =>
      [...sessions].sort((a, b) => {
        const va = sortValue(a, sort.key);
        const vb = sortValue(b, sort.key);
        return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir;
      }),
    [sessions, sort],
  );
  const rows = useMemo(() => (q ? sorted.filter((s) => matches(s, q)) : sorted), [sorted, q]);

  // Experiments without walk tables (Hohmat), or before they are filled, get only the flat list.
  const showWalks = walks.length > 0 && view === "walks";
  const visibleIds = useMemo(() => new Set(sessions.map((s) => s.id)), [sessions]);
  const tree = useMemo(() => {
    if (!showWalks) return null;
    if (!q) return groupIntoWalks(sorted, walks);
    // A walk whose building / id matches shows all its recordings.
    const walkHit = new Set(walks.filter((w) => walkSearchText(w).includes(q)).flatMap((w) => w.sessionIds));
    return groupIntoWalks(
      sorted.filter((s) => walkHit.has(s.id) || matches(s, q)),
      walks,
    );
  }, [showWalks, sorted, walks, q]);
  const shown = tree ? tree.walks.reduce((n, w) => n + w.sessions.length, tree.ungrouped.length) : rows.length;

  // Walks start collapsed, "not in a walk" expanded; while filtering, all start expanded.
  const filtering = Boolean(q);
  const isOpen = (key: string) => isExpanded(expansion, key, filtering, key === UNGROUPED);
  const toggle = (key: string) =>
    setExpansion((e) => setExpanded(e, [key], !isExpanded(e, key, filtering, key === UNGROUPED), filtering));
  const setAll = (open: boolean) =>
    tree &&
    setExpansion((e) =>
      setExpanded(e, [...tree.walks.map((n) => n.walk.id), ...(tree.ungrouped.length ? [UNGROUPED] : [])], open, filtering),
    );

  const sessionRow = (s: SessionListItem, nested = false) => (
    <tr key={s.id} onClick={() => router.push(`/experiments/${s.id}`)} className="cursor-pointer hover:bg-blue-50">
      <td className={`py-2 pr-3 tabular-nums text-neutral-500 ${nested ? "pl-10" : "pl-3"}`}>{s.id}</td>
      <td className="px-3 py-2 font-medium">{s.username}</td>
      <td className="whitespace-nowrap px-3 py-2 tabular-nums">
        {formatDateTime(s.start_time, s.recording_settings?.timezone)}
      </td>
      <td className="whitespace-nowrap px-3 py-2 tabular-nums">{formatDuration(s.duration_sec)}</td>
      <td className="whitespace-nowrap px-3 py-2">{deviceName(s)}</td>
      <td className="px-3 py-2">
        <div className="flex gap-1">
          {Object.keys(s.files ?? {})
            .filter((k) => k in SHORT_SENSOR)
            .map((k) => (
              <span key={k} className="rounded bg-neutral-100 px-1.5 py-0.5 text-xs text-neutral-600">
                {SHORT_SENSOR[k]}
              </span>
            ))}
        </div>
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-right tabular-nums">{formatBytes(s.total_bytes)}</td>
      <td dir="auto" title={s.recording_settings?.user_info ?? ""} className="max-w-56 truncate px-3 py-2 text-neutral-600">
        {s.recording_settings?.user_info ?? ""}
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-neutral-500">{s.stop_reason ?? "—"}</td>
      <td className="px-3 py-2">
        <NoiseBadge noise={s.noise} />
      </td>
      <td className="whitespace-nowrap px-3 py-2">
        {s.approved_at ? (
          <span className="rounded bg-green-700 px-1.5 py-0.5 text-xs font-medium text-white">✓ approved</span>
        ) : s.label_count ? (
          <span className="rounded bg-amber-100 px-1.5 py-0.5 text-xs text-amber-800">labelling</span>
        ) : (
          <span className="text-xs text-neutral-400">not labelled</span>
        )}
        {s.label_count > 0 && <span className="ml-1.5 text-xs text-neutral-500">{s.label_count} rides</span>}
      </td>
    </tr>
  );

  const button = "rounded-md border border-neutral-300 bg-white px-2.5 py-1 text-sm hover:bg-neutral-50";

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        {walks.length > 0 && (
          <div className="inline-flex overflow-hidden rounded-md border border-neutral-300 text-sm" role="group" aria-label="View">
            {(["walks", "recordings"] as const).map((v) => (
              <button
                key={v}
                aria-pressed={view === v}
                onClick={() => setView(v)}
                className={`px-3 py-1.5 ${view === v ? "bg-neutral-900 text-white" : "bg-white hover:bg-neutral-50"}`}
              >
                {v === "walks" ? "Walks" : "Recordings"}
              </button>
            ))}
          </div>
        )}
        <input
          className="w-full max-w-xs rounded-md border border-neutral-300 bg-white px-3 py-1.5 text-sm outline-none focus:border-blue-500"
          placeholder={showWalks ? "Filter by user, device, note, building…" : "Filter by user, device, note…"}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            if (!e.target.value.trim()) setExpansion(endFilter);
          }}
        />
        <span className="text-sm text-neutral-500">
          {tree && `${tree.walks.length} walks · `}
          {shown} of {sessions.length} sessions
        </span>
        {tree && (
          <div className="ml-auto flex gap-2">
            <button className={button} onClick={() => setAll(true)}>
              Expand all
            </button>
            <button className={button} onClick={() => setAll(false)}>
              Collapse all
            </button>
          </div>
        )}
      </div>
      <div className="overflow-x-auto rounded-lg border border-neutral-200 bg-white">
        <table className="w-full text-sm">
          <thead className="bg-neutral-50 text-left text-xs uppercase tracking-wide text-neutral-500">
            <tr>
              {COLUMNS.map((c) => (
                <th key={c.label} className={`whitespace-nowrap px-3 py-2 font-medium ${c.className ?? ""}`}>
                  {c.key ? (
                    <button
                      className="uppercase tracking-wide hover:text-neutral-900"
                      onClick={() =>
                        setSort((s) => ({ key: c.key!, dir: s.key === c.key ? ((-s.dir) as 1 | -1) : 1 }))
                      }
                    >
                      {c.label}
                      {sort.key === c.key ? (sort.dir === 1 ? " ▲" : " ▼") : ""}
                    </button>
                  ) : (
                    c.label
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100">
            {tree ? (
              <>
                {/* First, so new uploads (not grouped yet) are as visible as in the flat list. */}
                {tree.ungrouped.length > 0 && (
                  <>
                    <TreeRow open={isOpen(UNGROUPED)} onToggle={() => toggle(UNGROUPED)}>
                      <span className="font-medium">Not in a walk</span>
                      <span className="text-neutral-500">
                        {tree.ungrouped.length} recording{tree.ungrouped.length === 1 ? "" : "s"}
                      </span>
                    </TreeRow>
                    {isOpen(UNGROUPED) && tree.ungrouped.map((s) => sessionRow(s, true))}
                  </>
                )}
                {tree.walks.map(({ walk, sessions: walkSessions }) => (
                  <Fragment key={walk.id}>
                    <WalkHeader
                      walk={walk}
                      phones={walkPhones(walk, visibleIds)}
                      open={isOpen(walk.id)}
                      onToggle={() => toggle(walk.id)}
                    />
                    {isOpen(walk.id) && walkSessions.map((s) => sessionRow(s, true))}
                  </Fragment>
                ))}
              </>
            ) : (
              rows.map((s) => sessionRow(s))
            )}
            {!shown && (
              <tr>
                <td colSpan={COLUMNS.length} className="px-3 py-8 text-center text-neutral-500">
                  No sessions
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** A full-width, click-to-expand row of the tree. */
function TreeRow({ open, onToggle, children }: { open: boolean; onToggle: () => void; children: React.ReactNode }) {
  return (
    <tr onClick={onToggle} className="cursor-pointer bg-neutral-50/70 hover:bg-blue-50">
      <td colSpan={COLUMNS.length} className="px-3 py-2">
        <div className="flex items-center gap-4">
          <button
            aria-expanded={open}
            aria-label={open ? "Collapse" : "Expand"}
            onClick={(e) => {
              e.stopPropagation();
              onToggle();
            }}
            className={`w-4 shrink-0 text-neutral-400 transition ${open ? "rotate-90" : ""}`}
          >
            ▶
          </button>
          {children}
        </div>
      </td>
    </tr>
  );
}

function WalkHeader({ walk: w, phones, open, onToggle }: { walk: WalkListItem; phones: number; open: boolean; onToggle: () => void }) {
  return (
    <TreeRow open={open} onToggle={onToggle}>
      <div className="w-48 shrink-0">
        <div className="whitespace-nowrap font-medium tabular-nums">{formatDateTime(w.start_ms)}</div>
        <div className="whitespace-nowrap text-xs text-neutral-500">
          <span className="tabular-nums">{formatDuration((w.end_ms - w.start_ms) / 1000)}</span> ·{" "}
          <span className="font-mono">{w.id}</span>
        </div>
      </div>
      <div className="min-w-0 flex-1 text-left" title={[w.building?.name, w.building?.address].filter(Boolean).join("\n")}>
        {w.building ? (
          <>
            <div dir="auto" className="truncate text-left">
              {w.building.name ?? w.building.id}
            </div>
            {w.building.address && (
              <div dir="auto" className="truncate text-left text-xs text-neutral-500">
                {w.building.address}
              </div>
            )}
          </>
        ) : (
          <span className="text-neutral-400">no building</span>
        )}
      </div>
      <div className="w-20 shrink-0 whitespace-nowrap text-neutral-600">
        {phones} phone{phones === 1 ? "" : "s"}
      </div>
      <div className="flex w-40 shrink-0 items-center gap-1.5 whitespace-nowrap">
        <span className="tabular-nums">
          {w.rides} ride{w.rides === 1 ? "" : "s"}
        </span>
        <GtStatusBadge status={w.gt_status} />
      </div>
      <div className="w-16 shrink-0 whitespace-nowrap text-right tabular-nums" title="Temperature the GT used">
        {w.temperature_c != null ? `${w.temperature_c.toFixed(1)} °C` : "—"}
      </div>
      <div className="w-32 shrink-0 truncate" title="Start floor">
        <span className="text-xs text-neutral-500">start </span>
        {w.start_floor || "—"}
      </div>
      <div className="flex w-52 shrink-0 flex-wrap gap-1">
        <WalkChips walk={w} />
      </div>
    </TreeRow>
  );
}
