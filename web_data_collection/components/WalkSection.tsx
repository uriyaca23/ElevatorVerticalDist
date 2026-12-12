// The experiment page's "Walk" card: the walk ("experiment group") this
// recording was part of, its other recordings, place, temperature, plan and
// the GT rides on this recording's clock. Server component: no interactivity
// beyond <details>.
import Link from "next/link";
import { formatDateTime, formatDuration } from "@/lib/format";
import type { PlanRow, WalkDetail } from "@/lib/groupTypes";
import { recordMembers, walkPhones, walkRidesOnSession, WALK_CHIPS } from "@/lib/walks";
import { Field } from "./MetadataSummary";
import { GtStatusBadge } from "./WalkBadges";

/** Walk times (start / end) are shown in Israel time; ride times in the recording's own zone. */
const WALK_TZ = "Asia/Jerusalem";

const th = "py-1 pr-3 font-medium";
const td = "py-1 pr-3";
const chip = "whitespace-nowrap rounded px-1.5 py-0.5 text-xs";

function clock(ms: number, timeZone: string): string {
  return new Date(ms).toLocaleTimeString("en-GB", { timeZone, hour12: false });
}

function signed(x: number, digits: number): string {
  const s = Math.abs(x).toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits);
  return `${x > 0 ? "+" : "−"}${s}`;
}

function basename(path: string): string {
  return path.slice(path.lastIndexOf("/") + 1);
}

function Heading({ children }: { children: React.ReactNode }) {
  return <h3 className="mb-1.5 text-xs font-medium uppercase tracking-wide text-neutral-500">{children}</h3>;
}

export function WalkSection({
  walk,
  sessionId,
  timeZone,
  viewerPdf,
}: {
  walk: WalkDetail;
  sessionId: number;
  timeZone: string;
  /** Bucket path of the PDF the Garamushka viewer shows for this recording; null: none; undefined: unknown. */
  viewerPdf?: string | null;
}) {
  const { group: g, members, building: b, plan, plans } = walk;
  const gt = g.gt;
  const record = recordMembers(g.data);
  const duplicates = Object.fromEntries(
    members.filter((m) => m.duplicate_of != null).map((m) => [m.session_id, m.duplicate_of!]),
  );
  const visible = new Set(members.filter((m) => m.session).map((m) => m.session_id));
  const phones = walkPhones({ sessionIds: members.map((m) => m.session_id), duplicates }, visible);
  const rides = walkRidesOnSession(gt, sessionId);
  const allRides = gt?.rides?.length ?? 0;
  const notes = gt?.notes ?? [];
  const dropped = gt?.dropped ?? [];
  const day = (ms: number) => new Date(ms).toLocaleDateString("en-GB", { timeZone: WALK_TZ });
  const sameDay = day(g.start_ms) === day(g.end_ms);
  const lat = g.lat ?? b?.lat ?? null;
  const lon = g.lon ?? b?.lon ?? null;
  const positionSource = g.lat != null ? g.position_source : b?.lat != null ? "building" : null;
  const locationText = (g.data?.location as { text?: unknown } | undefined)?.text;

  return (
    <section className="rounded-lg border border-neutral-200 bg-white p-4">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <h2 className="font-semibold">Walk</h2>
        <span className="font-mono text-sm text-neutral-500">{g.id}</span>
        <GtStatusBadge status={g.gt_status} />
        {g.legacy && <span className={`${chip} bg-neutral-100 text-neutral-600`}>old lab</span>}
        {g.flags.map((f) => {
          const known = WALK_CHIPS.find((c) => c.flag === f);
          return (
            <span
              key={f}
              title={known?.title ?? f}
              className={`${chip} ${f === "implausible_date" ? "bg-amber-100 text-amber-800" : "bg-neutral-100 text-neutral-600"}`}
            >
              {known?.label ?? f.replaceAll("_", " ")}
            </span>
          );
        })}
      </div>

      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="col-span-2 min-w-0">
          <dt className="text-xs uppercase tracking-wide text-neutral-500">Time (Israel)</dt>
          <dd className="text-sm tabular-nums">
            {formatDateTime(g.start_ms, WALK_TZ)} – {sameDay ? clock(g.end_ms, WALK_TZ) : formatDateTime(g.end_ms, WALK_TZ)}
            <span className="text-neutral-500"> · {formatDuration((g.end_ms - g.start_ms) / 1000)}</span>
          </dd>
        </div>
        <Field label="Phones">{phones}</Field>
        <Field label="GT rides">
          {allRides} · {g.gt_status ?? "pending"}
        </Field>
        <Field label="Temperature">
          <span title={g.temperature_source ?? ""}>
            {g.temperature_c != null ? `${g.temperature_c.toFixed(1)} °C` : "—"}
            {g.weather_c != null && (
              <span className="text-neutral-500"> · weather {g.weather_c.toFixed(1)} °C</span>
            )}
          </span>
        </Field>
        <Field label="Start floor">
          <span title={g.start_floor_source ?? ""}>
            {g.start_floor || "—"}
            {g.start_floor_source && <span className="text-neutral-500"> · {g.start_floor_source}</span>}
          </span>
        </Field>
      </dl>
      {g.temperature_source && (
        <p className="mt-1 truncate text-xs text-neutral-500" title={g.temperature_source}>
          Temperature source: {g.temperature_source}
        </p>
      )}

      <div className="mt-4 grid gap-6 border-t border-neutral-100 pt-3 lg:grid-cols-2">
        <div className="min-w-0">
          <Heading>Recordings</Heading>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-neutral-500">
                <tr>
                  <th className={th}>Recording</th>
                  <th className={th}>User</th>
                  <th className={th}>Phone</th>
                  <th className={th}>Start</th>
                  <th className={`${th} text-right`} title="Its clock minus the reference phone's">
                    Clock offset
                  </th>
                  <th className={th} />
                </tr>
              </thead>
              <tbody>
                {members.map((m) => {
                  const s = m.session;
                  const r = record.get(m.session_id);
                  const start = s?.start_time ? Date.parse(s.start_time) : (r?.start_ms ?? NaN);
                  const current = m.session_id === sessionId;
                  return (
                    <tr
                      key={m.session_id}
                      className={`border-t border-neutral-100 ${current ? "bg-blue-50" : ""} ${s ? "" : "text-neutral-400"}`}
                    >
                      <td className={`${td} whitespace-nowrap tabular-nums`}>
                        {current || !s ? (
                          <span className={current ? "font-semibold" : ""}>#{m.session_id}</span>
                        ) : (
                          <Link href={`/experiments/${m.session_id}`} className="text-blue-700 hover:underline">
                            #{m.session_id}
                          </Link>
                        )}
                      </td>
                      <td className={td}>{s?.username ?? r?.username ?? "—"}</td>
                      <td className={`${td} whitespace-nowrap`}>{s?.device_model ?? r?.device_model ?? "—"}</td>
                      <td className={`${td} whitespace-nowrap tabular-nums`}>
                        {Number.isFinite(start) ? clock(start, timeZone) : "—"}
                      </td>
                      <td className={`${td} whitespace-nowrap text-right tabular-nums`}>
                        {m.clock_offset_ms != null ? `${signed(m.clock_offset_ms / 1000, 2)} s` : "—"}
                      </td>
                      <td className={`${td} space-x-1 whitespace-nowrap`}>
                        {current && <span className={`${chip} bg-blue-100 text-blue-800`}>this one</span>}
                        {m.is_reference && (
                          <span className={`${chip} bg-neutral-100 text-neutral-600`} title="The other phones' clocks are lined up on this one">
                            reference
                          </span>
                        )}
                        {m.duplicate_of != null && (
                          <span className="text-xs text-neutral-500">same recording as #{m.duplicate_of}</span>
                        )}
                        {!s && <span className="text-xs">deleted in the web app</span>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="min-w-0">
          <Heading>Place</Heading>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-2">
            <div className="col-span-2 min-w-0">
              <dt className="text-xs uppercase tracking-wide text-neutral-500">Building</dt>
              <dd className="text-sm" dir="auto">
                {b ? (b.name ?? b.id) : <span className="text-neutral-500">not identified</span>}
              </dd>
            </div>
            {b?.address && (
              <div className="col-span-2 min-w-0">
                <dt className="text-xs uppercase tracking-wide text-neutral-500">Address</dt>
                <dd className="text-sm" dir="auto">
                  {b.address}
                </dd>
              </div>
            )}
            {b && (
              <>
                <Field label="City">
                  <span dir="auto">{b.city || "—"}</span>
                </Field>
                <Field label="Block / parcel">
                  {b.block || "—"} / {b.parcel || "—"}
                </Field>
              </>
            )}
            {typeof locationText === "string" && locationText && (
              <Field label="Typed location">
                <span dir="auto">{locationText}</span>
              </Field>
            )}
            <div className="col-span-2 min-w-0">
              <dt className="text-xs uppercase tracking-wide text-neutral-500">Position</dt>
              <dd className="text-sm">
                {lat != null && lon != null ? (
                  <>
                    <span className="tabular-nums">
                      {lat.toFixed(5)}, {lon.toFixed(5)}
                    </span>
                    <span className="text-neutral-500">
                      {positionSource && ` · ${positionSource}`}
                      {g.started_outdoors != null && ` · started ${g.started_outdoors ? "outdoors" : "indoors"}`}
                    </span>{" "}
                    <a
                      href={`https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=18/${lat}/${lon}`}
                      target="_blank"
                      rel="noreferrer"
                      className="text-blue-700 hover:underline"
                    >
                      OpenStreetMap ↗
                    </a>
                  </>
                ) : (
                  <span className="text-neutral-500">unknown</span>
                )}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      {(b || plans.length > 0) && (
        <div className="mt-4 grid gap-6 border-t border-neutral-100 pt-3 lg:grid-cols-2">
          <div className="min-w-0">
            <Heading>Floors{plan ? ` · ${basename(plan.path)}` : ""}</Heading>
            {plan?.floors?.length ? (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-white text-left text-xs text-neutral-500">
                    <tr>
                      <th className={th}>Floor</th>
                      <th className={`${th} text-right`}>Elevation (m)</th>
                      <th className={`${th} text-right`}>Page</th>
                    </tr>
                  </thead>
                  <tbody>
                    {plan.floors.map((f, i) => (
                      <tr key={`${f.name}-${i}`} className="border-t border-neutral-100" title={f.note ?? ""}>
                        <td className={td} dir="auto">
                          {f.name}
                        </td>
                        <td className={`${td} text-right tabular-nums`}>
                          {f.elevation_m === 0 ? "±0.00" : signed(f.elevation_m, 2)}
                        </td>
                        <td className={`${td} text-right tabular-nums text-neutral-500`}>{f.page ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm text-neutral-500">
                {plan ? "The plan's floors have not been read." : "The GT used no plan."}
              </p>
            )}
          </div>
          <div className="min-w-0">
            <Heading>The building&apos;s plans</Heading>
            {plans.length ? (
              <ul className="space-y-1 text-sm">
                {plans.map((p) => (
                  <PlanItem key={p.path} plan={p} used={p.path === g.plan_path} />
                ))}
              </ul>
            ) : (
              <p className="text-sm text-neutral-500">No plan found for this building.</p>
            )}
            {plan && <PlanNote plan={plan} sessionId={sessionId} viewerPdf={viewerPdf} />}
          </div>
        </div>
      )}

      <div className="mt-4 border-t border-neutral-100 pt-3">
        <Heading>GT rides on this recording&apos;s clock</Heading>
        {rides.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-neutral-500">
                <tr>
                  <th className={th} title="Number of the ride in the walk's GT">#</th>
                  <th className={th}>Start</th>
                  <th className={`${th} text-right`}>Duration</th>
                  <th className={th}>From → to</th>
                  <th className={`${th} text-right`}>Δh (m)</th>
                  <th className={th}>Source</th>
                  <th className={`${th} text-right`} title="Phones agreeing on the height / phones that saw the ride">
                    Agree
                  </th>
                  <th className={`${th} text-right`} title="How far from the plan's floor the barometer ended">
                    Off floor (m)
                  </th>
                  <th className={th} />
                </tr>
              </thead>
              <tbody>
                {rides.map((r) => (
                  <tr key={r.n} className="border-t border-neutral-100">
                    <td className={`${td} tabular-nums text-neutral-500`}>{r.n}</td>
                    <td className={`${td} tabular-nums`}>{clock(r.start_ms, timeZone)}</td>
                    <td className={`${td} text-right tabular-nums`}>{((r.end_ms - r.start_ms) / 1000).toFixed(1)} s</td>
                    <td className={`${td} whitespace-nowrap`}>
                      {r.from_floor || r.to_floor ? `${r.from_floor || "?"} → ${r.to_floor || "?"}` : "—"}
                    </td>
                    <td className={`${td} text-right tabular-nums`}>
                      <span className="text-neutral-400">{r.direction === "up" ? "↑" : "↓"}</span> {signed(r.height_m, 2)}
                    </td>
                    <td className={td}>
                      <span
                        className={`${chip} ${r.source === "floors" ? "bg-green-50 text-green-800" : "bg-neutral-100 text-neutral-600"}`}
                      >
                        {r.source}
                      </span>
                    </td>
                    <td className={`${td} text-right tabular-nums`}>
                      {r.agree}/{r.phones}
                    </td>
                    <td className={`${td} text-right tabular-nums`}>{r.snap_m != null ? r.snap_m.toFixed(2) : "—"}</td>
                    <td className={td}>
                      {r.flagged && <span className={`${chip} bg-amber-100 text-amber-800`}>check</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-neutral-500">
            {allRides ? "None of the walk's rides is whole on this recording." : "The GT has no rides."}
          </p>
        )}
        {rides.length > 0 && rides.length < allRides && (
          <p className="mt-1 text-xs text-neutral-500">
            {allRides - rides.length} of the walk&apos;s {allRides} rides left out: this recording started or stopped
            during them.
          </p>
        )}
      </div>

      {(notes.length > 0 || dropped.length > 0) && (
        <details className="mt-3 text-sm">
          <summary className="cursor-pointer text-neutral-500 hover:text-neutral-900">
            GT notes ({notes.length}) and dropped rides ({dropped.length})
          </summary>
          {notes.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5">
              {notes.map((n, i) => (
                <li key={i} dir="auto">
                  {n}
                </li>
              ))}
            </ul>
          )}
          {dropped.length > 0 && (
            <>
              <h4 className="mt-2 text-xs uppercase tracking-wide text-neutral-500">Dropped rides</h4>
              <ul className="mt-1 list-disc space-y-1 pl-5">
                {dropped.map((d, i) => (
                  <li key={i} dir="auto">
                    {d}
                  </li>
                ))}
              </ul>
            </>
          )}
          {gt?.made_at && <p className="mt-2 text-xs text-neutral-500">GT made {gt.made_at}</p>}
        </details>
      )}
    </section>
  );
}

/**
 * Which PDF the floors come from, and how to see it: the Garamushka viewer
 * below shows the recording's own PDF or the legacy shared plan first, so the
 * walk's plan gets a link of its own when it is not the one shown.
 */
function PlanNote({ plan, sessionId, viewerPdf }: { plan: PlanRow; sessionId: number; viewerPdf?: string | null }) {
  const name = basename(plan.path);
  if (viewerPdf === plan.path) {
    return (
      <p className="mt-2 text-xs text-neutral-500">
        Floors from <span className="font-mono">{name}</span>, the PDF shown under Garamushka below.
      </p>
    );
  }
  if (viewerPdf === null) {
    // The viewer looked for it too and found nothing: the PDF is not in the bucket.
    return (
      <p className="mt-2 text-xs text-neutral-500">
        Floors from <span className="font-mono">{name}</span> (the PDF is not in the bucket).
      </p>
    );
  }
  return (
    <p className="mt-2 text-xs text-neutral-500">
      Floors from <span className="font-mono">{name}</span>
      {viewerPdf && (
        <>
          ; Garamushka below shows <span className="font-mono">{basename(viewerPdf)}</span>
        </>
      )}
      .{" "}
      <a
        href={`/api/sessions/${sessionId}/gramushka?plan=walk`}
        target="_blank"
        rel="noreferrer"
        className="text-blue-700 hover:underline"
      >
        Open {name} ↗
      </a>
    </p>
  );
}

function PlanItem({ plan: p, used }: { plan: PlanRow; used: boolean }) {
  const by = p.extraction?.extracted_by;
  return (
    <li className="flex flex-wrap items-center gap-2">
      <span className="font-mono text-xs" title={p.path}>
        {basename(p.path)}
      </span>
      {used && <span className={`${chip} bg-blue-100 text-blue-800`}>used by the GT</span>}
      <span className="text-xs text-neutral-500">
        {p.floors ? `${p.floors.length} floors` : "floors not read"}
        {typeof by === "string" && by ? ` · read by ${by}` : ""}
      </span>
    </li>
  );
}
