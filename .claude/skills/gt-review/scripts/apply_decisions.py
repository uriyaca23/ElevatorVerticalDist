"""Apply a gt-review decisions file straight to the recordings' GT (no
experiment-groups workspace record needed).

    uv run python .claude/skills/gt-review/scripts/apply_decisions.py DECISIONS.json [...] \
        [--dry-run] [--confidence high]

For every decision of the chosen confidence:

- ``remove``: on every recording of the group, drop the GT ride that starts
  closest to the decision's ``clock`` (local HH:MM:SS, within 20 s) and
  contains ``at`` when given.
- ``split``: on every recording in ``splits``, cut the GT ride containing
  ``at_ms`` into two at ``at_ms ± stop_s/2``; each leg's height is that
  phone's barometer Δh (level to level), else proportional to duration.

The result is saved as each recording's local GT edit (``uiData.gt.saveLocal``);
nothing goes to Supabase. Prints what it did per recording.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

TZ = "Asia/Jerusalem"
MATCH_S = 20


def _tod(ms: float) -> int:
    t = pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(TZ)
    return t.hour * 3600 + t.minute * 60 + t.second


def _parse(clock: str) -> int:
    h, m, s = (int(x) for x in clock.split(":"))
    return h * 3600 + m * 60 + s


def _diff(a: int, b: int) -> int:
    d = abs(a - b) % 86400
    return min(d, 86400 - d)


def _find_by_clock(gt: pd.DataFrame, clock: str, at: str | None) -> int | None:
    want = _parse(clock)
    best, best_d = None, MATCH_S + 1
    for i, r in gt.iterrows():
        d = _diff(_tod(r["start_ms"]), want)
        if at:
            a = _parse(at)
            inside = _diff(a, _tod(r["start_ms"])) + _diff(a, _tod(r["end_ms"])) <= \
                (r["end_ms"] - r["start_ms"]) / 1000 + 4
            if not inside:
                continue
        if d < best_d:
            best, best_d = i, d
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confidence", default="high", help="comma list: high,medium,low")
    args = ap.parse_args(argv)
    levels = set(args.confidence.split(","))

    from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment as d
    from pyramidElevatorApp.data.uiData import gt as uiGt
    from pyramidElevatorApp.data.uiData.gramushka import barometerDh

    for path in args.files:
        doc = json.loads(Path(path).read_text())
        chosen = [x for x in doc.get("decisions", [])
                  if x.get("action") in ("remove", "split") and x.get("confidence") in levels]
        if not chosen:
            print(f"{doc.get('group')}: nothing to apply")
            continue
        gts = {int(e): uiGt.loadGt(int(e)) for e in doc["recordings"]}
        changed: set[int] = set()
        for x in chosen:
            if x["action"] == "remove":
                for e, gt in gts.items():
                    i = _find_by_clock(gt, x["clock"], x.get("at"))
                    if i is None:
                        print(f"  {doc['group']} exp {e}: no ride at {x['clock']} to remove")
                        continue
                    r = gt.loc[i]
                    print(f"  {doc['group']} exp {e}: remove {r['type']} "
                          f"{pd.Timestamp(int(r['start_ms']), unit='ms', tz='UTC').tz_convert(TZ):%H:%M:%S} "
                          f"{r['height_diff_m']} m  ({x['reason'][:70]})")
                    gts[e] = gt.drop(index=i).reset_index(drop=True)
                    changed.add(e)
            else:
                listed = {int(s["experiment"]) for s in x["splits"]}
                for e in set(gts) - listed:
                    print(f"  {doc['group']} exp {e}: ride {x['clock']} NOT split (no split point given)")
                for s in sorted(x["splits"], key=lambda s: (s["experiment"], -s["at_ms"])):
                    e, at, half = int(s["experiment"]), int(s["at_ms"]), float(s.get("stop_s", 4)) * 500
                    gt = gts.get(e)
                    if gt is None:
                        print(f"  exp {e} not in the group's recordings")
                        continue
                    hit = gt[(gt.start_ms + half < at) & (at < gt.end_ms - half)]
                    if len(hit) != 1:
                        print(f"  {doc['group']} exp {e}: no ride holds {at} ± {half/1000:.1f} s; not split")
                        continue
                    i = hit.index[0]
                    r = gt.loc[i].to_dict()
                    a, b = (int(r["start_ms"]), int(at - half)), (int(at + half), int(r["end_ms"]))
                    baro = d.getSensors(e, sensors=("barometer",)).get("barometer")
                    hs = [barometerDh(baro, *leg, None) if baro is not None and len(baro) else None
                          for leg in (a, b)]
                    total = float(r["height_diff_m"])
                    if any(h is None for h in hs) or abs(sum(hs)) < 0.5 or \
                            (sum(hs) > 0) != (total > 0):
                        dur = [leg[1] - leg[0] for leg in (a, b)]
                        hs = [total * k / sum(dur) for k in dur]
                    else:
                        # keep the GT's own scale (its weather temperature):
                        # the legs share the ride's height in the barometer's ratio
                        hs = [total * h / sum(hs) for h in hs]
                    rows = []
                    for (s0, s1), h in zip((a, b), hs):
                        rows.append({**r, "start_ms": s0, "end_ms": s1, "height_diff_m": round(h, 2),
                                     "description": f"{r.get('description') or ''} · gt-review split"})
                    print(f"  {doc['group']} exp {e}: split {r['type']} {total:+.2f} m -> "
                          f"{hs[0]:+.2f} / {hs[1]:+.2f} m")
                    gts[e] = pd.concat([gt.drop(index=i), pd.DataFrame(rows)]).sort_values(
                        "start_ms").reset_index(drop=True)
                    changed.add(e)
        if not args.dry_run:
            for e in sorted(changed):
                uiGt.saveLocal(e, gts[e])
        print(f"{doc['group']}: {'would change' if args.dry_run else 'saved'} {sorted(changed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
