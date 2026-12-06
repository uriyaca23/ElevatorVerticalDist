"""Where a group's walk was: its position from the phones' GPS.

The phones lose GPS indoors, so the building is where the fixes stop: the
position is the median of the last :data:`ENTRY_FIXES` accurate fixes
before the longest stretch without one (:data:`INDOOR_GAP_S` or more, the
walk's start and end included). A walk with no such stretch gets the
median of all its accurate fixes. ``started_outdoors`` (accurate fixes in
the walk's first :data:`STARTED_OUTDOORS_S`) is what the start floor is
inferred from.

A group without any accurate fix borrows the position of the groups just
before and after it on the same day (:data:`NEIGHBOUR_GAP_MIN`), flagged;
the old lab experiments have no GPS and use their typed ``location``.
Positions within :data:`SITE_RADIUS_M` are one *site*.
"""
from __future__ import annotations

import math
import re
from typing import Callable

import numpy as np
import pandas as pd

from .grouping import ExperimentGroup
from .store import GroupRecord, Location, Position

__all__ = [
    "ACCURATE_M", "OUTDOOR_M", "INDOOR_GAP_S", "STARTED_OUTDOORS_S", "ENTRY_FIXES",
    "SITE_RADIUS_M", "NEIGHBOUR_GAP_MIN",
    "groupFixes", "locate", "typedPosition", "borrowFromNeighbours",
    "assignSites", "distanceM",
]

#: A fix this accurate (m) or better counts.
ACCURATE_M = 25.0
#: A fix this accurate (m) or better means the phone is outdoors.
OUTDOOR_M = 20.0
#: This long without an accurate fix (s) is indoors.
INDOOR_GAP_S = 60.0
#: Accurate fixes this soon after the walk's start (s) mean it started outdoors.
STARTED_OUTDOORS_S = 90.0
#: The position is the median of this many fixes before going indoors.
ENTRY_FIXES = 5
#: Positions this close (m) are one site.
SITE_RADIUS_M = 80.0
#: A group without GPS borrows from groups this close in time (min).
NEIGHBOUR_GAP_MIN = 20.0


#: A fix whose clock offset (satellite time minus the phone's clock) is this
#: far (ms) from its recording's is a stale, cached fix: left out.
STALE_FIX_MS = 60_000
#: A group whose phones' clock is this far (ms) from satellite time gets its
#: real time for the weather (``Location.clock_offset_ms``).
CLOCK_OFF_MS = 3_600_000


def clockOffsetMs(gps: pd.DataFrame | None) -> float | None:
    """Satellite time minus the phone's clock (ms): the median of ``timeUTC
    − timestamp_ms`` over the ``gps`` provider's fixes (a fused or network
    fix can be an old, cached one); ``None`` without them."""
    if gps is None or not len(gps) or "timeUTC" not in gps or "provider" not in gps:
        return None
    utc = pd.to_numeric(gps["timeUTC"], errors="coerce")
    sat = (gps["provider"] == "gps") & (utc > 0)
    offset = (utc[sat] - pd.to_numeric(gps["timestamp_ms"][sat], errors="coerce")).dropna()
    return float(offset.median()) if len(offset) else None


def groupFixes(group: ExperimentGroup,
               getGps: Callable[[int], pd.DataFrame | None]) -> pd.DataFrame:
    """Every phone's fixes (``timestamp_ms``, ``latitude``, ``longitude``,
    ``accuracy``, ``experiment``, ``clock_offset_ms``), all phones
    together, by time. Stale fixes (a cached position: its own clock offset
    over :data:`STALE_FIX_MS` from its recording's) are left out."""
    frames = []
    for member in group.members:
        if not member.has_gps:
            continue
        gps = getGps(member.id)
        if gps is None or not len(gps):
            continue
        offset = clockOffsetMs(gps)
        if offset is not None:
            own = (pd.to_numeric(gps["timeUTC"], errors="coerce")
                   - pd.to_numeric(gps["timestamp_ms"], errors="coerce"))
            gps = gps[own.isna() | ((own - offset).abs() <= STALE_FIX_MS)]
        g = gps[["timestamp_ms", "latitude", "longitude", "accuracy"]].copy()
        g["experiment"] = member.id
        g["clock_offset_ms"] = offset
        frames.append(g)
    if not frames:
        return pd.DataFrame(columns=["timestamp_ms", "latitude", "longitude",
                                     "accuracy", "experiment", "clock_offset_ms"])
    fixes = pd.concat(frames, ignore_index=True).dropna(subset=["latitude", "longitude"])
    return fixes.sort_values("timestamp_ms", kind="stable").reset_index(drop=True)


def locate(group: ExperimentGroup, fixes: pd.DataFrame) -> Location:
    """The group's position and whether it started outdoors (module doc)."""
    hasGps = any(m.has_gps for m in group.members)
    offsets = (pd.to_numeric(fixes["clock_offset_ms"], errors="coerce").dropna()
               if "clock_offset_ms" in fixes else pd.Series(dtype=float))
    clock = int(offsets.median()) if len(offsets) and abs(offsets.median()) > CLOCK_OFF_MS else None
    good = fixes[fixes["accuracy"] <= ACCURATE_M] if len(fixes) else fixes
    if not len(good):
        return Location(started_outdoors=False if hasGps and len(fixes) else None,
                        fixes=0, clock_offset_ms=clock)
    # one fix per second: the most accurate
    good = (good.assign(second=good["timestamp_ms"] // 1000)
                .sort_values(["second", "accuracy"]).drop_duplicates("second")
                .sort_values("timestamp_ms").reset_index(drop=True))
    t = good["timestamp_ms"].to_numpy(dtype=float)
    # the longest stretch without a fix, the walk's start and end included
    edges = np.concatenate(([float(group.start_ms)], t, [float(group.end_ms)]))
    gaps = np.diff(edges) / 1000.0
    longest = int(np.argmax(gaps))
    if gaps[longest] >= INDOOR_GAP_S and longest > 0:
        before = good.iloc[max(0, longest - ENTRY_FIXES):longest]
        source = "gps_entry"
    elif gaps[longest] >= INDOOR_GAP_S:          # indoors from the start: the first fixes out
        before = good.iloc[:ENTRY_FIXES]
        source = "gps_entry"
    else:
        before, source = good, "gps_median"
    position = Position(lat=float(before["latitude"].median()),
                        lon=float(before["longitude"].median()),
                        source=source, fixes=int(len(good)))
    outdoor = good[good["accuracy"] <= OUTDOOR_M]
    firstFix = (float(outdoor["timestamp_ms"].iloc[0]) - group.start_ms) / 1000.0 \
        if len(outdoor) else None
    return Location(position=position, fixes=int(len(good)),
                    started_outdoors=firstFix is not None and firstFix <= STARTED_OUTDOORS_S,
                    first_fix_s=firstFix, clock_offset_ms=clock)


_COORDS = re.compile(r"^\s*(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)\s*$")


def typedPosition(text: str | None) -> Position | None:
    """The old experiments' typed ``location`` when it is ``lat, lon``."""
    match = _COORDS.match(text or "")
    if match is None:
        return None
    return Position(lat=float(match[1]), lon=float(match[2]), source="metadata")


def borrowFromNeighbours(records: list[GroupRecord]) -> list[str]:
    """Give each new group without a position the position of the groups just
    before / after it on the same day (within :data:`NEIGHBOUR_GAP_MIN`);
    returns the ids that got one. Old groups are left alone."""
    ordered = sorted(records, key=lambda r: r.group.start_ms)
    located = [r for r in ordered if r.location and r.location.position
               and r.location.position.source.startswith("gps")]
    gap = NEIGHBOUR_GAP_MIN * 60_000
    changed = []
    for record in ordered:
        if record.group.legacy or (record.location and record.location.position):
            continue
        day = _day(record.group.start_ms)
        before = [r for r in located if _day(r.group.start_ms) == day
                  and 0 <= record.group.start_ms - r.group.end_ms <= gap]
        after = [r for r in located if _day(r.group.start_ms) == day
                 and 0 <= r.group.start_ms - record.group.end_ms <= gap]
        prev = before[-1] if before else None
        nxt = after[0] if after else None
        if prev is None and nxt is None:
            continue
        location = record.location or Location()
        if prev is not None and nxt is not None:
            a, b = prev.location.position, nxt.location.position
            same = distanceM(a.lat, a.lon, b.lat, b.lon) <= SITE_RADIUS_M
            nearer = (prev if record.group.start_ms - prev.group.end_ms
                      <= nxt.group.start_ms - record.group.end_ms else nxt)
            src = nearer.location.position
            location.position = Position(
                lat=src.lat, lon=src.lon, source="neighbours" if same else "neighbour",
                note=f"from {prev.id} and {nxt.id}" if same
                else f"from {nearer.id}; {prev.id} and {nxt.id} were "
                     f"{distanceM(a.lat, a.lon, b.lat, b.lon):.0f} m apart")
            record.flag("location_from_neighbours" if same else "location_ambiguous")
        else:
            src = prev or nxt
            location.position = Position(lat=src.location.position.lat,
                                         lon=src.location.position.lon,
                                         source="neighbour", note=f"from {src.id}")
            record.flag("location_from_neighbours")
        record.location = location
        changed.append(record.id)
    return changed


def assignSites(records: list[GroupRecord], sites: dict[str, dict]) -> dict[str, dict]:
    """Put every positioned group on a site (an existing one within
    :data:`SITE_RADIUS_M`, else a new one named by its position); returns
    the sites with their groups."""
    for site in sites.values():
        site["groups"] = []
    order = sorted((r for r in records if r.location and r.location.position),
                   key=lambda r: -r.location.position.fixes)
    for record in order:
        p = record.location.position
        best = min(sites.items(), default=None,
                   key=lambda kv: distanceM(p.lat, p.lon, kv[1]["lat"], kv[1]["lon"]))
        if best is None or distanceM(p.lat, p.lon, best[1]["lat"], best[1]["lon"]) > SITE_RADIUS_M:
            siteId = f"s{p.lat:.4f}_{p.lon:.4f}"
            sites[siteId] = {"lat": round(p.lat, 6), "lon": round(p.lon, 6), "groups": []}
        else:
            siteId = best[0]
        sites[siteId]["groups"].append(record.id)
        record.location.site = siteId
    return {k: v for k, v in sites.items() if v["groups"]}


def distanceM(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (m)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def _day(ms: int) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").tz_convert("Asia/Jerusalem").strftime("%Y-%m-%d")
