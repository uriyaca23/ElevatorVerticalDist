"""A group's GT: the rides its phones' barometers agree on, walked over the
building's floors.

1. Each phone's barometer rides: the pressure-filter segmentor (the GT
   suggestions' segmentor, :func:`uiData.rides.barometerRides`); rides
   under :data:`MIN_RIDE_M` or whose height has the wrong sign are dropped.
2. The phones' clocks are lined up on the phone with the most rides (the
   *reference*): a phone's offset is the median shift of its rides against
   the reference's, at the shift (up to :data:`MAX_OFFSET_MS`) that lines
   up the most of them, so a clock off by more than half a ride still
   lines up.
3. Rides of different phones overlapping by :data:`MATCH_OVERLAP` of the
   shorter are one ride; a ride needs 2 phones (1 in a one-phone group).
   A "ride" the phones' GPS saw outdoors (:func:`dropOutdoorRides`: accurate fixes that move, or
   that are far from the building) was a walk or a drive, not an elevator;
   rides listed by hand (:func:`dropListedRides`: stairs, another
   building) are left out too, and rides listed by hand as two merged
   ones (:func:`splitListedRides`: a short stop every phone's segmentor
   smoothed over) are cut in two.
4. Each phone walks the rides over the floors (:func:`uiData.gramushka.floorWalk`:
   from the start floor, its barometer's change over and between the
   rides, snapped to the nearest floor); a ride's height is the one most
   phones' walks give. A ride that snaps back to the floor it started on
   is dropped. **The GT is the floors' height where the ride matches a
   floor, else the barometer's**: a ride that ends more than
   :data:`uiData.gramushka.SNAP_FLAG_M` from every floor (no match) takes
   the phones' median barometer change at the temperature, as does every
   ride without floors (or a start floor).
5. Every recording of the group gets the rides: its own interval when its
   barometer found the ride, else the consensus shifted to its clock. A
   ride the recording started or stopped during is left out of its GT.

:func:`chooseStartFloor` picks the start floor: one given by hand, the old
experiments' typed one, where the previous walk in the building ended
(the same phones' barometers tracked in between), the entrance (the floor
at ±0.00) when the walk started outdoors, else the floor that best fits
the walks (flagged). The previous walk comes before the GPS: an early fix
of 20 m can come from an upper floor, while the barometer between two
walks shows where the phones went (out to the entrance, or not). But a
previous walk's floor whose walks fit over :data:`PREVIOUS_SLACK_M` worse
than the best fit gives way to it: the previous walk may have ended wrong.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from pyramidElevatorApp.data.uiData import rides as uiRides
from pyramidElevatorApp.data.uiData.gramushka import (SNAP_FLAG_M, Floor, FloorWalk, barometerDh,
                                                      findFloor, floorWalk)

from .grouping import ExperimentGroup
from .store import GtRide, GtSummary, now

__all__ = [
    "MIN_RIDE_M", "MATCH_OVERLAP", "MAX_OFFSET_MS", "ENTRANCE_WITHIN_M", "LABELED_BY",
    "RECORDING_EDGE_MS",
    "RIDE_GPS_ACCURATE_M", "RIDE_GPS_FIXES", "RIDE_MOVED_M", "RIDE_AWAY_M",
    "TEMPERATURE_RANGE_C", "TEMPERATURE_STEP_C",
    "PhoneRide", "LineUp", "phoneRides", "lineUp", "dropOutdoorRides", "dropListedRides",
    "splitListedRides",
    "SKIP_WITHIN_S", "PREVIOUS_SLACK_M", "entranceFloor",
    "fitTemperature", "dropMinorityRides", "duplicateStreams",
    "fitStartFloor", "chooseStartFloor", "buildGt",
]

#: A barometer ride smaller than this (m) is noise.
MIN_RIDE_M = 1.5
#: Two phones' rides overlapping by this share of the shorter are one ride.
MATCH_OVERLAP = 0.5
#: A clock offset larger than this (ms) is a mismatch, not a clock.
MAX_OFFSET_MS = 30_000
#: Another phone's barometer confirms a ride its segmentor missed when its
#: change is within this (m) or this share of the ride's height.
CONFIRM_M = 0.5
CONFIRM_SHARE = 0.2
#: A ride not every phone found is left out when the walks fit the floors
#: this much (m, summed snapping) better without it.
MINORITY_GAIN_M = 0.5
#: Two phones' rides tell their clock offset only when their lengths
#: differ by at most this share of the longer.
SAME_DURATION = 0.3
#: The entrance floor is the one at ±0.00, within this (m).
ENTRANCE_WITHIN_M = 1.5
#: The temperature the walk is worked out at may move this far (°C) from
#: the weather's, in :data:`TEMPERATURE_STEP_C` steps, when that fits the
#: floors clearly better (the shaft's air isn't the street's)…
TEMPERATURE_RANGE_C = 8.0
TEMPERATURE_STEP_C = 1.0
#: …by this share of the misfit at least, and this many metres.
TEMPERATURE_GAIN = 0.2
TEMPERATURE_GAIN_M = 0.5
#: GPS fixes this accurate (m) or better during a ride mean it was outdoors…
RIDE_GPS_ACCURATE_M = 10.0
#: …when there are this many of them…
RIDE_GPS_FIXES = 3
#: …and they move this far (m: an elevator doesn't move sideways), or are
#: this far from the building (m).
RIDE_MOVED_M = 25.0
RIDE_AWAY_M = 150.0
#: ``labeled_by`` / the description's source.
LABELED_BY = "experiment-groups"
#: A recording's GT has only the rides inside it, give or take this much: a
#: ride its recording started or stopped during is left out of its GT.
RECORDING_EDGE_MS = 1_000


@dataclass(frozen=True)
class PhoneRide:
    start_ms: float
    end_ms: float
    direction: str
    height_m: float


@dataclass
class _Cluster:
    direction: str
    rides: dict[int, PhoneRide] = field(default_factory=dict)   # experiment id -> its ride
    starts: list[float] = field(default_factory=list)            # on the reference clock
    ends: list[float] = field(default_factory=list)
    merged: set[int] = field(default_factory=set)                 # saw it merged / unsegmented

    @property
    def seen(self) -> int:
        """How many phones saw the ride: their segmentor found it (on its
        own or merged with the next), or their barometer confirms it."""
        return len(set(self.rides) | self.merged)

    @property
    def start(self) -> float:
        return float(np.median(self.starts))

    @property
    def end(self) -> float:
        return float(np.median(self.ends))


@dataclass
class LineUp:
    """The phones' rides lined up: their offsets and the rides they share."""

    found: dict[int, list[PhoneRide]]
    reference: int
    offsets: dict[int, int]
    clusters: list[_Cluster]
    phones: int                                                   # with a barometer
    dropped: list[str] = field(default_factory=list)              # rides left out, and why

    def interval(self, cluster: _Cluster, experimentId: int) -> tuple[float, float]:
        """The ride's interval on a recording's clock: its own when it found
        the ride, else the consensus shifted by its offset."""
        own = cluster.rides.get(experimentId)
        if own is not None:
            return own.start_ms, own.end_ms
        offset = self.offsets.get(experimentId, 0)
        return cluster.start + offset, cluster.end + offset


def phoneRides(barometer: pd.DataFrame | None) -> list[PhoneRide]:
    """One phone's barometer rides (module doc, step 1)."""
    if barometer is None or not len(barometer):
        return []
    out = []
    for ride in uiRides.barometerRides({"barometer": barometer}):
        h = ride.height_m
        if h is None or not math.isfinite(h) or abs(h) < MIN_RIDE_M:
            continue
        if (h > 0) != (ride.direction == "up"):
            continue
        out.append(PhoneRide(float(ride.start_ms), float(ride.end_ms), ride.direction, float(h)))
    return out


def _share(a0: float, a1: float, b0: float, b1: float) -> float:
    shorter = min(a1 - a0, b1 - b0)
    return (min(a1, b1) - max(a0, b0)) / shorter if shorter > 0 else 0.0


def _clockMatches(rides: list[PhoneRide], refRides: list[PhoneRide],
                  shift: float) -> list[float]:
    """The rides that match a reference ride once moved back by ``shift``
    (same direction, overlapping by :data:`MATCH_OVERLAP`, about as long: a
    merged ride, twice as long, says nothing about the clock), as their
    clock differences from it."""
    diffs = []
    for r in rides:
        s0, s1 = r.start_ms - shift, r.end_ms - shift
        best = max(refRides, key=lambda q: _share(s0, s1, q.start_ms, q.end_ms))
        longer = max(r.end_ms - r.start_ms, best.end_ms - best.start_ms)
        if (best.direction == r.direction
                and _share(s0, s1, best.start_ms, best.end_ms) >= MATCH_OVERLAP
                and abs((r.end_ms - r.start_ms) - (best.end_ms - best.start_ms))
                <= SAME_DURATION * longer):
            diffs.append(((r.start_ms - best.start_ms) + (r.end_ms - best.end_ms)) / 2.0)
    return diffs


def _clockOffset(rides: list[PhoneRide], refRides: list[PhoneRide]) -> int:
    """A phone's clock minus the reference phone's (ms): of the shifts up to
    :data:`MAX_OFFSET_MS` that line one of its rides up with a reference
    ride, the one that matches the most rides (the smallest on a tie), then
    the median of those rides' differences. A clock off by more than half a
    ride still lines up; 0 when nothing matches."""
    candidates = {0.0} | {r.start_ms - q.start_ms for r in rides for q in refRides
                          if r.direction == q.direction
                          and abs(r.start_ms - q.start_ms) <= MAX_OFFSET_MS}
    shift = max(candidates, key=lambda s: (len(_clockMatches(rides, refRides, s)), -abs(s)))
    diffs = _clockMatches(rides, refRides, shift)
    offset = int(round(float(np.median(diffs)))) if diffs else 0
    return offset if abs(offset) <= MAX_OFFSET_MS else 0


def lineUp(found: dict[int, list[PhoneRide]], phones: int | None = None,
           barometers: dict[int, pd.DataFrame | None] | None = None) -> LineUp | None:
    """Steps 2 and 3 of the module doc; ``None`` when no phone found a ride.
    ``phones`` is how many phones the group had (default: one per
    recording in ``found``; a phone that recorded twice counts once). With
    ``barometers``, a phone whose segmentor missed a ride still counts
    when its barometer shows the same height change (:func:`_confirm`)."""
    found = {eid: rs for eid, rs in found.items()}
    withRides = {eid: rs for eid, rs in found.items() if rs}
    if not withRides:
        return None
    reference = min(withRides, key=lambda eid: (-len(withRides[eid]), eid))
    refRides = withRides[reference]
    offsets = {reference: 0}
    for eid, rs in found.items():
        if eid == reference:
            continue
        offsets[eid] = _clockOffset(rs, refRides)

    items = sorted(((r.start_ms - offsets[eid], r.end_ms - offsets[eid], eid, r)
                    for eid, rs in found.items() for r in rs), key=lambda x: (x[0], x[2]))
    clusters: list[_Cluster] = []
    for start, end, eid, ride in items:
        best, bestShare = None, 0.0
        for cluster in clusters[-12:]:
            if eid in cluster.rides or cluster.direction != ride.direction:
                continue
            share = _share(start, end, cluster.start, cluster.end)
            if share >= MATCH_OVERLAP and share > bestShare:
                best, bestShare = cluster, share
        if best is None:
            best = _Cluster(direction=ride.direction)
            clusters.append(best)
        best.rides[eid] = ride
        best.starts.append(start)
        best.ends.append(end)
    _splitMerged(clusters, offsets)
    phones = phones if phones is not None else len(found)
    need = 2 if phones >= 2 else 1
    kept, dropped = [], []
    for c in sorted(clusters, key=lambda c: c.start):
        if c.seen < need and barometers:
            _confirm(c, barometers, offsets)
        if c.seen >= need:
            kept.append(c)
        else:
            heights = [r.height_m for r in c.rides.values()]
            dropped.append(f"{_clock(c.start)} {c.direction} {np.median(heights):+.2f} m: "
                           f"only {c.seen} of {phones} phones")
    return LineUp(found=found, reference=reference, offsets=offsets,
                  clusters=kept, phones=phones, dropped=dropped)


def duplicateStreams(barometers: dict[int, pd.DataFrame | None]) -> dict[int, tuple[int, int]]:
    """Recordings whose barometer is a copy of another's (the same pressure
    samples, maybe shifted in time; seen in the old lab imports): ``{copy:
    (original, shift ms)}``, the original being the lower id. A copy is
    not a second phone."""
    out: dict[int, tuple[int, int]] = {}
    ids = sorted(eid for eid, b in barometers.items() if b is not None and len(b))
    for i, a in enumerate(ids):
        if a in out:
            continue
        pa = barometers[a]["pressure"].to_numpy(dtype=float)
        for c in ids[i + 1:]:
            pc = barometers[c]["pressure"].to_numpy(dtype=float)
            if c not in out and len(pa) == len(pc) and np.array_equal(pa, pc, equal_nan=True):
                shift = int(barometers[c]["timestamp_ms"].iloc[0] - barometers[a]["timestamp_ms"].iloc[0])
                out[c] = (a, shift)
    return out


def _confirm(cluster: _Cluster, barometers: dict[int, pd.DataFrame | None],
             offsets: dict[int, int]) -> None:
    """Add to ``cluster.merged`` the phones whose segmentor missed the ride
    but whose barometer, over the ride's interval on their clock, changes
    the same way: the same sign, within :data:`CONFIRM_M` or
    :data:`CONFIRM_SHARE` of the finders' median height."""
    height = float(np.median([r.height_m for r in cluster.rides.values()]))
    seen = set(cluster.rides) | cluster.merged
    for eid, barometer in barometers.items():
        if eid in seen or barometer is None or not len(barometer):
            continue
        offset = offsets.get(eid, 0)
        dh = barometerDh(barometer, cluster.start + offset, cluster.end + offset, None)
        if (dh is not None and np.sign(dh) == np.sign(height)
                and abs(dh - height) <= max(CONFIRM_M, CONFIRM_SHARE * abs(height))):
            cluster.merged.add(eid)


def _splitMerged(clusters: list[_Cluster], offsets: dict[int, int]) -> None:
    """Take out of its cluster a phone's ride that also covers half of a
    neighbouring cluster that phone isn't in: its segmentor merged two
    rides into one. That phone then walks both rides on the consensus
    intervals (its barometer saw them, only its segmentor didn't split
    them)."""
    for _ in range(2):   # a cluster's span changes once its merged rides leave
        changed = False
        for c in clusters:
            for eid, ride in list(c.rides.items()):
                start, end = ride.start_ms - offsets[eid], ride.end_ms - offsets[eid]
                covered = [other for other in clusters
                           if other is not c and eid not in other.rides
                           and min(end, other.end) - max(start, other.start)
                           >= MATCH_OVERLAP * (other.end - other.start)]
                if covered and len(c.rides) > 1:
                    i = list(c.rides).index(eid)
                    del c.rides[eid], c.starts[i], c.ends[i]
                    for other in [c, *covered]:
                        other.merged.add(eid)
                    changed = True
        if not changed:
            return


def dropOutdoorRides(line: LineUp | None, fixes: pd.DataFrame | None,
                     building: tuple[float, float] | None = None) -> LineUp | None:
    """The line-up without the rides its phones' GPS saw outdoors: at least
    :data:`RIDE_GPS_FIXES` fixes accurate to :data:`RIDE_GPS_ACCURATE_M`
    during the ride that moved :data:`RIDE_MOVED_M` or more, or were
    :data:`RIDE_AWAY_M` or more from ``building`` (lat, lon). ``fixes`` are
    the group's (``timestamp_ms``, ``latitude``, ``longitude``,
    ``accuracy``)."""
    if line is None or fixes is None or not len(fixes):
        return line
    from .location import distanceM

    good = fixes[fixes["accuracy"] <= RIDE_GPS_ACCURATE_M]
    t = good["timestamp_ms"].to_numpy(dtype=float)
    kept = []
    for c in line.clusters:
        inside = good[(t >= c.start) & (t <= c.end)]
        reason = ""
        if len(inside) >= RIDE_GPS_FIXES:
            lat = inside["latitude"].to_numpy(dtype=float)
            lon = inside["longitude"].to_numpy(dtype=float)
            moved = max(distanceM(lat[i], lon[i], lat[j], lon[j])
                        for i in range(len(lat)) for j in range(i + 1, len(lat)))
            away = (distanceM(float(np.median(lat)), float(np.median(lon)), *building)
                    if building is not None else 0.0)
            if moved >= RIDE_MOVED_M:
                reason = f"outdoors and moving ({len(inside)} GPS fixes, {moved:.0f} m)"
            elif away >= RIDE_AWAY_M:
                reason = f"{away:.0f} m from the building ({len(inside)} GPS fixes)"
        if reason:
            heights = [r.height_m for r in c.rides.values()]
            line.dropped.append(f"{_clock(c.start)} {c.direction} {np.median(heights):+.2f} m: "
                                + reason)
        else:
            kept.append(c)
    line.clusters = kept
    return line


def _clock(ms: float) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").tz_convert("Asia/Jerusalem").strftime("%H:%M:%S")


#: A ride listed by hand matches the rides from this long (s) before it
#: starts to this long after it ends.
SKIP_WITHIN_S = 20


def _seconds(clock: str) -> int:
    h, m, s = (int(x) for x in clock.split(":"))
    return h * 3600 + m * 60 + s


def dropListedRides(line: LineUp | None, skips: Iterable) -> LineUp | None:
    """The line-up without the rides listed by hand (``store.SkipRide``:
    ``at``, a local ``HH:MM:SS`` in the ride or within
    :data:`SKIP_WITHIN_S` of it, and a ``reason``): stairs, a ramp, a ride
    in another building."""
    skips = list(skips or [])
    if line is None or not skips:
        return line
    kept = []
    for c in line.clusters:
        start, end = _seconds(_clock(c.start)), _seconds(_clock(c.end))
        hit = next((k for k in skips
                    if start - SKIP_WITHIN_S <= _seconds(k.at) <= end + SKIP_WITHIN_S), None)
        if hit is None:
            kept.append(c)
            continue
        heights = [r.height_m for r in c.rides.values()]
        line.dropped.append(f"{_clock(c.start)} {c.direction} {np.median(heights):+.2f} m: "
                            f"listed by hand: {hit.reason}")
    line.clusters = kept
    return line


def splitListedRides(line: LineUp | None, splits: Iterable,
                     barometers: dict[int, pd.DataFrame | None] | None = None) -> LineUp | None:
    """The line-up with the rides listed by hand cut in two (``store.SplitRide``:
    ``at_ms`` on recording ``experiment``'s clock, the middle of a stop of
    ``stop_s``): two rides with a short stop between them that every phone's
    segmentor merged (one phone seeing them apart is handled by
    :func:`_splitMerged`). Each phone's ride is cut at the same moment on its
    own clock; a leg's height is its barometer's change (else the ride's,
    shared by duration). A split whose time is in no ride is noted in
    ``line.dropped``."""
    splits = list(splits or [])
    if line is None or not splits:
        return line
    for split in sorted(splits, key=lambda s: s.at_ms):
        at = split.at_ms - line.offsets.get(split.experiment, 0)    # the reference clock
        half = 500.0 * split.stop_s
        cluster = next((c for c in line.clusters if c.start + half < at < c.end - half), None)
        if cluster is None:
            line.dropped.append(f"{_clock(at)}: listed to split ({split.reason}), "
                                f"but no ride runs through it")
            continue
        first, second = _Cluster(cluster.direction), _Cluster(cluster.direction)
        for eid, ride in cluster.rides.items():
            offset = line.offsets.get(eid, 0)
            cut = at + offset
            if not ride.start_ms + half < cut < ride.end_ms - half:
                continue        # this phone's ride doesn't run through the stop: leave it out
            for leg, (a, b) in ((first, (ride.start_ms, cut - half)),
                                (second, (cut + half, ride.end_ms))):
                dh = (barometerDh(barometers[eid], a, b, None)
                      if barometers and barometers.get(eid) is not None else None)
                if dh is None:
                    dh = ride.height_m * (b - a) / (ride.end_ms - ride.start_ms - 2 * half)
                leg.rides[eid] = PhoneRide(a, b, ride.direction, float(dh))
                leg.starts.append(a - offset)
                leg.ends.append(b - offset)
        if not first.rides:
            line.dropped.append(f"{_clock(at)}: listed to split ({split.reason}), "
                                f"but no phone's ride runs through the stop")
            continue
        first.merged = set(cluster.merged)
        second.merged = set(cluster.merged)
        i = line.clusters.index(cluster)
        line.clusters[i:i + 1] = [first, second]
    return line


def _rideFrame(line: LineUp, experimentId: int) -> pd.DataFrame:
    rows = []
    for c in line.clusters:
        start, end = line.interval(c, experimentId)
        rows.append({"start_ms": start, "end_ms": end, "type": c.direction,
                     "height_diff_m": None})
    return pd.DataFrame(rows, columns=["start_ms", "end_ms", "type", "height_diff_m"])


def _walks(line: LineUp, barometers: dict[int, pd.DataFrame | None],
           floors: list[Floor] | None, startFloor: str | None,
           temperatureC: float | None, gaps: bool = True) -> dict[int, FloorWalk]:
    return {eid: floorWalk(_rideFrame(line, eid), barometers.get(eid), floors=floors,
                           startFloor=startFloor, temperatureC=temperatureC, gaps=gaps)
            for eid in line.found if barometers.get(eid) is not None}


def _misfit(walks: dict[int, FloorWalk]) -> float:
    """How badly the walks fit: the phones' median summed snap distance."""
    totals = [sum(s.snap_m or 0.0 for s in w.steps) for w in walks.values() if w.snapped]
    return float(np.median(totals)) if totals else math.inf


def _bestWalks(line: LineUp, barometers: dict[int, pd.DataFrame | None],
               floors: list[Floor] | None, startFloor: str | None,
               temperatureC: float | None) -> tuple[dict[int, FloorWalk], bool]:
    """The walks with the time between rides walked (stairs) or not (each
    ride from where the last one ended), whichever fits the floors better;
    and whether the gaps were walked."""
    withGaps = _walks(line, barometers, floors, startFloor, temperatureC, gaps=True)
    if not floors:
        return withGaps, True
    noGaps = _walks(line, barometers, floors, startFloor, temperatureC, gaps=False)
    return (noGaps, False) if _misfit(noGaps) < _misfit(withGaps) - 0.5 else (withGaps, True)


def entranceFloor(floors: list[Floor]) -> Floor | None:
    """The floor at ±0.00 (the entrance, by the plans' convention)."""
    if not floors:
        return None
    nearest = min(floors, key=lambda f: abs(f.elevation_m))
    return nearest if abs(nearest.elevation_m) <= ENTRANCE_WITHIN_M else None


def fitStartFloor(line: LineUp, barometers: dict[int, pd.DataFrame | None],
                  floors: list[Floor], temperatureC: float | None) -> tuple[str, float] | None:
    """The start floor whose walks snap closest (the phones' median of the
    summed snap distances), ties to the floor nearest ±0.00."""
    scores = []
    for floor in floors:
        walks, _ = _bestWalks(line, barometers, floors, floor.name, temperatureC)
        misfit = _misfit(walks)
        if math.isfinite(misfit):
            scores.append((round(misfit, 2), abs(floor.elevation_m), floor.name))
    if not scores:
        return None
    score, _, name = min(scores)
    return name, score


def dropMinorityRides(line: LineUp | None, barometers: dict[int, pd.DataFrame | None],
                      floors: list[Floor] | None, startFloor: str | None,
                      temperatureC: float | None) -> list[str]:
    """Leave out, one at a time, each ride that not all the phones' segmentors
    found when the walks fit the floors at least :data:`MINORITY_GAIN_M`
    better without it (a door or the air in the lobby, not a ride; a ride
    that fits stays). Changes ``line``; returns what it dropped."""
    if line is None or not floors or startFloor is None:
        return []
    out = []
    for c in [c for c in line.clusters if c.seen < line.phones]:
        fit = lambda: _misfit(_bestWalks(line, barometers, floors, startFloor,  # noqa: E731
                                         temperatureC)[0])
        withIt = fit()
        line.clusters.remove(c)
        without = fit()
        if math.isfinite(withIt) and without <= withIt - MINORITY_GAIN_M:
            heights = [r.height_m for r in c.rides.values()]
            why = (f"{_clock(c.start)} {c.direction} {np.median(heights):+.2f} m: only "
                   f"{c.seen} of {line.phones} phones, and the walk fits the floors "
                   f"{withIt - without:.1f} m better without it")
            line.dropped.append(why)
            out.append(why)
        else:
            line.clusters.append(c)
            line.clusters.sort(key=lambda x: x.start)
    return out


def fitTemperature(line: LineUp | None, barometers: dict[int, pd.DataFrame | None],
                   floors: list[Floor] | None, startFloor: str | None,
                   weatherC: float | None) -> tuple[float | None, str]:
    """The temperature to walk the rides at: the weather's, unless one
    within :data:`TEMPERATURE_RANGE_C` of it fits the floors clearly better
    (the air in the shaft); ``(°C, why)``."""
    if line is None or not floors or startFloor is None or weatherC is None or not line.clusters:
        return weatherC, "the weather's"
    at = lambda c: _misfit(_bestWalks(line, barometers, floors, startFloor, c)[0])  # noqa: E731
    base = at(weatherC)
    steps = int(TEMPERATURE_RANGE_C / TEMPERATURE_STEP_C)
    best = min(((at(weatherC + k * TEMPERATURE_STEP_C), abs(k), weatherC + k * TEMPERATURE_STEP_C)
                for k in range(-steps, steps + 1)))
    misfit, _, temperature = best
    if (math.isfinite(base) and base - misfit >= TEMPERATURE_GAIN_M
            and misfit <= (1 - TEMPERATURE_GAIN) * base):
        return round(temperature, 1), (f"fitted to the floors: {temperature:g} °C fits "
                                       f"{misfit:.1f} m of snapping against {base:.1f} m at "
                                       f"the weather's {weatherC:g} °C")
    return weatherC, "the weather's"


#: The previous walk's floor is kept only when the walks from it fit the
#: floors at most this much worse (m, the summed snaps) than the best start
#: floor's: a wrong floor at the end of one walk mustn't carry on.
PREVIOUS_SLACK_M = 1.0


def chooseStartFloor(floors: list[Floor] | None, *, given: str | None = None,
                     typed: str | None = None, startedOutdoors: bool | None = None,
                     previous: str | None = None, line: LineUp | None = None,
                     barometers: dict[int, pd.DataFrame | None] | None = None,
                     temperatureC: float | None = None) -> tuple[str | None, str]:
    """``(floor name, how it was chosen)`` (module doc); ``(None, why)``
    when there are no floors."""
    if not floors:
        return None, "no floors"
    for name, source in ((given, "given"), (typed, "metadata")):
        if name:
            floor = findFloor(floors, name)
            if floor is not None:
                return floor.name, source
    if previous:
        floor = findFloor(floors, previous)
        if floor is not None:
            if line is not None and barometers:
                fit = fitStartFloor(line, barometers, floors, temperatureC)
                own = _misfit(_bestWalks(line, barometers, floors, floor.name, temperatureC)[0])
                if fit is not None and fit[0] != floor.name and own > fit[1] + PREVIOUS_SLACK_M:
                    return fit[0], "best fit"
            return floor.name, "previous walk"
    if startedOutdoors:
        floor = entranceFloor(floors)
        if floor is not None:
            return floor.name, "entrance (started outdoors)"
    if line is not None and barometers:
        fit = fitStartFloor(line, barometers, floors, temperatureC)
        if fit is not None:
            return fit[0], "best fit"
    floor = entranceFloor(floors)
    return (floor.name, "entrance (assumed)") if floor else (None, "unknown")


def _twinOffsets(group: ExperimentGroup, line: LineUp) -> None:
    """A recording uploaded as two rows (the same phone, the same start and
    end to the millisecond, its files split between them) has one clock: a
    row with no offset of its own (no barometer, or none read) takes its
    twin's, so its GT is on its own clock, not the reference phone's."""
    for m in group.members:
        if m.id in line.offsets:
            continue
        twin = next((o for o in group.members if o.id != m.id and o.id in line.offsets
                     and (o.device, o.start_ms, o.end_ms) == (m.device, m.start_ms, m.end_ms)),
                    None)
        if twin is not None:
            line.offsets[m.id] = line.offsets[twin.id]


def _vote(values: list[float]) -> tuple[float, int]:
    counts = Counter(round(v, 2) for v in values)
    top = max(counts.values())
    tied = [v for v, n in counts.items() if n == top]
    middle = float(np.median(values))
    choice = min(tied, key=lambda v: abs(v - middle))
    return choice, top


def buildGt(group: ExperimentGroup, barometers: dict[int, pd.DataFrame | None], *,
            floors: list[Floor] | None, startFloor: str | None,
            startFloorSource: str = "", temperatureC: float | None = None,
            building: str | None = None, plan: str | None = None,
            line: LineUp | None = None) -> tuple[GtSummary, dict[int, pd.DataFrame]]:
    """The group's GT (module doc): the summary, and a GT table per
    recording (``start_ms``, ``end_ms``, ``type``, ``height_diff_m``,
    ``description``)."""
    summary = GtSummary(made_at=now(), building=building, plan=plan,
                        temperature_c=temperatureC, start_floor_source=startFloorSource)
    if line is None:
        line = lineUp({eid: phoneRides(b) for eid, b in barometers.items() if b is not None},
                      barometers=barometers, phones=len({m.device for m in group.members if m.id in barometers}))
    if line is None:
        summary.notes.append("no phone's barometer found a ride")
        return summary, {m.id: _frame([]) for m in group.members}
    summary.dropped.extend(line.dropped)
    _twinOffsets(group, line)
    summary.reference = line.reference
    summary.offsets_ms = {str(k): int(v) for k, v in line.offsets.items()}
    walks, gapsWalked = _bestWalks(line, barometers, floors, startFloor, temperatureC)
    summary.gaps_walked = gapsWalked
    if not gapsWalked:
        summary.notes.append("each ride starts where the last one ended: walking the time "
                             "between rides fit the floors worse (pressure offsets going "
                             "in and out?)")
    snapped = bool(walks) and all(w.snapped for w in walks.values())
    summary.snapped = snapped
    summary.start_floor = next((w.start_floor for w in walks.values() if w.snapped), "")
    for w in walks.values():
        summary.notes.extend(n for n in w.notes if n not in summary.notes)

    kept: list[tuple[_Cluster, GtRide]] = []
    for k, cluster in enumerate(line.clusters):
        steps = {eid: w.steps[k] for eid, w in walks.items() if k < len(w.steps)}
        match = snapped
        if snapped:
            height, agree = _vote([s.height_m for s in steps.values()])
            winners = [s for s in steps.values() if round(s.height_m, 2) == height]
            fromFloor = Counter(s.from_floor for s in winners).most_common(1)[0][0]
            toFloor = Counter(s.to_floor for s in winners).most_common(1)[0][0]
            snaps = [s.snap_m for s in steps.values() if s.snap_m is not None]
            snap = float(np.median(snaps)) if snaps else None
            flagged = any(s.flagged for s in winners) or agree < len(steps) / 2
            baro = [s.barometer_m for s in steps.values() if s.barometer_m is not None]
            if snap is not None and snap > SNAP_FLAG_M and baro:
                # no floor near where it ended: the barometer's height, not a floor's
                height, match, flagged = round(float(np.median(baro)), 2), False, True
        else:
            heights = [s.barometer_m for s in steps.values() if s.barometer_m is not None]
            heights = heights or [r.height_m for r in cluster.rides.values()]
            height = round(float(np.median(heights)), 2)
            near = max(CONFIRM_M, CONFIRM_SHARE * abs(height))
            agree = sum(abs(h - height) <= near for h in heights)
            fromFloor = toFloor = ""
            snap, flagged, match = None, False, False
        when = pd.Timestamp(cluster.start, unit="ms", tz="UTC").tz_convert("Asia/Jerusalem")
        if snapped and height == 0:
            summary.dropped.append(f"{when:%H:%M:%S} {cluster.direction}: snapped back to "
                                   f"{fromFloor} ({cluster.seen} phones)")
            continue
        direction = "up" if height > 0 else "down"
        if direction != cluster.direction:
            flagged = True
            summary.notes.append(f"{when:%H:%M:%S}: the barometer said {cluster.direction}, "
                                 f"the floors {direction}")
        intervals = {}
        for m in group.members:
            start, end = line.interval(cluster, m.id)
            if start >= m.start_ms - RECORDING_EDGE_MS and end <= m.end_ms + RECORDING_EDGE_MS:
                intervals[str(m.id)] = [int(round(start)), int(round(end))]
            elif end > m.start_ms and start < m.end_ms:
                cut = "started" if start < m.start_ms else "stopped"
                summary.dropped.append(f"{when:%H:%M:%S} {direction} {height:+.2f} m: not in "
                                       f"{m.id}'s GT, its recording {cut} during the ride")
        kept.append((cluster, GtRide(
            start_ms=int(round(cluster.start)), end_ms=int(round(cluster.end)),
            direction=direction, height_m=float(height), from_floor=fromFloor,
            # a phone whose barometer gives the ride's height saw it (as in _confirm)
            to_floor=toFloor, phones=max(cluster.seen, int(agree)), agree=int(agree),
            snap_m=None if snap is None else round(snap, 2), floor_match=bool(match),
            flagged=bool(flagged), intervals=intervals)))
    summary.rides = [r for _, r in kept]

    frames = {}
    for m in group.members:
        rows = []
        for _, ride in kept:
            interval = ride.intervals.get(str(m.id))
            if interval is None:
                continue
            what = (f"{ride.from_floor}→{ride.to_floor}" if ride.floor_match
                    else f"barometer Δh (no floor within {SNAP_FLAG_M:g} m of "
                         f"{ride.from_floor}→{ride.to_floor})" if snapped
                    else "barometer Δh, not snapped")
            rows.append({"start_ms": interval[0], "end_ms": interval[1],
                         "type": ride.direction, "height_diff_m": ride.height_m,
                         "description": f"{LABELED_BY} {group.id} · {what} · "
                                        f"{ride.agree}/{ride.phones} phones"
                                        + (" · check" if ride.flagged else "")})
        frames[m.id] = _frame(rows)
    return summary, frames


def _frame(rows: Iterable[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=["start_ms", "end_ms", "type",
                                             "height_diff_m", "description"])
