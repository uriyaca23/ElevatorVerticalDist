"""What the run page's map draws around each house entrance (no storage here).

Like the entrance tab of the gps_stay UI: for an arrival, the stay the user
entered and the movement before it; for a departure, the stay they left and
the movement after it. The movement is cut to the :data:`MOVEMENT_MINUTES`
nearest the switch, the stay is its fixes (an even sample of at most
:data:`MAX_STAY_FIXES` of them: a stay can last days) and their convex hull,
and the switch is the last fix of the old state and the first fix of the new
one.

:func:`entranceContexts` takes what :mod:`.runs` computes — the detector's
input track, its segments and the house-entrance transitions — and returns
one JSON-ready :class:`EntranceContext` per transition.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from pyramidElevatorDist.utils.findPossibleHouseEntrance import MOVE_TO_STAY

__all__ = ["MOVEMENT_MINUTES", "MAX_STAY_FIXES", "Fix", "Fixes", "Hull", "EntranceContext",
           "entranceContexts", "convexHull"]

#: How much of the movement next to the entrance is drawn.
MOVEMENT_MINUTES = 15.0
#: A stay keeps an even sample of at most this many of its fixes (its hull
#: is of all of them).
MAX_STAY_FIXES = 1000

_EARTH_RADIUS_M = 6_371_000.0
_STAY, _MOVEMENT, _UNKNOWN = "stay", "movement", "unknown"


class Fix(BaseModel):
    lat: float
    lon: float
    t_ms: int


class Fixes(BaseModel):
    """GPS fixes as three parallel lists."""

    lat: list[float] = Field(default_factory=list)
    lon: list[float] = Field(default_factory=list)
    t_ms: list[int] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.lat)


class Hull(BaseModel):
    """A convex hull as a lat/lon path: a closed ring, or a line / point when
    the fixes are degenerate."""

    lat: list[float] = Field(default_factory=list)
    lon: list[float] = Field(default_factory=list)
    area_m2: float = 0.0

    @property
    def isPolygon(self) -> bool:
        return len(self.lat) >= 4


class EntranceContext(BaseModel):
    """The GPS around one house entrance.

    When both sides of the switch are stays (the finder's "relocated" pair)
    the travel was never observed: ``movement`` is empty and ``unobserved``
    is set.
    """

    index: int = 0
    arriving: bool
    stay: Fixes = Field(default_factory=Fixes)
    #: Fixes in the whole stay (``stay`` holds a sample of them; 0: a context
    #: stored before this was kept, whose ``stay`` holds them all).
    stay_total: int = 0
    hull: Hull = Field(default_factory=Hull)
    movement: Fixes = Field(default_factory=Fixes)
    #: Fixes in the whole movement segment, before the minutes cut.
    movement_total: int = 0
    movement_minutes: float = MOVEMENT_MINUTES
    #: The first fix of the new state and the last fix of the old one.
    entrance_fix: Fix | None = None
    previous_fix: Fix | None = None
    unobserved: bool = False
    notes: list[str] = Field(default_factory=list)

    @property
    def stayFixes(self) -> int:
        """How many fixes the stay has."""
        return self.stay_total or len(self.stay)

    def bounds(self) -> tuple[float, float, float, float] | None:
        """``(min_lon, min_lat, max_lon, max_lat)`` of everything drawn."""
        lats = [*self.stay.lat, *self.movement.lat, *self.hull.lat]
        lons = [*self.stay.lon, *self.movement.lon, *self.hull.lon]
        for fix in (self.entrance_fix, self.previous_fix):
            if fix is not None:
                lats.append(fix.lat)
                lons.append(fix.lon)
        pairs = [(a, o) for a, o in zip(lats, lons) if math.isfinite(a) and math.isfinite(o)]
        if not pairs:
            return None
        return (min(o for _, o in pairs), min(a for a, _ in pairs),
                max(o for _, o in pairs), max(a for a, _ in pairs))


def entranceContexts(track: pd.DataFrame, segments: Sequence[Any],
                     transitions: Iterable[Any],
                     minutes: float = MOVEMENT_MINUTES) -> list[EntranceContext]:
    """One context per transition, numbered in order.

    ``track`` is the detector's input (UTC ``timestamp``, ``lat``, ``lon``;
    the segments' ``startIndex`` / ``endIndex`` index its rows),
    ``segments`` the detector's output and ``transitions`` the
    ``HouseEntranceTransition`` records found in them.
    """
    t_ms = _epochMs(track["timestamp"]) if len(track) else np.zeros(0, dtype=np.int64)
    chain = _chain(segments)
    return [_context(i, track, t_ms, segments, chain, tr, minutes)
            for i, tr in enumerate(transitions)]


def _context(index: int, track: pd.DataFrame, t_ms: np.ndarray, segments: Sequence[Any],
             chain: list[tuple[int, int, int, str]], transition: Any,
             minutes: float) -> EntranceContext:
    arriving = transition.direction == MOVE_TO_STAY
    timestamp = int(transition.timestamp_ms)
    prevEnd = int(transition.prev_end_timestamp_ms)
    notes: list[str] = []
    stayPos = otherPos = None
    pair = _pair(chain, timestamp, prevEnd)
    if pair is None:
        notes.append("couldn't match this entrance to the stay / movement around it")
    else:
        a, b = pair
        stayPos, otherPos = (b, a) if arriving else (a, b)

    stay = _fixes(track, t_ms, segments[stayPos]) if stayPos is not None else Fixes()
    movement, total, unobserved = Fixes(), 0, False
    if otherPos is not None:
        if _label(segments[otherPos]) == _MOVEMENT:
            movement = _fixes(track, t_ms, segments[otherPos])
            total = len(movement)
            movement = _nearest(movement, arriving, minutes)
        else:
            unobserved = True
            notes.append("stay → stay at another place: the travel between them "
                         "was never observed")
    if getattr(transition, "crossed_unknown", False) and not unobserved:
        notes.append("a stretch with no GPS lies between the movement and the stay")
    return EntranceContext(
        index=index, arriving=arriving, stay=_sample(stay, MAX_STAY_FIXES),
        stay_total=len(stay), hull=convexHull(stay.lat, stay.lon), movement=movement,
        movement_total=total, movement_minutes=float(minutes),
        entrance_fix=_fixAt(track, t_ms, timestamp),
        previous_fix=_fixAt(track, t_ms, prevEnd),
        unobserved=unobserved, notes=notes)


# --------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------

def _label(segment: Any) -> str:
    value = getattr(segment, "classification", None)
    return str(getattr(value, "value", value)).lower()


def _segmentMs(value: Any) -> int:
    """Like the finder: a naive time is UTC."""
    return int(pd.to_datetime(value, utc=True).value // 1_000_000)


def _chain(segments: Sequence[Any]) -> list[tuple[int, int, int, str]]:
    """``(start_ms, end_ms, position, label)`` of the observed segments in the
    order the finder walks them."""
    chain = []
    for position, segment in enumerate(segments):
        label = _label(segment)
        if label == _UNKNOWN:
            continue
        start = _segmentMs(segment.startTime)
        chain.append((start, max(start, _segmentMs(segment.endTime)), position, label))
    chain.sort(key=lambda item: (item[0], item[1]))
    return chain


def _pair(chain: list[tuple[int, int, int, str]], timestamp: int,
          prevEnd: int) -> tuple[int, int] | None:
    """The positions ``(a, b)`` of the adjacent segments the switch was
    between: ``a`` ends at ``prevEnd`` and ``b`` starts at ``timestamp``
    (a departure between two stays is stamped at ``a``'s end)."""
    for (_, aEnd, aPos, aLabel), (bStart, _, bPos, bLabel) in zip(chain, chain[1:]):
        if aEnd != prevEnd:
            continue
        bothStays = aLabel == _STAY and bLabel == _STAY
        if bStart == timestamp or (bothStays and aEnd == timestamp):
            return aPos, bPos
    return None


# --------------------------------------------------------------------------
# Fixes
# --------------------------------------------------------------------------

def _epochMs(times: pd.Series) -> np.ndarray:
    return (pd.to_datetime(times, utc=True).astype("int64") // 1_000_000).to_numpy()


def _fixes(track: pd.DataFrame, t_ms: np.ndarray, segment: Any) -> Fixes:
    """The fixes a segment covers (its inclusive row range)."""
    lo = max(0, int(segment.startIndex))
    hi = min(len(track) - 1, int(segment.endIndex))
    if hi < lo:
        return Fixes()
    rows = track.iloc[lo:hi + 1]
    return Fixes(lat=rows["lat"].astype(float).tolist(),
                 lon=rows["lon"].astype(float).tolist(),
                 t_ms=[int(v) for v in t_ms[lo:hi + 1]])


def _nearest(movement: Fixes, arriving: bool, minutes: float) -> Fixes:
    """The ``minutes`` of the movement nearest the entrance: its end for an
    arrival, its start for a departure."""
    if not minutes or minutes <= 0 or not len(movement):
        return movement
    t = np.asarray(movement.t_ms)
    window = minutes * 60_000.0
    keep = t >= t[-1] - window if arriving else t <= t[0] + window
    return Fixes(lat=[v for v, k in zip(movement.lat, keep) if k],
                 lon=[v for v, k in zip(movement.lon, keep) if k],
                 t_ms=[int(v) for v in t[keep]])


def _sample(fixes: Fixes, maxFixes: int) -> Fixes:
    """An even sample of at most ``maxFixes`` of the fixes, the first and
    the last among them."""
    if len(fixes) <= maxFixes:
        return fixes
    keep = np.unique(np.linspace(0, len(fixes) - 1, maxFixes).round().astype(int))
    return Fixes(lat=[fixes.lat[i] for i in keep], lon=[fixes.lon[i] for i in keep],
                 t_ms=[fixes.t_ms[i] for i in keep])


def _fixAt(track: pd.DataFrame, t_ms: np.ndarray, ms: int) -> Fix | None:
    """The fix at ``ms``, or the nearest one."""
    n = len(t_ms)
    if not n:
        return None
    i = int(np.searchsorted(t_ms, ms))
    j = min((k for k in (i - 1, i) if 0 <= k < n), key=lambda k: abs(int(t_ms[k]) - ms))
    row = track.iloc[j]
    return Fix(lat=float(row["lat"]), lon=float(row["lon"]), t_ms=int(t_ms[j]))


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def convexHull(lat: Sequence[float], lon: Sequence[float]) -> Hull:
    """The convex hull of the fixes (Andrew's monotone chain in local metres)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    keep = np.isfinite(lat) & np.isfinite(lon)
    lat, lon = lat[keep], lon[keep]
    if not len(lat):
        return Hull()
    refLat, refLon = float(lat.mean()), float(lon.mean())
    cos0 = math.cos(math.radians(refLat))
    east = np.radians(lon - refLon) * cos0 * _EARTH_RADIUS_M
    north = np.radians(lat - refLat) * _EARTH_RADIUS_M
    points = np.unique(np.round(np.column_stack([east, north]), 3), axis=0)
    ring = _monotoneChain(points)
    area = 0.0
    if len(ring) >= 3:
        x, y = ring[:, 0], ring[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        ring = np.vstack([ring, ring[:1]])   # closed
    lats = refLat + np.degrees(ring[:, 1] / _EARTH_RADIUS_M)
    lons = refLon + np.degrees(ring[:, 0] / (_EARTH_RADIUS_M * cos0))
    return Hull(lat=lats.tolist(), lon=lons.tolist(), area_m2=area)


def _monotoneChain(points: np.ndarray) -> np.ndarray:
    """Hull vertices, counter-clockwise, of sorted unique 2-D points."""
    if len(points) <= 2:
        return points

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:   # all collinear: the two ends
        return np.array([points[0], points[-1]])
    return hull
