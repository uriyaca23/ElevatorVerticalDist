"""A run's stays and movements, for the run page's map (no storage here).

The gps_stay detector cuts a run's GPS into stays and movements.
:func:`runTimeline` keeps what the map draws of them, which stays small
however long the run is (two months of 1 Hz GPS are some five million
fixes): a stay is its centre, radius, times and fix count; a movement is
its path, simplified (Douglas–Peucker to :data:`PATH_TOLERANCE_M`) and cut
to at most :data:`MAX_PATH_POINTS` points. :meth:`Timeline.places` puts the
stays at one place together (home, work, ...).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .entranceMap import Fixes, _epochMs, _label, _segmentMs

__all__ = ["PATH_TOLERANCE_M", "MAX_PATH_POINTS", "PLACE_M", "Stay", "Movement",
           "Place", "Timeline", "runTimeline", "simplify", "thinIndex"]

#: A movement's drawn path leaves out the fixes within this many metres of
#: the line through its neighbours.
PATH_TOLERANCE_M = 10.0
#: A movement's drawn path has at most this many points.
MAX_PATH_POINTS = 300
#: Stays whose centres are closer than this (m) are at one place.
PLACE_M = 75.0

_EARTH_RADIUS_M = 6_371_000.0
_STAY, _MOVEMENT = "stay", "movement"


class Stay(BaseModel):
    start_ms: int
    end_ms: int
    lat: float
    lon: float
    radius_m: float = 0.0
    fixes: int = 0
    probability: float = 1.0

    @property
    def duration_s(self) -> float:
        return max(0, self.end_ms - self.start_ms) / 1000.0


class Movement(BaseModel):
    start_ms: int
    end_ms: int
    #: fixes in the movement (the path keeps some of them)
    fixes: int = 0
    #: along the simplified path
    distance_m: float = 0.0
    path: Fixes = Field(default_factory=Fixes)

    @property
    def duration_s(self) -> float:
        return max(0, self.end_ms - self.start_ms) / 1000.0


class Place(BaseModel):
    """Stays at one place: where (the centre, weighted by time), how often
    and for how long."""

    lat: float
    lon: float
    radius_m: float
    stays: int
    total_s: float
    longest_s: float
    first_ms: int
    last_ms: int


class Timeline(BaseModel):
    stays: list[Stay] = Field(default_factory=list)
    movements: list[Movement] = Field(default_factory=list)

    def places(self, withinM: float = PLACE_M) -> list[Place]:
        """The stays put together by place (the longest stay of a place
        first claims the stays within ``withinM`` of it), most time first."""
        groups: list[list[Stay]] = []
        centres: list[tuple[float, float]] = []
        for stay in sorted(self.stays, key=lambda s: -s.duration_s):
            near = [i for i, c in enumerate(centres)
                    if _metres(c[0], c[1], stay.lat, stay.lon) <= withinM]
            if near:
                i = min(near, key=lambda i: _metres(*centres[i], stay.lat, stay.lon))
                groups[i].append(stay)
            else:
                groups.append([stay])
                centres.append((stay.lat, stay.lon))
        places = [_place(group) for group in groups]
        return sorted(places, key=lambda p: -p.total_s)

    def distance_m(self) -> float:
        return float(sum(m.distance_m for m in self.movements))

    def bounds(self) -> tuple[float, float, float, float] | None:
        """``(min_lon, min_lat, max_lon, max_lat)`` of the stays and paths."""
        lats = [s.lat for s in self.stays] + [v for m in self.movements for v in m.path.lat]
        lons = [s.lon for s in self.stays] + [v for m in self.movements for v in m.path.lon]
        if not lats:
            return None
        return min(lons), min(lats), max(lons), max(lats)


def _place(stays: list[Stay]) -> Place:
    weights = np.array([max(s.duration_s, 1.0) for s in stays])
    lat = float(np.average([s.lat for s in stays], weights=weights))
    lon = float(np.average([s.lon for s in stays], weights=weights))
    return Place(
        lat=lat, lon=lon,
        radius_m=max(_metres(lat, lon, s.lat, s.lon) + s.radius_m for s in stays),
        stays=len(stays), total_s=float(sum(s.duration_s for s in stays)),
        longest_s=max(s.duration_s for s in stays),
        first_ms=min(s.start_ms for s in stays), last_ms=max(s.end_ms for s in stays))


# --------------------------------------------------------------------------
# From the detector's segments
# --------------------------------------------------------------------------

def runTimeline(track: pd.DataFrame, segments: Sequence[Any]) -> Timeline:
    """The stays and movements of the detector's ``segments`` over
    ``track`` (its input: UTC ``timestamp``, ``lat``, ``lon``; the
    segments' ``startIndex`` / ``endIndex`` index its rows). The unknown
    stretches (no GPS) are left out."""
    if not len(track):
        return Timeline()
    t_ms = _epochMs(track["timestamp"])
    lat = track["lat"].to_numpy(dtype=float)
    lon = track["lon"].to_numpy(dtype=float)
    stays, movements = [], []
    for segment in segments:
        label = _label(segment)
        if label not in (_STAY, _MOVEMENT):
            continue
        lo = max(0, int(segment.startIndex))
        hi = min(len(track) - 1, int(segment.endIndex))
        if hi < lo:
            continue
        start = _segmentMs(segment.startTime)
        end = max(start, _segmentMs(segment.endTime))
        if label == _STAY:
            stays.append(Stay(
                start_ms=start, end_ms=end,
                lat=float(getattr(segment, "centerLat", np.mean(lat[lo:hi + 1]))),
                lon=float(getattr(segment, "centerLon", np.mean(lon[lo:hi + 1]))),
                radius_m=float(getattr(segment, "radiusMeters", 0.0)),
                fixes=int(getattr(segment, "pointCount", hi - lo + 1)),
                probability=float(getattr(segment, "probability", 1.0))))
            continue
        keep = lo + simplify(lat[lo:hi + 1], lon[lo:hi + 1], PATH_TOLERANCE_M)
        keep = keep[thinIndex(len(keep), MAX_PATH_POINTS)]
        movements.append(Movement(
            start_ms=start, end_ms=end, fixes=hi - lo + 1,
            distance_m=_pathLength(lat[keep], lon[keep]),
            path=Fixes(lat=lat[keep].tolist(), lon=lon[keep].tolist(),
                       t_ms=[int(v) for v in t_ms[keep]])))
    return Timeline(stays=stays, movements=movements)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def simplify(lat: Sequence[float], lon: Sequence[float], toleranceM: float) -> np.ndarray:
    """The indices of the points a Douglas–Peucker simplification keeps: the
    ends, and every point further than ``toleranceM`` metres from the line
    through the kept points around it."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    n = len(lat)
    if n <= 2:
        return np.arange(n)
    x, y = _project(lat, lon)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        px, py = x[a + 1:b] - x[a], y[a + 1:b] - y[a]
        dx, dy = x[b] - x[a], y[b] - y[a]
        length = math.hypot(dx, dy)
        dist = (np.abs(dy * px - dx * py) / length if length > 0
                else np.hypot(px, py))
        i = int(np.argmax(dist))
        if dist[i] > toleranceM:
            k = a + 1 + i
            keep[k] = True
            stack += [(a, k), (k, b)]
    return np.flatnonzero(keep)


def thinIndex(n: int, maxPoints: int) -> np.ndarray:
    """The indices of an even sample of at most ``maxPoints`` of ``n``
    points, the first and the last among them."""
    if n <= maxPoints:
        return np.arange(n)
    if maxPoints <= 1:
        return np.array([0])
    return np.unique(np.linspace(0, n - 1, maxPoints).round().astype(int))


def _project(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local east / north metres around the points' first point."""
    cos0 = math.cos(math.radians(float(lat[0])))
    east = np.radians(lon - lon[0]) * cos0 * _EARTH_RADIUS_M
    north = np.radians(lat - lat[0]) * _EARTH_RADIUS_M
    return east, north


def _pathLength(lat: np.ndarray, lon: np.ndarray) -> float:
    if len(lat) < 2:
        return 0.0
    x, y = _project(lat, lon)
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def _metres(latA: float, lonA: float, latB: float, lonB: float) -> float:
    cos0 = math.cos(math.radians((latA + latB) / 2.0))
    dy = math.radians(latB - latA) * _EARTH_RADIUS_M
    dx = math.radians(lonB - lonA) * _EARTH_RADIUS_M * cos0
    return math.hypot(dx, dy)
