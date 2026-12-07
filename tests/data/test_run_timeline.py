"""A run's stays and movements for its map (production.timeline): small
whatever the run's length, the stays put together by place."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pyramidElevatorApp.data.uiData.production.entranceMap import (
    MAX_STAY_FIXES, Fixes, _sample,
)
from pyramidElevatorApp.data.uiData.production.timeline import (
    MAX_PATH_POINTS, Stay, Timeline, runTimeline, simplify, thinIndex,
)

T0 = 1_700_000_000_000
HOME, WORK = (32.0853, 34.7818), (32.1093, 34.8380)


def test_simplify_keeps_the_corners_only():
    straight = simplify(np.linspace(32.0, 32.01, 500), np.full(500, 34.8), 5.0)
    assert straight.tolist() == [0, 499]
    # an L: north 1 km, then east 1 km, with 1 m of noise
    rng = np.random.default_rng(0)
    lat = np.r_[np.linspace(32.0, 32.009, 300), np.full(300, 32.009)]
    lon = np.r_[np.full(300, 34.8), np.linspace(34.8, 34.8106, 300)]
    lat = lat + rng.normal(0, 1e-5, lat.size)
    kept = simplify(lat, lon, 10.0)
    assert kept[0] == 0 and kept[-1] == 599 and 3 <= len(kept) <= 6
    assert np.any(np.abs(kept - 300) <= 2)          # the corner
    assert simplify([32.0], [34.8], 10.0).tolist() == [0]


def test_thin_index_is_an_even_sample_with_both_ends():
    assert thinIndex(10, 20).tolist() == list(range(10))
    sample = thinIndex(1_000_000, 4000)
    assert len(sample) == 4000 and sample[0] == 0 and sample[-1] == 999_999
    assert np.all(np.diff(sample) > 0)


def _segment(kind, lo, hi, track, **extra):
    return SimpleNamespace(classification=kind, startIndex=lo, endIndex=hi,
                           startTime=track["timestamp"][lo], endTime=track["timestamp"][hi],
                           **extra)


def test_a_long_run_is_a_few_stays_and_short_paths():
    """A day at 1 Hz: home, a drive, work, a drive back, home."""
    rng = np.random.default_rng(1)
    parts, kinds = [], []
    for kind, a, b, n in (("stay", HOME, HOME, 8 * 3600), ("movement", HOME, WORK, 1800),
                          ("stay", WORK, WORK, 8 * 3600), ("movement", WORK, HOME, 1800),
                          ("stay", HOME, HOME, 6 * 3600)):
        k = np.linspace(0, 1, n)
        noise = 4e-5 if kind == "stay" else 0.0
        parts.append(np.column_stack([a[0] + (b[0] - a[0]) * k + rng.normal(0, noise, n),
                                      a[1] + (b[1] - a[1]) * k + rng.normal(0, noise, n)]))
        kinds.append((kind, n))
    xy = np.vstack(parts)
    track = pd.DataFrame({"timestamp": pd.to_datetime(T0 + np.arange(len(xy)) * 1000,
                                                      unit="ms", utc=True),
                          "lat": xy[:, 0], "lon": xy[:, 1]})
    segments, at = [], 0
    for (kind, n), part in zip(kinds, parts):
        centre = part.mean(axis=0)
        extra = ({"centerLat": centre[0], "centerLon": centre[1], "radiusMeters": 40.0,
                  "pointCount": n} if kind == "stay" else {})
        segments.append(_segment(kind, at, at + n - 1, track, **extra))
        at += n
    segments.append(_segment("unknown", 0, 0, track))

    timeline = runTimeline(track, segments)
    assert [s.fixes for s in timeline.stays] == [8 * 3600, 8 * 3600, 6 * 3600]
    assert len(timeline.movements) == 2
    for move in timeline.movements:
        assert move.fixes == 1800 and 2 <= len(move.path) <= MAX_PATH_POINTS
        assert move.distance_m == pytest.approx(5_900, rel=0.05)   # ~5.9 km HOME→WORK
        assert move.duration_s == pytest.approx(1799)
    # JSON-sized: a few hundred numbers, not ~80,000 fixes
    assert len(timeline.model_dump_json()) < 5_000

    home, work = timeline.places()           # the two home stays are one place
    assert (home.stays, work.stays) == (2, 1)
    assert home.total_s == pytest.approx((8 + 6) * 3600, abs=2)
    assert abs(home.lat - HOME[0]) < 1e-3 and abs(work.lon - WORK[1]) < 1e-3
    lon0, lat0, lon1, lat1 = timeline.bounds()
    assert lat0 < HOME[0] < WORK[0] < lat1 and lon0 < HOME[1] < WORK[1] < lon1


def test_places_join_stays_close_together_only():
    def stay(lat, lon, hours):
        return Stay(start_ms=T0, end_ms=T0 + int(hours * 3_600_000), lat=lat, lon=lon)
    timeline = Timeline(stays=[stay(32.0, 34.8, 10), stay(32.0003, 34.8, 2),   # ~33 m
                               stay(32.01, 34.8, 1)])                          # ~1.1 km
    first, second = timeline.places()
    assert (first.stays, first.total_s) == (2, 12 * 3600)
    assert second.stays == 1 and Timeline().places() == [] and Timeline().bounds() is None


def test_a_stay_keeps_a_sample_of_its_fixes():
    n = 50_000
    fixes = Fixes(lat=list(np.linspace(32, 32.001, n)), lon=[34.8] * n,
                  t_ms=list(range(T0, T0 + n)))
    sample = _sample(fixes, MAX_STAY_FIXES)
    assert len(sample) == MAX_STAY_FIXES
    assert sample.t_ms[0] == T0 and sample.t_ms[-1] == T0 + n - 1
    assert _sample(sample, MAX_STAY_FIXES) is sample
