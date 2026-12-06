"""Shared fixtures + a tolerant deep-equality helper.

The regression tests pin the built algorithms' typed methods
(``findSegmentsInData`` / ``predictSegment``) to their research internals
(``detect_raw`` / ``predictWindow``) on a real experiment, so any drift in
output is caught.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

# A stable training experiment that produces many ride segments: Supabase
# session 8 (RoyTurgeman_Haari3_SamsungGalaxyZFlip6_10-4-2026).
_FIXTURE_EXPERIMENT = 8


@pytest.fixture(scope="session")
def acc():
    """Raw accelerometer DataFrame of a real experiment, read with the app's
    :func:`~pyramidElevatorApp.data.dbFetching.dbFetchingExperiment.getSensors` (the local copy,
    else Supabase / Firebase; skipped when it can't be had: no keys, no
    network)."""
    from pyramidElevatorDist import DataNotFoundError
    from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import (
        RemoteFetchError, getSensors,
    )

    try:
        frame = getSensors(_FIXTURE_EXPERIMENT, sensors=("accelerometer",))["accelerometer"]
    except (DataNotFoundError, RemoteFetchError, ImportError, OSError) as e:
        pytest.skip(f"real data unavailable: {e}")
    if frame is None:
        pytest.skip(f"experiment {_FIXTURE_EXPERIMENT} has no accelerometer")
    return frame


def deep_equal(a, b, *, rtol=1e-9, atol=1e-9, path="") -> None:
    """Assert ``a`` and ``b`` are structurally equal.

    Handles nested dict/list/tuple, numpy arrays, and nan-aware float
    comparison with tolerance. Raises AssertionError with a path on mismatch.
    """
    # numpy arrays
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa = np.asarray(a, dtype=float)
        bb = np.asarray(b, dtype=float)
        assert aa.shape == bb.shape, f"{path}: shape {aa.shape} != {bb.shape}"
        assert np.allclose(aa, bb, rtol=rtol, atol=atol, equal_nan=True), (
            f"{path}: arrays differ (max abs diff "
            f"{np.nanmax(np.abs(aa - bb)) if aa.size else 0})"
        )
        return

    if isinstance(a, dict):
        assert isinstance(b, dict), f"{path}: type {type(a)} != {type(b)}"
        assert set(a.keys()) == set(b.keys()), (
            f"{path}: keys {sorted(a.keys())} != {sorted(b.keys())}"
        )
        for k in a:
            deep_equal(a[k], b[k], rtol=rtol, atol=atol, path=f"{path}.{k}")
        return

    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)), f"{path}: {type(a)} != {type(b)}"
        assert len(a) == len(b), f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            deep_equal(x, y, rtol=rtol, atol=atol, path=f"{path}[{i}]")
        return

    if isinstance(a, bool) or isinstance(b, bool):
        assert a == b, f"{path}: {a!r} != {b!r}"
        return

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if math.isnan(af) and math.isnan(bf):
            return
        assert math.isclose(af, bf, rel_tol=rtol, abs_tol=atol), (
            f"{path}: {af!r} != {bf!r}"
        )
        return

    assert a == b, f"{path}: {a!r} != {b!r}"
