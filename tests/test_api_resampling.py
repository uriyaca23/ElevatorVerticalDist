"""The deployed algorithms normalize external data to a uniform 50 Hz grid.

External callers may send accelerometer data at any (even variable) sample
rate, so each accelerometer algorithm's ``hyperparameters.yaml`` sets
``resample_hz: 50`` and the algorithm resamples its own input. These tests
cover the resample helper and pin the deployed path against "explicitly
resample, then run with a ``resample_hz: None`` override":

* Segmentation resamples the whole trace (the detector sees it whole), so the
  two paths are bit-identical.
* Prediction resamples each ride/pre/post window independently, so the two
  paths differ only by a sub-sample resample phase at the window boundaries —
  the predicted Δh agrees to within a few cm, not bit-for-bit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pyramidElevatorDist import (
    PREDICT_ALGORITHM_CONFIG,
    SEGMENT_ALGORITHM_CONFIG,
    PredictionAlgorithmFactory,
    SegmentationAlgorithmFactory,
)
from pyramidElevatorDist.utils.resampling import resample_frame

from .conftest import deep_equal


def _segmentor(**overrides):
    return SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(
        algorithm="acc_template_match", overrides=overrides))


def _predictor(algorithm, **overrides):
    return PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(
        algorithm=algorithm, overrides=overrides))


RESAMPLE_TARGET_HZ = _segmentor().config.resample_hz
_PERIOD_MS = 1000.0 / RESAMPLE_TARGET_HZ  # 20 ms


def _resample_acc(acc):
    return resample_frame(acc, RESAMPLE_TARGET_HZ)


def _find(acc, **overrides):
    return _segmentor(**overrides).findSegmentsInData({"accelerometer": acc})


def test_every_accelerometer_algorithm_resamples_to_the_same_grid():
    assert RESAMPLE_TARGET_HZ == 50
    for algorithm in ("trapezoid_accel", "zupt_accel"):
        assert _predictor(algorithm).config.resample_hz == RESAMPLE_TARGET_HZ


def _synthetic(rate_hz: float, dur_s: float = 30.0) -> pd.DataFrame:
    n = int(dur_s * rate_hz)
    ts = np.round(np.arange(n) * (1000.0 / rate_hz)).astype("int64")
    wobble = 0.2 * np.sin(np.arange(n) / 40.0)
    return pd.DataFrame(
        {"timestamp_ms": ts, "x": wobble, "y": wobble * 0.0, "z": 9.81 + wobble}
    )


def test_resample_normalizes_odd_rate_to_50hz():
    out = _resample_acc(_synthetic(33.0))  # 33 Hz in
    dt = float(np.median(np.diff(out["timestamp_ms"].to_numpy(float))))
    assert abs(dt - _PERIOD_MS) < 1.0  # lands on a ~20 ms grid


def test_resample_preserves_t0_and_span():
    df = _synthetic(37.0)
    out = _resample_acc(df)
    assert int(out["timestamp_ms"].iloc[0]) == int(df["timestamp_ms"].iloc[0])
    raw_span = int(df["timestamp_ms"].iloc[-1] - df["timestamp_ms"].iloc[0])
    out_span = int(out["timestamp_ms"].iloc[-1] - out["timestamp_ms"].iloc[0])
    assert abs(out_span - raw_span) <= _PERIOD_MS + 1


def test_resample_noop_on_unusable():
    assert _resample_acc(None) is None
    one = pd.DataFrame({"timestamp_ms": [0], "x": [0.0], "y": [0.0], "z": [9.8]})
    assert len(_resample_acc(one)) == 1  # <2 rows: returned unchanged
    nocol = pd.DataFrame({"x": [0.0, 1.0]})
    assert _resample_acc(nocol) is nocol  # missing timestamp_ms: unchanged


def test_findSegmentsInData_default_equals_preresampled(acc):
    """Deployed (resample_hz=50) == explicitly resample, then native."""
    got = _find(acc)
    expected = _find(_resample_acc(acc), resample_hz=None)
    assert len(got) == len(expected)
    deep_equal([g.model_dump() for g in got],
               [e.model_dump() for e in expected])


def test_findSegmentsInData_default_finds_rides(acc):
    assert _find(acc), "default resample path should still detect rides"


def test_predictSegment_default_equals_preresampled(acc):
    """Deployed (resample_hz=50) ≈ explicitly resample, then native.

    The algorithm normalizes each window's cadence itself, so the two paths
    differ only by the sub-sample resample phase at the window boundaries: same
    accept verdict and sign, Δh within a few cm (10 cm tolerance leaves ample
    headroom over the ~3 cm observed while still catching a real regression).
    """
    segs = _find(acc)
    assert segs
    ride = {"start_time": segs[0].start_time, "end_time": segs[0].end_time,
            "direction": segs[0].direction}
    for aid in ("trapezoid_accel", "zupt_accel"):
        g = _predictor(aid).predictSegment({"accelerometer": acc, **ride})
        e = _predictor(aid, resample_hz=None).predictSegment(
            {"accelerometer": _resample_acc(acc), **ride})
        assert g.accepted == e.accepted, f"{aid}: accept verdict differs"
        gh, eh = float(g.height_m), float(e.height_m)
        if np.isnan(gh) or np.isnan(eh):
            assert np.isnan(gh) and np.isnan(eh), f"{aid}: one Δh is nan"
            continue
        assert np.sign(gh) == np.sign(eh), f"{aid}: Δh sign flip {gh} vs {eh}"
        assert abs(gh - eh) <= 0.10, f"{aid}: |Δh| gap {abs(gh - eh):.4f} m > 0.10"
