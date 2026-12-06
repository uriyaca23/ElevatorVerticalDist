"""A predictor's typed ``predictSegment`` reproduces its research
``predictWindow`` path.

Both run on the same built algorithm; ``predictSegment`` only adds its policy
on top: cut the ride and the 5 s stationary windows from the session and
report the magnitude on the declared ride direction. Pinned here on a real
experiment.
"""
from __future__ import annotations

import math

import pytest

from pyramidElevatorDist import (
    PREDICT_ALGORITHM_CONFIG,
    SEGMENT_ALGORITHM_CONFIG,
    PredictAlgorithm,
    PredictionAlgorithmFactory,
    PredictionInput,
    SegmentationAlgorithmFactory,
)
from pyramidElevatorDist.utils.windows import slice_window, stationary_windows

from .conftest import deep_equal

_ACCEL_ALGORITHMS = [PredictAlgorithm.TRAPEZOID_ACCEL, PredictAlgorithm.ZUPT_ACCEL]

# resample_hz=None keeps everything on the raw acc time base, so the windows
# cut below are the ones predictSegment cuts. The resample path is in
# test_api_resampling.py.
_NATIVE = {"resample_hz": None}


def _predictor(algorithm=PredictAlgorithm.TRAPEZOID_ACCEL):
    return PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(
        algorithm=algorithm, overrides=_NATIVE))


def _rides(acc, n=5):
    rides = SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(
        algorithm="acc_template_match", overrides=_NATIVE,
    )).findSegmentsInData({"accelerometer": acc})
    assert rides, "fixture produced no segments"
    return rides[:n]


def _expected(acc, ride, algorithm, parameters=None):
    t0 = float(acc["timestamp_ms"].iloc[0])
    window = slice_window(acc, t0, ride.start_time, ride.end_time)
    pre, post = stationary_windows(acc, t0, ride.start_time, ride.end_time, 5.0)
    out = _predictor(algorithm).predictWindow(
        window, pre=pre, post=post, parameters=parameters)
    magnitude = abs(out.height_m)
    return out.model_copy(update={
        "direction": ride.direction,
        "height_m": magnitude if ride.direction == "up" else -magnitude,
        "ci_m": out.ci_m if math.isfinite(out.ci_m) else float("nan"),
        "sigma_m": out.sigma_m if math.isfinite(out.sigma_m) else float("nan"),
    })


def _input(acc, ride, **kw):
    return PredictionInput(accelerometer=acc, start_time=ride.start_time,
                           end_time=ride.end_time, direction=ride.direction,
                           **kw)


@pytest.mark.parametrize("algorithm", _ACCEL_ALGORITHMS)
def test_predictSegment_matches_predictWindow(acc, algorithm):
    predictor = _predictor(algorithm)
    for ride in _rides(acc):
        got = predictor.predictSegment(_input(acc, ride))
        deep_equal(got.model_dump(), _expected(acc, ride, algorithm).model_dump(),
                   path=algorithm.value)


def test_manual_parameters_match_predictWindow(acc):
    ride = _rides(acc, 1)[0]
    params = {"W": 1.2, "f": 0.4, "abs_A": 0.6}
    got = _predictor().predictSegment(_input(acc, ride, parameters=params))
    deep_equal(
        got.model_dump(),
        _expected(acc, ride, PredictAlgorithm.TRAPEZOID_ACCEL, params).model_dump(),
    )
    assert got.reject_reason == "manual_override"


def test_manual_parameters_change_the_trapezoid_estimate(acc):
    ride = _rides(acc, 1)[0]
    predictor = _predictor()
    base = predictor.predictSegment(_input(acc, ride))
    overridden = predictor.predictSegment(
        _input(acc, ride, parameters={"W": 2.5, "f": 0.1, "abs_A": 1.5}))
    assert overridden.height_m != pytest.approx(base.height_m)
