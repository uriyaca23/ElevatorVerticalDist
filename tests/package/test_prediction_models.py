"""Typed prediction results on synthetic rides: happy path, coercion,
algorithm choice, error paths, and behavior pins."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pydantic
import pytest

import pyramidElevatorDist as P

from .conftest import RIDE, make_gyro, make_prs, nan_equal, predictor, segmentor

_START = RIDE["t_c1"] - RIDE["W"]
_END = RIDE["t_c2"] + RIDE["W"]


def _inp(acc, **kw) -> dict:
    return {"accelerometer": acc, "start_time": _START, "end_time": _END,
            "direction": "up", **kw}


def _predict(data, algorithm: str = "trapezoid_accel", **overrides):
    return predictor(algorithm, **overrides).predictSegment(data)


def test_predict_detected_segment(ride_acc):
    s = segmentor().findSegmentsInData({"accelerometer": ride_acc})[0]
    out = _predict(P.PredictionInput(
        accelerometer=ride_acc, start_time=s.start_time, end_time=s.end_time,
        direction=s.direction,
    ))
    assert isinstance(out, P.PredictionOutput)
    assert out.accepted is True
    assert out.direction == "up"
    assert out.height_m > 0
    assert math.isfinite(out.ci_m) and out.ci_m > 0
    assert isinstance(out.additional_graph_data, dict)


def test_trapezoid_graph_data_has_the_sample_times(ride_acc):
    """``timestamp_ms`` is the time (in the input's clock) of each graphed
    sample, next to ``t_sec`` (seconds from the ride window's first sample)."""
    g = _predict(_inp(ride_acc)).additional_graph_data
    ts, t = np.asarray(g["timestamp_ms"], float), np.asarray(g["t_sec"], float)
    assert len(ts) == len(t) == len(g["a_smooth"]) == len(g["a_template"])
    assert np.allclose((ts - ts[0]) / 1000.0, t - t[0]) and np.all(np.diff(ts) > 0)
    t0 = float(ride_acc["timestamp_ms"].iloc[0])
    assert t0 + 1000 * _START - 50 <= ts[0] and ts[-1] <= t0 + 1000 * _END + 50


def test_typed_input_and_mapping_agree(ride_acc):
    a = _predict(P.PredictionInput(**_inp(ride_acc)))
    b = _predict(_inp(ride_acc))
    assert nan_equal(a.model_dump(), b.model_dump())


def test_a_predictor_is_reusable(ride_acc):
    """One built predictor serves many rides; calls do not interact."""
    p = predictor()
    a = p.predictSegment(_inp(ride_acc))
    p.predictSegment(_inp(ride_acc, direction="down"))
    b = p.predictSegment(_inp(ride_acc))
    assert nan_equal(a.model_dump(), b.model_dump())


@pytest.mark.parametrize("algorithm", ["trapezoid_accel", "zupt_accel"])
def test_sign_follows_the_declared_direction(ride_acc, algorithm):
    up = _predict(_inp(ride_acc), algorithm)
    down = _predict(_inp(ride_acc, direction="down"), algorithm)
    assert up.direction == "up" and down.direction == "down"
    assert up.height_m == pytest.approx(-down.height_m)


def test_the_registry_is_the_enum():
    assert P.PredictionAlgorithmFactory.names() == tuple(
        a.value for a in P.PredictAlgorithm) == (
        "barometer_height_diff", "zupt_accel", "trapezoid_accel")
    for name in P.PredictionAlgorithmFactory.names():
        p = predictor(name)
        assert isinstance(p, P.PredictionAlgorithm) and p.name == name


def test_unknown_algorithm_raises():
    with pytest.raises(P.UnknownAlgorithmError) as ei:
        P.PredictionAlgorithmFactory.create("bogus")
    assert "trapezoid_accel" in str(ei.value) and "zupt_accel" in str(ei.value)
    with pytest.raises(P.UnknownAlgorithmError):
        P.PredictionAlgorithmFactory.create(3)
    with pytest.raises(pydantic.ValidationError):
        P.PREDICT_ALGORITHM_CONFIG(algorithm="bogus")


@pytest.mark.parametrize("patch", [
    {"start_time": 30.0, "end_time": 20.0},             # end <= start
    {"start_time": float("nan")},                       # NaN bound
    {"direction": "sideways"},                          # bad direction
    {"star_time": 10.0},                                # typo key
])
def test_invalid_interval_raises(ride_acc, patch):
    with pytest.raises(P.InvalidSegmentError):
        _predict(_inp(ride_acc, **patch))


def test_out_of_range_segment_is_reject_output(ride_acc):
    """Valid floats beyond the trace → 'empty_slice' rejection, not an
    exception (behavior pin)."""
    out = _predict(_inp(ride_acc, start_time=1e6, end_time=1e6 + 10))
    assert out.accepted is False
    assert out.reject_reason == "empty_slice"
    assert np.isnan(out.height_m) and np.isnan(out.ci_m)


def test_manual_trapezoid_override(ride_acc):
    params = P.TrapezoidShape(W=RIDE["W"], f=RIDE["f"], abs_A=RIDE["A"])
    out = _predict(_inp(ride_acc, parameters=params))
    override = out.additional_graph_data.get("trapezoid_override") or {}
    assert override.get("source") == "manual"
    assert out.reject_reason == "manual_override"
    base = _predict(_inp(ride_acc))
    assert out.height_m == pytest.approx(base.height_m, rel=0.25)


def test_zupt_ignores_the_override(ride_acc):
    params = {"W": 1.1, "f": 0.4, "abs_A": 0.55}
    a = _predict(_inp(ride_acc, parameters=params), "zupt_accel")
    b = _predict(_inp(ride_acc), "zupt_accel")
    assert nan_equal(a.model_dump(), b.model_dump())


@pytest.mark.parametrize("params", [
    {"W": -1.0, "f": 0.5, "abs_A": 1.0},
    {"W": 1.0, "f": 1.5, "abs_A": 1.0},
    {"W": 1.0, "f": 0.5, "abs_A": -0.1},
    {"W": 1.0, "f": 0.5, "abs_a": 1.0},  # typo key
])
def test_invalid_trapezoid_params(ride_acc, params):
    with pytest.raises(P.InvalidTrapezoidParamsError):
        _predict(_inp(ride_acc, parameters=params))


def test_barometer_with_prs(ride_acc):
    out = _predict(_inp(ride_acc, barometer=make_prs(dh_m=3.0)),
                   "barometer_height_diff")
    assert out.accepted is True
    assert out.height_m == pytest.approx(3.0, abs=1.0)
    assert np.isnan(out.ci_m)  # the barometer models no CI


def test_barometer_keeps_the_measured_sign(ride_acc):
    """The barometer is ground truth: a 'down' label does not flip it."""
    out = _predict(
        _inp(ride_acc, barometer=make_prs(dh_m=3.0), direction="down"),
        "barometer_height_diff")
    assert out.height_m > 0 and out.direction == "up"


def test_barometer_empty_prs_pin(ride_acc):
    """Empty (0-row) prs is passed through → documented 'no_pressure'
    rejection (behavior pin)."""
    empty = pd.DataFrame({"timestamp_ms": [], "pressure": []})
    out = _predict(_inp(ride_acc, barometer=empty), "barometer_height_diff")
    assert out.reject_reason == "no_pressure"
    assert out.accepted is False


def test_barometer_needs_a_barometer(ride_acc):
    with pytest.raises(P.MissingSensorError) as ei:
        _predict(_inp(ride_acc), "barometer_height_diff")
    assert "'barometer'" in str(ei.value)


def test_accelerometer_algorithms_need_an_accelerometer():
    data = {"barometer": make_prs(), "start_time": _START, "end_time": _END,
            "direction": "up"}
    for algorithm in ("trapezoid_accel", "zupt_accel"):
        with pytest.raises(P.MissingSensorError):
            _predict(data, algorithm)


def test_zero_rotation_gyro_reconstruction_runs(ride_acc):
    out = _predict(_inp(ride_acc, gyroscope=make_gyro()), reconstruct="Mahony")
    assert isinstance(out, P.PredictionOutput)
    assert math.isfinite(out.height_m)


def test_output_model_is_strict():
    good = dict(direction="up", height_m=1.0, ci_m=0.5, score=0.1,
                accepted=True, reject_reason="", sigma_m=0.2)
    P.PredictionOutput(**good)
    with pytest.raises(pydantic.ValidationError):
        P.PredictionOutput(**{**good, "extra": 1})
    with pytest.raises(pydantic.ValidationError):
        P.PredictionOutput(**{**good, "direction": "left"})


# --------------------------------------------------------------------------
# The predictor object: YAML input settings, overrides, failure handling
# --------------------------------------------------------------------------

def test_signature():
    import inspect
    assert list(inspect.signature(predictor().predictSegment).parameters) == [
        "data"]
    assert "phone_model" not in inspect.signature(predictor().predictWindow).parameters


@pytest.mark.parametrize("algorithm,signal", [
    ("trapezoid_accel", "a_mag_minus_g"), ("zupt_accel", "a_vert")])
def test_yaml_holds_the_deployed_input_settings(algorithm, signal):
    cfg = predictor(algorithm).config
    assert (cfg.input_signal, cfg.resample_hz, cfg.reconstruct) == (
        signal, 50, "none")


def test_overrides_change_the_built_predictor_only():
    p = predictor(resample_hz=None, reconstruct="Mahony")
    assert (p.config.resample_hz, p.config.reconstruct) == (None, "Mahony")
    assert predictor().config.reconstruct == "none"


@pytest.mark.parametrize("algorithm", ["trapezoid_accel", "zupt_accel"])
def test_bad_reconstruct_override_is_a_configuration_error(algorithm):
    with pytest.raises(P.ConfigurationError) as ei:
        predictor(algorithm, reconstruct="madgwick")
    assert "case-sensitive" in str(ei.value)


def test_the_barometer_takes_no_input_settings():
    with pytest.raises(P.ConfigurationError):
        predictor("barometer_height_diff", resample_hz=50)


def test_a_failure_inside_the_algorithm_is_a_rejected_output(
        ride_acc, monkeypatch):
    p = predictor()

    def boom(data):
        raise RuntimeError("kaput")

    monkeypatch.setattr(p, "_predict_segment", boom)
    out = p.predictSegment(_inp(ride_acc, direction="down"))
    assert out.accepted is False
    assert out.reject_reason == "RuntimeError: kaput"
    assert out.direction == "down"
    assert np.isnan(out.height_m)


def test_input_errors_are_raised_not_rejected(ride_acc):
    """verifyInput runs before the guarded call, so a missing sensor is the
    caller's error, never a rejected ride."""
    with pytest.raises(P.MissingSensorError):
        predictor("barometer_height_diff").predictSegment(_inp(ride_acc))
