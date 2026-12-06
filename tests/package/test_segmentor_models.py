"""Typed segmentation results on synthetic rides: detection, parameter
recovery, behavior pins, and model structure."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pydantic
import pytest

import pyramidElevatorDist as P

from .conftest import (
    RIDE, make_gyro, make_prs, make_ride_acc, nan_equal, segmentor,
)


def _acc(acc) -> dict:
    return {"accelerometer": acc}


def _matching_segment(segs, t_lo, t_hi):
    """The detected segment overlapping [t_lo, t_hi]."""
    for s in segs:
        if s.start_time <= t_hi and s.end_time >= t_lo:
            return s
    raise AssertionError(
        f"no segment overlaps [{t_lo}, {t_hi}]; got "
        f"{[(s.start_time, s.end_time) for s in segs]}"
    )


def _interval(acc, t_lo, t_hi, *args, **kwargs):
    return segmentor().findSegmentInGivenInterval(_acc(acc), t_lo, t_hi,
                                                 *args, **kwargs)


# --------------------------------------------------------------------------
# findSegmentsInData
# --------------------------------------------------------------------------

def test_finds_synthetic_up_ride(ride_acc):
    segs = segmentor().findSegmentsInData(_acc(ride_acc))
    assert len(segs) >= 1
    assert all(isinstance(s, P.SegmentorOutput) for s in segs)
    s = _matching_segment(segs, RIDE["t_c1"] - RIDE["W"],
                          RIDE["t_c2"] + RIDE["W"])
    assert s.direction == "up"
    assert abs(s.start_time - (RIDE["t_c1"] - RIDE["W"])) < 1.0
    assert abs(s.end_time - (RIDE["t_c2"] + RIDE["W"])) < 1.0
    fit = s.trapezoid_parameters
    assert isinstance(fit, P.TrapezoidFit)
    assert fit.lobe1.a_peak > 0 > fit.lobe2.a_peak
    assert fit.lobe1.half_width_s == fit.lobe2.half_width_s
    assert 0.9 <= fit.joint_r2_mean <= 1.0
    assert s.additional_graph_data is None   # only on request


def test_accepts_the_typed_input(ride_acc):
    typed = segmentor().findSegmentsInData(P.SegmentorInput(accelerometer=ride_acc))
    plain = segmentor().findSegmentsInData(_acc(ride_acc))
    assert [s.model_dump() for s in typed] == [s.model_dump() for s in plain]


def test_finds_down_ride_mirrored():
    acc = make_ride_acc(direction="down")
    s = _matching_segment(segmentor().findSegmentsInData(_acc(acc)),
                          RIDE["t_c1"] - RIDE["W"], RIDE["t_c2"] + RIDE["W"])
    assert s.direction == "down"
    assert s.trapezoid_parameters.lobe1.a_peak < 0 \
        < s.trapezoid_parameters.lobe2.a_peak


def test_short_trace_returns_empty_list(quiet_acc):
    """No ride → empty list, no exception (behavior pin)."""
    assert segmentor().findSegmentsInData(_acc(quiet_acc)) == []


def test_graph_data_on_request(ride_acc):
    plain = segmentor().findSegmentsInData(_acc(ride_acc))
    graphed = segmentor().findSegmentsInData(_acc(ride_acc), include_graph_data=True)
    assert len(plain) == len(graphed) >= 1
    for a, b in zip(plain, graphed):
        g = b.additional_graph_data
        assert isinstance(g, P.SegmentGraphData)
        assert g.heatmap_lobe1.shape == (g.grid_w_s.size, g.grid_f.size)
        assert g.correlation_t.size == g.best_pos_r2.size
        # Same rides; only the graph data is added.
        assert nan_equal(
            a.model_dump(),
            b.model_copy(update={"additional_graph_data": None}).model_dump(),
        )


def test_magnetometer_and_barometer_are_accepted_but_unused(ride_acc):
    mag = ride_acc[["timestamp_ms", "x", "y", "z"]].copy()
    with_all = segmentor().findSegmentsInData({
        "accelerometer": ride_acc, "magnetometer": mag,
        "barometer": make_prs(),
    })
    plain = segmentor().findSegmentsInData(_acc(ride_acc))
    assert [s.model_dump() for s in with_all] == \
        [s.model_dump() for s in plain]


# --------------------------------------------------------------------------
# findSegmentInGivenInterval
# --------------------------------------------------------------------------

def test_interval_happy_path(ride_acc):
    ride = _interval(ride_acc, RIDE["t_c1"] - 2.0, RIDE["t_c2"] + 2.0)
    assert isinstance(ride, P.SegmentorOutput)
    g = ride.additional_graph_data
    assert g.heatmap_lobe1.shape == (g.grid_w_s.size, g.grid_f.size)
    assert g.correlation_t.size == g.best_pos_r2.size
    # Parameter recovery ≈ synthesis (within a grid step / noise).
    lobe1 = ride.trapezoid_parameters.lobe1
    assert lobe1.half_width_s == pytest.approx(RIDE["W"], abs=0.4)
    assert abs(lobe1.a_peak) == pytest.approx(RIDE["A"], abs=0.3)


def test_interval_graph_data_can_be_skipped(ride_acc):
    ride = _interval(ride_acc, RIDE["t_c1"] - 2.0, RIDE["t_c2"] + 2.0,
                     include_graph_data=False)
    assert ride.additional_graph_data is None
    assert ride.trapezoid_parameters is not None


def test_interval_quiet_window_none_or_ride(quiet_acc):
    """A quiet window either fits fresh or yields None — never raises
    (behavior pin)."""
    res = _interval(quiet_acc, 5.0, 10.0)
    assert res is None or isinstance(res, P.SegmentorOutput)


def test_graph_data_matches_the_interval_fit(ride_acc):
    """Each ride's precomputed graph data equals the single-window fit."""
    for d in segmentor().findSegmentsInData(_acc(ride_acc), include_graph_data=True):
        res = _interval(ride_acc, d.start_time, d.end_time, d.direction)
        assert res is not None
        assert nan_equal(d.model_dump(), res.model_dump())


@pytest.mark.parametrize("t_lo,t_hi", [(10.0, 10.0), (20.0, 5.0),
                                       (float("nan"), 3.0)])
def test_interval_rejects_bad_bounds(ride_acc, t_lo, t_hi):
    with pytest.raises(P.InvalidSegmentError):
        _interval(ride_acc, t_lo, t_hi)


def test_interval_rejects_bad_direction(ride_acc):
    with pytest.raises(P.InvalidSegmentError):
        _interval(ride_acc, 10.0, 40.0, "sideways")


def test_model_roundtrip_and_json(ride_acc):
    s = segmentor().findSegmentsInData(_acc(ride_acc))[0]
    assert P.SegmentorOutput.model_validate(s.model_dump()).model_dump() \
        == s.model_dump()

    ride = _interval(ride_acc, RIDE["t_c1"] - 2.0, RIDE["t_c2"] + 2.0)
    json.dumps(ride.model_dump(mode="json"))  # ndarrays serialized to lists

    with pytest.raises(pydantic.ValidationError):
        P.SegmentorOutput.model_validate({**s.model_dump(), "unknown_key": 1})


def test_graph_data_shapes_are_validated():
    good = dict(
        heatmap_lobe1=np.zeros((2, 3)), heatmap_lobe2=np.zeros((2, 3)),
        grid_w_s=np.zeros(2), grid_f=np.zeros(3), correlation_t=np.zeros(4),
        best_pos_r2=np.zeros(4), best_neg_r2=np.zeros(4),
    )
    P.SegmentGraphData(**good)
    with pytest.raises(pydantic.ValidationError):
        P.SegmentGraphData(**{**good, "heatmap_lobe2": np.zeros((3, 2))})
    with pytest.raises(pydantic.ValidationError):
        P.SegmentGraphData(**{**good, "best_neg_r2": np.zeros(5)})


# --------------------------------------------------------------------------
# ε segment-padding — every segmentation entry point must describe a ride
# the same way. The pad exists so the Δh estimators (which re-fit / double-
# integrate inside the window they are given) see the full acceleration
# tails; an entry point that drops it silently hands callers a shorter ride.
# --------------------------------------------------------------------------

def _segment_pad_eps_s() -> float:
    """The live ε from the packaged detector hyperparameters (not a
    hard-coded 0.25, so the invariant survives a retune)."""
    return float(segmentor().config.segment_pad_eps_s)


def _assert_eps_padded(ride, eps: float) -> None:
    """``[t_c1 - W - ε, t_c2 + W + ε]`` — the detector's emitted interval."""
    fit = ride.trapezoid_parameters
    assert ride.start_time == pytest.approx(
        fit.lobe1.t_c - fit.lobe1.half_width_s - eps)
    assert ride.end_time == pytest.approx(
        fit.lobe2.t_c + fit.lobe2.half_width_s + eps)


def test_detected_bounds_carry_the_eps_pad(ride_acc):
    """Reference behavior pin: detected rides are padded."""
    eps = _segment_pad_eps_s()
    assert eps > 0.0, "fixture assumes a non-zero pad"
    for s in segmentor().findSegmentsInData(_acc(ride_acc)):
        _assert_eps_padded(s, eps)


def test_interval_returns_the_detected_ride_bounds(ride_acc):
    """Asking for a detected ride's own window returns that ride's bounds."""
    seg = segmentor().findSegmentsInData(_acc(ride_acc))[0]
    ride = _interval(ride_acc, seg.start_time, seg.end_time, seg.direction)
    assert ride is not None
    assert ride.start_time == pytest.approx(seg.start_time)
    assert ride.end_time == pytest.approx(seg.end_time)


def test_every_entry_point_describes_the_ride_identically(ride_acc):
    """The plain ride, the graphed ride and the interval fit are three views
    of one ride — they must agree on all of it."""
    plain = segmentor().findSegmentsInData(_acc(ride_acc))
    graphed = segmentor().findSegmentsInData(_acc(ride_acc), include_graph_data=True)
    assert len(plain) == len(graphed) >= 1
    for p, g in zip(plain, graphed):
        fitted = _interval(ride_acc, p.start_time, p.end_time, p.direction)
        assert fitted is not None
        for view in (g, fitted):
            assert view.direction == p.direction
            assert view.start_time == pytest.approx(p.start_time)
            assert view.end_time == pytest.approx(p.end_time)
            assert nan_equal(view.trapezoid_parameters.model_dump(),
                             p.trapezoid_parameters.model_dump())


def test_fresh_fit_window_is_eps_padded_too(subthreshold_ride_acc):
    """The fresh-fit branch — a window the detector proposed no ride for —
    pads the same way, so a hand-marked interval and a detected one are
    described on the same terms."""
    eps = _segment_pad_eps_s()
    segs = segmentor().findSegmentsInData(_acc(subthreshold_ride_acc))
    assert not any(s.start_time <= 70.0 and s.end_time >= 50.0 for s in segs), \
        "fixture must leave [50, 70] s undetected to reach the fresh-fit branch"
    ride = _interval(subthreshold_ride_acc, 50.0, 70.0, "up")
    assert ride is not None
    _assert_eps_padded(ride, eps)


# --------------------------------------------------------------------------
# force_fresh_fit — the caller states the ride's exact times, so the pairing
# stage is skipped and the bounds come back verbatim. Opt-in: the default
# reuses an overlapping detected ride.
# --------------------------------------------------------------------------

def test_signature():
    seg = segmentor()
    params = inspect.signature(seg.findSegmentInGivenInterval).parameters
    assert list(params) == [
        "data", "start_time", "end_time", "direction",
        "force_fresh_fit", "include_graph_data",
    ]
    assert params["force_fresh_fit"].default is False
    assert params["include_graph_data"].default is True
    assert list(inspect.signature(seg.findSegmentsInData).parameters) == [
        "data", "include_graph_data",
    ]
    assert list(inspect.signature(seg.detect).parameters) == ["data", "gyro"]


def test_force_fresh_fit_off_is_identical_to_omitting_it(ride_acc):
    seg = segmentor().findSegmentsInData(_acc(ride_acc))[0]
    a = _interval(ride_acc, seg.start_time, seg.end_time)
    b = _interval(ride_acc, seg.start_time, seg.end_time, force_fresh_fit=False)
    assert nan_equal(a.model_dump(), b.model_dump())


def test_force_fresh_fit_returns_the_caller_bounds_verbatim(ride_acc):
    t_lo, t_hi = RIDE["t_c1"] - 2.0, RIDE["t_c2"] + 2.0
    ride = _interval(ride_acc, t_lo, t_hi, force_fresh_fit=True)
    assert ride is not None
    assert ride.start_time == pytest.approx(t_lo)
    assert ride.end_time == pytest.approx(t_hi)


def test_force_fresh_fit_ignores_an_overlapping_detected_ride(ride_acc):
    """The window overlaps a detected ride, so the default path snaps to that
    ride's bounds; forcing keeps the caller's."""
    seg = segmentor().findSegmentsInData(_acc(ride_acc))[0]
    t_lo, t_hi = seg.start_time + 0.5, seg.end_time - 0.5

    snapped = _interval(ride_acc, t_lo, t_hi)
    assert snapped.start_time == pytest.approx(seg.start_time)
    assert snapped.end_time == pytest.approx(seg.end_time)

    forced = _interval(ride_acc, t_lo, t_hi, force_fresh_fit=True)
    assert forced.start_time == pytest.approx(t_lo)
    assert forced.end_time == pytest.approx(t_hi)


def test_force_fresh_fit_drops_the_eps_pad(subthreshold_ride_acc):
    """Same undetected window as the fresh-fit pad pin: padded by default,
    verbatim when forced."""
    _assert_eps_padded(_interval(subthreshold_ride_acc, 50.0, 70.0, "up"),
                       _segment_pad_eps_s())
    forced = _interval(subthreshold_ride_acc, 50.0, 70.0, "up",
                       force_fresh_fit=True)
    assert forced is not None
    assert forced.start_time == pytest.approx(50.0)
    assert forced.end_time == pytest.approx(70.0)


def test_force_fresh_fit_still_fits_real_lobes_and_heatmaps(ride_acc):
    """Only the bounds are the caller's — the diagnostics are genuine fits."""
    ride = _interval(ride_acc, RIDE["t_c1"] - 2.0, RIDE["t_c2"] + 2.0,
                     force_fresh_fit=True)
    assert ride is not None
    fit, g = ride.trapezoid_parameters, ride.additional_graph_data
    assert fit.lobe1.t_c == pytest.approx(RIDE["t_c1"], abs=0.5)
    assert fit.lobe2.t_c == pytest.approx(RIDE["t_c2"], abs=0.5)
    assert fit.lobe1.a_peak > 0 > fit.lobe2.a_peak
    assert 0.9 <= fit.joint_r2_mean <= 1.0
    assert g.heatmap_lobe1.shape == (g.grid_w_s.size, g.grid_f.size)
    assert g.correlation_t.size == g.best_pos_r2.size


def test_force_fresh_fit_unfittable_window_returns_none(quiet_acc):
    """No usable +/- pair → None, never an exception; when a fit does happen
    the bounds are still the caller's (behavior pin)."""
    ride = _interval(quiet_acc, 5.0, 10.0, force_fresh_fit=True)
    if ride is not None:
        assert ride.start_time == pytest.approx(5.0)
        assert ride.end_time == pytest.approx(10.0)


# The window is not just echoed back as the bounds — it is the search region
# the lobes are fitted in. subthreshold_ride_acc carries a STRONG ride
# (A=1.0 at 20/32 s) and a WEAK pair (A=0.25 at 55/65 s), so a fit that
# ignored the window would always return the strong one; asking for the weak
# window and getting the weak pair is what proves the constraint.

def test_force_fresh_fit_fits_inside_the_given_window(subthreshold_ride_acc):
    ride = _interval(subthreshold_ride_acc, 50.0, 70.0, force_fresh_fit=True)
    assert ride is not None
    fit = ride.trapezoid_parameters
    assert fit.lobe1.t_c == pytest.approx(55.0, abs=0.6)
    assert fit.lobe2.t_c == pytest.approx(65.0, abs=0.6)
    # The weak pair's amplitude, not the strong ride's.
    assert abs(fit.lobe1.a_peak) < 0.4
    for t_c in (fit.lobe1.t_c, fit.lobe2.t_c):
        assert not (18.0 <= t_c <= 34.0), \
            "fitted the strong ride: the window did not constrain the search"


def test_force_fresh_fit_different_windows_give_different_fits(
        subthreshold_ride_acc):
    """Same trace, same flag, two windows — the fit follows the window."""
    strong = _interval(subthreshold_ride_acc, 10.0, 40.0,
                       force_fresh_fit=True).trapezoid_parameters
    weak = _interval(subthreshold_ride_acc, 50.0, 70.0,
                     force_fresh_fit=True).trapezoid_parameters
    assert strong.lobe1.t_c == pytest.approx(20.0, abs=0.6)
    assert weak.lobe1.t_c == pytest.approx(55.0, abs=0.6)
    assert abs(strong.lobe1.a_peak) > abs(weak.lobe1.a_peak)


@pytest.mark.parametrize("t_lo,t_hi", [
    (10.0, 40.0),   # the strong ride alone
    (50.0, 70.0),   # the weak pair alone
    (15.0, 75.0),   # both — the strong one wins on amplitude
    (30.0, 70.0),   # straddles the strong ride's second lobe
])
def test_force_fresh_fit_lobes_never_leave_the_window(
        subthreshold_ride_acc, t_lo, t_hi):
    """Structural invariant: both lobe centres lie inside the caller's window,
    so the reported bounds can never contradict the fit they describe."""
    ride = _interval(subthreshold_ride_acc, t_lo, t_hi, force_fresh_fit=True)
    assert ride is not None
    fit = ride.trapezoid_parameters
    assert t_lo <= fit.lobe1.t_c <= t_hi
    assert t_lo <= fit.lobe2.t_c <= t_hi
    assert ride.start_time == pytest.approx(t_lo)
    assert ride.end_time == pytest.approx(t_hi)


def test_force_fresh_fit_bad_window_is_flagged_by_r2_not_an_exception(
        subthreshold_ride_acc):
    """A window that slices a ride in half still returns a fit — the flag
    trusts the caller's times. joint_r2_mean is the only signal that the
    window was wrong, so callers must check it."""
    ride = _interval(subthreshold_ride_acc, 30.0, 70.0, force_fresh_fit=True)
    assert ride is not None
    assert ride.trapezoid_parameters.joint_r2_mean < 0.5


# --------------------------------------------------------------------------
# The segmentor object: factory, YAML, input preparation
# --------------------------------------------------------------------------

def test_factory_builds_every_registered_segmentor():
    assert P.SegmentationAlgorithmFactory.names() == (
        "pressure_filter", "acc_template_match")
    for name in P.SegmentationAlgorithmFactory.names():
        seg = segmentor(name)
        assert isinstance(seg, P.SegmentationAlgorithm)
        assert seg.name == name
    with pytest.raises(P.UnknownAlgorithmError):
        P.SegmentationAlgorithmFactory.create("bogus")


def test_template_match_yaml_holds_the_deployed_input_settings():
    cfg = segmentor().config
    assert (cfg.input_signal, cfg.resample_hz, cfg.reconstruct) == (
        "a_mag_minus_g", 50, "none")


def test_overrides_change_the_built_segmentor_only():
    seg = segmentor(resample_hz=None, input_signal="a_vert")
    assert (seg.config.resample_hz, seg.config.input_signal) == (None, "a_vert")
    assert segmentor().config.resample_hz == 50


def test_resampling_is_set_by_the_yaml(ride_acc):
    """The fixture is already at 50 Hz, so resampling onto 50 Hz or not
    finds the same ride."""
    a = segmentor().findSegmentsInData(_acc(ride_acc))
    b = segmentor(resample_hz=None).findSegmentsInData(_acc(ride_acc))
    assert len(a) == len(b) >= 1
    assert a[0].start_time == pytest.approx(b[0].start_time, abs=0.05)


def test_bad_reconstruct_override_is_a_configuration_error():
    with pytest.raises(P.ConfigurationError) as ei:
        segmentor(reconstruct="bogus")
    assert "bogus" in str(ei.value)


def test_zero_rotation_gyro_reconstruction_runs(ride_acc):
    segs = segmentor(reconstruct="Mahony").findSegmentsInData(
        {"accelerometer": ride_acc, "gyroscope": make_gyro()})
    assert all(isinstance(s, P.SegmentorOutput) for s in segs)


def test_template_match_needs_an_accelerometer():
    with pytest.raises(P.MissingSensorError) as ei:
        segmentor().findSegmentsInData({"barometer": make_prs()})
    assert "'accelerometer'" in str(ei.value)


# --------------------------------------------------------------------------
# The pressure-filter segmentor
# --------------------------------------------------------------------------

def test_pressure_filter_finds_the_barometric_ride(ride_acc):
    rides = segmentor("pressure_filter").findSegmentsInData(
        {"accelerometer": ride_acc, "barometer": make_prs(dh_m=3.0)})
    assert len(rides) == 1
    ride = rides[0]
    assert ride.direction == "up"
    assert ride.trapezoid_parameters is None
    assert ride.additional_graph_data is None
    assert ride.start_time < ride.end_time


def test_pressure_filter_without_accelerometer_uses_the_barometer_clock(
        ride_acc):
    prs = make_prs(dh_m=3.0)
    with_acc = segmentor("pressure_filter").findSegmentsInData(
        {"accelerometer": ride_acc, "barometer": prs})
    alone = segmentor("pressure_filter").findSegmentsInData({"barometer": prs})
    shift = (prs["timestamp_ms"].iloc[0]
             - ride_acc["timestamp_ms"].iloc[0]) / 1000.0
    assert len(alone) == len(with_acc) == 1
    assert alone[0].start_time + shift == pytest.approx(with_acc[0].start_time)


def test_pressure_filter_needs_a_barometer(ride_acc):
    with pytest.raises(P.MissingSensorError) as ei:
        segmentor("pressure_filter").findSegmentsInData(_acc(ride_acc))
    assert "'barometer'" in str(ei.value)


def test_pressure_filter_cannot_fit_a_marked_interval(ride_acc):
    with pytest.raises(NotImplementedError):
        segmentor("pressure_filter").findSegmentInGivenInterval(
            {"barometer": make_prs(dh_m=3.0)}, 10.0, 40.0)
