"""The template-match segmentor's typed methods reproduce its detector."""
from __future__ import annotations

import numpy as np

from pyramidElevatorDist import (
    SEGMENT_ALGORITHM_CONFIG,
    SegmentationAlgorithmFactory,
    SegmentorOutput,
)
from pyramidElevatorDist.segmentation.algorithms.accelerometer_only.template_match.check_grid_across_signal import (  # noqa: E501
    detect as _detect,
)

from .conftest import deep_equal


def _segmentor(**overrides):
    """The deployed template matcher (|a| - g); ``resample_hz=None`` pins the
    typed methods to the detector on the same raw acc. The resample path is
    covered separately."""
    return SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(
        algorithm="acc_template_match", overrides=overrides,
    ))


def test_findSegmentsInData_matches_the_detector(acc):
    seg = _segmentor(resample_hz=None)
    got = seg.findSegmentsInData({"accelerometer": acc})
    rides, _state = seg.detect_raw(acc)
    assert len(got) == len(rides) > 0
    for g, r in zip(got, rides):
        assert g.direction == r["ride_type"]
        deep_equal(g.start_time, r["t_start_s"])
        deep_equal(g.end_time, r["t_end_s"])
        fit = g.trapezoid_parameters
        deep_equal(fit.lobe1.model_dump(), r["lobe1"])
        deep_equal(fit.lobe2.model_dump(), r["lobe2"])
        deep_equal(fit.joint_r2_mean, r["joint_r2_mean"])
        deep_equal(fit.heatmap_energy, r["heatmap_energy"])


def test_detect_is_the_same_rides_as_a_table(acc):
    seg = _segmentor(resample_hz=None)
    table = seg.detect(acc)
    rides = seg.findSegmentsInData({"accelerometer": acc})
    assert len(table) == len(rides)
    for row, ride in zip(table.itertuples(index=False), rides):
        deep_equal(row.start_ci[0], ride.start_time)
        deep_equal(row.end_ci[0], ride.end_time)
        assert row.type == ride.direction


def test_findSegmentsInData_schema(acc):
    for s in _segmentor().findSegmentsInData({"accelerometer": acc}):
        assert isinstance(s, SegmentorOutput)
        assert s.direction in ("up", "down")
        assert s.end_time > s.start_time
        for lobe in (s.trapezoid_parameters.lobe1, s.trapezoid_parameters.lobe2):
            for field in ("t_c", "a_peak", "half_width_s", "frac_flat",
                          "r2_local"):
                assert isinstance(getattr(lobe, field), float)


def test_interval_matches_detector_fit(acc):
    """For a detected ride, the returned lobe params and heatmaps must match
    the detector's own fit (what an editor displays)."""
    seg = _segmentor(resample_hz=None)
    rides = seg.findSegmentsInData({"accelerometer": acc})
    assert rides, "fixture produced no segments"
    _rides, state = seg.detect_raw(acc)
    t_arr = np.asarray(state["t"])

    for ride in rides[:5]:
        out = seg.findSegmentInGivenInterval(
            {"accelerometer": acc}, ride.start_time, ride.end_time,
            direction=ride.direction,
        )
        assert isinstance(out, SegmentorOutput)
        deep_equal(out.trapezoid_parameters.model_dump(),
                   ride.trapezoid_parameters.model_dump())

        g = out.additional_graph_data
        for lobe, heat in ((out.trapezoid_parameters.lobe1, g.heatmap_lobe1),
                           (out.trapezoid_parameters.lobe2, g.heatmap_lobe2)):
            i = int(np.clip(np.argmin(np.abs(t_arr - lobe.t_c)),
                            0, t_arr.size - 1))
            deep_equal(heat, _detect.heatmap_at(
                state["a_smooth"], state["t"], i,
                state["grid_w_s"], state["grid_f"],
            ))
        deep_equal(g.grid_w_s, np.asarray(state["grid_w_s"]))
        deep_equal(g.grid_f, np.asarray(state["grid_f"]))
        deep_equal(g.best_pos_r2, np.asarray(state["best_pos_r2"]))


def test_interval_outside_the_trace_returns_none_or_fit(acc):
    """A window past the end of the trace either fits fresh or returns None
    — never raises."""
    out = _segmentor().findSegmentInGivenInterval(
        {"accelerometer": acc}, 1e9, 1e9 + 5.0)
    assert out is None or isinstance(out, SegmentorOutput)
