"""The trapezoid pulse-pair template matcher as a registered segmentation
algorithm.

It takes the raw accelerometer (any, even variable, sample rate) plus an
optional gyroscope and, as its ``hyperparameters.yaml`` says, resamples it
(``resample_hz``) and reconstructs the world-frame vertical acceleration
(``reconstruct``) before the grid detector in ``check_grid_across_signal``
scores it.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pyramidElevatorDist._validation import require_sensor
from pyramidElevatorDist.physics.reconstruct_az import reconstruct_az
from pyramidElevatorDist.types.common import Direction
from pyramidElevatorDist.types.segmentation import (
    SegmentGraphData,
    SegmentorInput,
    SegmentorOutput,
    TrapezoidFit,
)
from pyramidElevatorDist.utils.resampling import resample_frame

from ...base import SegmentationAlgorithm
from ...configTypes import SegmentAlgorithm, TemplateMatchConfig
from ...factory import SegmentationAlgorithmFactory
from .check_grid_across_signal import detect as _detect
from .check_grid_across_signal import pair_filter as _pair_filter

__all__ = ["TemplateMatchSegmenter"]

#: TemplateMatchConfig fields that prepare the input rather than configure
#: the grid detector (``DetectConfig``).
_INPUT_FIELDS = {"reconstruct", "resample_hz"}

_SEGMENT_OUTPUT_COLUMNS = [
    "start_ci", "end_ci", "duration", "type", "probability_ci",
]


@SegmentationAlgorithmFactory.register(SegmentAlgorithm.ACC_TEMPLATE_MATCH)
class TemplateMatchSegmenter(SegmentationAlgorithm):
    """Detect rides as trapezoid pulse pairs in the vertical acceleration.

    Rides come back with their fitted ``trapezoid_parameters``; with
    ``include_graph_data`` also the per-lobe R² heatmaps over the (W, f)
    grid and the whole-trace correlation curves an editor plots.
    ``magnetometer`` and ``barometer`` streams are accepted but not used.
    """

    HYPERPARAMETERS_PATH = Path(__file__).with_name("hyperparameters.yaml")
    CONFIG_MODEL = TemplateMatchConfig

    def verifyInput(self, data: SegmentorInput, *,
                    func: str = "TemplateMatchSegmenter.verifyInput") -> None:
        """Needs ``accelerometer``; ``gyroscope`` is used when
        ``reconstruct`` is set."""
        require_sensor(data.accelerometer, field="accelerometer", func=func,
                       needed_by=f"the {self.name} segmentor")

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect_raw(
        self, acc: pd.DataFrame, gyro: pd.DataFrame | None = None,
    ) -> tuple[list[dict], dict]:
        """The detector's own ``(rides, state)``.

        ``acc`` is the raw accelerometer (``timestamp_ms``, ``x``, ``y``,
        ``z``). It is resampled onto ``resample_hz`` when set (the gyroscope
        stays native: the reconstruction aligns it itself), then replaced by
        the reconstructed flat-phone accelerometer when ``reconstruct`` is
        set and a gyroscope is given. ``rides`` are the per-ride dicts
        (lobes, joint R², heatmap energy); ``state`` the gridded scores,
        correlation curves, smoothed signal and the live ``DetectConfig``
        (empty when the trace is unusable).
        """
        cfg = self.config
        if cfg.resample_hz:
            acc = resample_frame(acc, cfg.resample_hz)
        acc = reconstruct_az(cfg.reconstruct, acc, gyro)
        detect_cfg = _detect.DetectConfig(
            **cfg.model_dump(exclude=_INPUT_FIELDS))
        return _detect.predict_intervals(acc, detect_cfg)

    def _detect(self, data: pd.DataFrame, *,
                gyro: pd.DataFrame | None) -> pd.DataFrame:
        """``data`` is the raw accelerometer frame."""
        predictions, _state = self.detect_raw(data, gyro=gyro)
        return _to_segment_table(predictions)

    def _rides_and_state(self, data: SegmentorInput
                         ) -> tuple[list[dict], dict | None]:
        rides, state = self.detect_raw(data.accelerometer,
                                       gyro=data.gyroscope)
        return rides, (state or None)

    # ------------------------------------------------------------------
    # Typed API
    # ------------------------------------------------------------------
    def _find_segments(self, data: SegmentorInput, *,
                       include_graph_data: bool) -> list[SegmentorOutput]:
        rides, state = self._rides_and_state(data)
        if not include_graph_data or state is None:
            return [_output(_ride_fit(r)) for r in rides]
        pairs = _pair_filter.predict_pairs(state, state["config"])
        out: list[SegmentorOutput] = []
        for r in rides:
            # Graph data exactly as findSegmentInGivenInterval builds it for
            # the ride's own bounds, so both calls show the same heatmaps.
            fit = _fit_interval(state, float(r["t_start_s"]),
                                float(r["t_end_s"]), str(r["ride_type"]),
                                pairs, force_fresh_fit=False)
            graph = (_graph_data(state, fit["lobe1"], fit["lobe2"])
                     if fit is not None else None)
            out.append(_output(_ride_fit(r), graph))
        return out

    def _find_segment_in_interval(
        self, data: SegmentorInput, t_lo: float, t_hi: float, *,
        direction: Direction | None,
        force_fresh_fit: bool, include_graph_data: bool,
    ) -> SegmentorOutput | None:
        """Fit the trapezoid pulse pair inside ``[t_lo, t_hi]``.

        If a detected ride overlaps the interval, that ride is returned as
        the detector described it (its bounds, lobes and scores). Otherwise
        the pulse pair is fitted fresh inside the window, and the returned
        bounds are the fitted lobes' extent plus the detector's ε padding.
        ``direction``, when given, picks which peak sign leads; otherwise
        the earlier peak decides.

        ``force_fresh_fit`` treats the interval as known ground truth: no
        detected ride is reused, and ``t_lo`` / ``t_hi`` come back exactly as
        passed (without the ε padding, so a window marked tight to the ride
        may clip the pulse tails the Δh estimators integrate over).

        ``None`` when the trace is unusable or the window holds no usable
        +peak / −peak pair.
        """
        rides, state = self._rides_and_state(data)
        if state is None or np.asarray(state["t"]).size == 0:
            return None
        pairs = (None if force_fresh_fit
                 else _pair_filter.predict_pairs(state, state["config"]))
        fit = _fit_interval(state, t_lo, t_hi, direction, pairs,
                            force_fresh_fit)
        if fit is None:
            return None
        graph = (_graph_data(state, fit["lobe1"], fit["lobe2"])
                 if include_graph_data else None)
        return _output(fit, graph)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _to_segment_table(predictions: list[dict]) -> pd.DataFrame:
    """The detector's rides as the CI-valued research table.

    The grid detector is deterministic and returns point estimates, so
    ``start_ci`` / ``end_ci`` collapse to zero-width tuples.
    ``probability_ci`` is the pair's joint R² (mean across both lobes) as a
    scalar confidence.
    """
    rows: list[dict] = []
    for p in predictions:
        t_s = float(p["t_start_s"])
        t_e = float(p["t_end_s"])
        r2 = float(p.get("joint_r2_mean", 1.0))
        rows.append({
            "start_ci": (t_s, t_s),
            "end_ci":   (t_e, t_e),
            "duration": float(p.get("duration_s", t_e - t_s)),
            "type":     str(p.get("ride_type", "ride")),
            "probability_ci": (r2, r2),
        })
    return pd.DataFrame(rows, columns=_SEGMENT_OUTPUT_COLUMNS)


def _best_overlap(rides: list[dict], t_lo: float, t_hi: float) -> dict | None:
    """The detected ride overlapping ``[t_lo, t_hi]`` the most, or ``None``."""
    best, best_overlap = None, 0.0
    for r in rides:
        overlap = max(0.0, min(float(r["t_end_s"]), t_hi)
                      - max(float(r["t_start_s"]), t_lo))
        if overlap > best_overlap:
            best, best_overlap = r, overlap
    return best


def _lobe_dict(t_c: float, a_peak: float, W: float, f: float,
               r2_local: float) -> dict:
    return {
        "t_c": float(t_c),
        "a_peak": float(a_peak),
        "half_width_s": float(W),
        "frac_flat": float(f),
        "r2_local": float(r2_local),
    }


def _fit_fresh(state: dict, t_lo: float, t_hi: float,
               direction: Direction | None):
    """Fit the trapezoid pulse pair inside ``[t_lo, t_hi]`` from scratch.

    Finds the best +/- peak in the window, then runs the shared-shape joint
    fit. Returns ``(lobe1, lobe2, joint_r2_mean, heatmap_energy)`` or
    ``None`` when the window lacks a usable +peak and -peak.
    """
    t = state["t"]
    pos, neg = _detect._find_extrema_in_window(state, t_lo, t_hi)
    if direction == "up":
        first, second, s1 = pos, neg, +1.0
    elif direction == "down":
        first, second, s1 = neg, pos, -1.0
    elif pos and neg and pos[0] < neg[0]:
        first, second, s1 = pos, neg, +1.0
    else:
        first, second, s1 = neg, pos, -1.0
    if first is None or second is None:
        return None
    i1, i2 = first[0], second[0]
    if i1 > i2:                       # enforce chronological order
        i1, i2, s1 = i2, i1, -s1
    s2 = -s1

    res = _pair_filter.joint_pair_score(
        state["a_smooth"], t, i1, i2, s1, s2, state["grid_w_s"], state["grid_f"],
    )
    if res is None:
        return None
    score, W, f, A_abs, r2_1, r2_2, heatmap_energy = res
    lobe1 = _lobe_dict(t[i1], s1 * A_abs, W, f, r2_1)
    lobe2 = _lobe_dict(t[i2], s2 * A_abs, W, f, r2_2)
    return lobe1, lobe2, float(score), float(heatmap_energy)


def _fit_interval(
    state: dict, t_lo: float, t_hi: float, direction: Direction | None,
    rides: list[dict] | None, force_fresh_fit: bool,
) -> dict | None:
    """The ride description for ``[t_lo, t_hi]``.

    Reuses the best-overlapping detected ride verbatim when there is one
    (``rides`` given and not ``force_fresh_fit``); otherwise fits fresh
    inside the window. A fresh fit is padded by the detector's ε like
    detected rides are, unless ``force_fresh_fit`` (the caller's bounds are
    then returned untouched). ``None`` when no +/- pair fits.
    """
    match = None if force_fresh_fit else _best_overlap(rides or [], t_lo, t_hi)
    if match is not None:
        return {
            "direction": str(match.get("ride_type", direction or "up")),
            "start_time": float(match["t_start_s"]),
            "end_time": float(match["t_end_s"]),
            "lobe1": dict(match["lobe1"]),
            "lobe2": dict(match["lobe2"]),
            "joint_r2_mean": float(match.get("joint_r2_mean", math.nan)),
            "heatmap_energy": float(match.get("heatmap_energy", math.nan)),
        }
    fit = _fit_fresh(state, t_lo, t_hi, direction)
    if fit is None:
        return None
    lobe1, lobe2, joint_r2_mean, heatmap_energy = fit
    if direction is None:
        direction = "up" if lobe1["a_peak"] > 0 else "down"
    if force_fresh_fit:
        start, end = float(t_lo), float(t_hi)
    else:
        # The detector's own ε padding, so the downstream Δh estimators get
        # the pulse tails they integrate over.
        eps = float(getattr(state.get("config"), "segment_pad_eps_s", 0.0))
        start = float(lobe1["t_c"]) - float(lobe1["half_width_s"]) - eps
        end = float(lobe2["t_c"]) + float(lobe2["half_width_s"]) + eps
    return {
        "direction": direction, "start_time": start, "end_time": end,
        "lobe1": lobe1, "lobe2": lobe2,
        "joint_r2_mean": joint_r2_mean, "heatmap_energy": heatmap_energy,
    }


def _graph_data(state: dict, lobe1: Mapping[str, Any],
                lobe2: Mapping[str, Any]) -> SegmentGraphData:
    """Heatmaps at the two lobe centres + the whole-trace correlation."""
    t_arr = np.asarray(state["t"])
    grid_w_s, grid_f, a_smooth = state["grid_w_s"], state["grid_f"], state["a_smooth"]
    i1 = int(np.clip(np.argmin(np.abs(t_arr - lobe1["t_c"])), 0, t_arr.size - 1))
    i2 = int(np.clip(np.argmin(np.abs(t_arr - lobe2["t_c"])), 0, t_arr.size - 1))
    return SegmentGraphData(
        heatmap_lobe1=_detect.heatmap_at(a_smooth, state["t"], i1, grid_w_s, grid_f),
        heatmap_lobe2=_detect.heatmap_at(a_smooth, state["t"], i2, grid_w_s, grid_f),
        grid_w_s=np.asarray(grid_w_s),
        grid_f=np.asarray(grid_f),
        correlation_t=t_arr,
        best_pos_r2=np.asarray(state["best_pos_r2"]),
        best_neg_r2=np.asarray(state["best_neg_r2"]),
    )


def _output(fit: dict,
            graph: SegmentGraphData | None = None) -> SegmentorOutput:
    return SegmentorOutput(
        start_time=fit["start_time"],
        end_time=fit["end_time"],
        direction=fit["direction"],
        trapezoid_parameters=TrapezoidFit(
            lobe1=fit["lobe1"], lobe2=fit["lobe2"],
            joint_r2_mean=fit["joint_r2_mean"],
            heatmap_energy=fit["heatmap_energy"],
        ),
        additional_graph_data=graph,
    )


def _ride_fit(ride: dict) -> dict:
    """A detected ride in :func:`_output`'s input shape."""
    return {
        "direction": ride["ride_type"],
        "start_time": float(ride["t_start_s"]),
        "end_time": float(ride["t_end_s"]),
        "lobe1": ride["lobe1"],
        "lobe2": ride["lobe2"],
        "joint_r2_mean": float(ride["joint_r2_mean"]),
        "heatmap_energy": float(ride["heatmap_energy"]),
    }
