"""Typed input and output of the public segmentation API.

* :class:`SegmentorInput`  — the sensor streams of one recording session.
* :class:`SegmentorOutput` — one elevator ride (detected or hand-marked),
  with its trapezoid fit (:class:`TrapezoidFit`) and, on request, the arrays
  an editor plots (:class:`SegmentGraphData`).

Time convention: ``start_time`` / ``end_time`` are seconds relative to the
first accelerometer sample (the barometer's first sample when no
accelerometer is given). Resampling keeps the first timestamp, so the same
numbers address the raw and the 50 Hz trace.

Sensor frames are only *type*-checked here (``DataFrame`` or ``None``); their
columns are validated against :mod:`pyramidElevatorDist.schemas` by the
public functions and by each algorithm's ``verifyInput``, which know which
streams they actually need.
"""
from __future__ import annotations

import pandas as pd
from pydantic import field_validator, model_validator

from .common import (
    Direction,
    FloatArray1D,
    FloatArray2D,
    PyramidModel,
    frame_or_none,
)

__all__ = [
    "SegmentorInput",
    "TrapezoidLobe",
    "TrapezoidFit",
    "SegmentGraphData",
    "SegmentorOutput",
]


class SegmentorInput(PyramidModel):
    """The sensor streams of one session; every stream is optional.

    Each frame has ``timestamp_ms`` (Unix-epoch ms) plus ``x``, ``y``, ``z``
    (accelerometer m/s², gyroscope rad/s, magnetometer µT) or ``pressure``
    (barometer, hPa). The template-match detector needs ``accelerometer``;
    ``gyroscope`` is used when an orientation reconstruction is requested.
    """

    accelerometer: pd.DataFrame | None = None
    gyroscope: pd.DataFrame | None = None
    magnetometer: pd.DataFrame | None = None
    barometer: pd.DataFrame | None = None

    check_frames = field_validator(
        "accelerometer", "gyroscope", "magnetometer", "barometer",
        mode="before",
    )(frame_or_none)


class TrapezoidLobe(PyramidModel):
    """The best-matching trapezoid for one acceleration lobe."""

    t_c: float             #: lobe centre, seconds (session-relative)
    a_peak: float          #: SIGNED peak amplitude, m/s²
    half_width_s: float    #: trapezoid half-width W, seconds
    frac_flat: float       #: plateau fraction f in [0, 1]
    r2_local: float        #: local R² over the ±W window (NaN when unknown)


class TrapezoidFit(PyramidModel):
    """The shared-shape trapezoid pulse pair matched to one ride."""

    lobe1: TrapezoidLobe       #: the first lobe in time
    lobe2: TrapezoidLobe
    joint_r2_mean: float       #: shared-shape mean R² across both lobes
    heatmap_energy: float      #: (W, f) grid support of the match


class SegmentGraphData(PyramidModel):
    """The arrays an editor plots for one ride.

    ``heatmap_lobe1`` / ``heatmap_lobe2`` are the per-lobe R² over the
    ``(grid_w_s, grid_f)`` template grid; ``correlation_t`` with
    ``best_pos_r2`` / ``best_neg_r2`` are the whole-trace best positive /
    negative template R² curves.
    """

    heatmap_lobe1: FloatArray2D
    heatmap_lobe2: FloatArray2D
    grid_w_s: FloatArray1D
    grid_f: FloatArray1D
    correlation_t: FloatArray1D
    best_pos_r2: FloatArray1D
    best_neg_r2: FloatArray1D

    @model_validator(mode="after")
    def _shapes_match(self) -> "SegmentGraphData":
        want = (self.grid_w_s.size, self.grid_f.size)
        for name in ("heatmap_lobe1", "heatmap_lobe2"):
            got = getattr(self, name).shape
            if got != want:
                raise ValueError(
                    f"{name} has shape {got} but the grids imply {want} "
                    f"(len(grid_w_s), len(grid_f))"
                )
        n = self.correlation_t.size
        if self.best_pos_r2.size != n or self.best_neg_r2.size != n:
            raise ValueError(
                f"correlation arrays must share one length, got "
                f"correlation_t={n}, best_pos_r2={self.best_pos_r2.size}, "
                f"best_neg_r2={self.best_neg_r2.size}"
            )
        return self


class SegmentorOutput(PyramidModel):
    """One elevator ride.

    ``trapezoid_parameters`` is the detector's pulse-pair fit (always set by
    the template-match detector). ``additional_graph_data`` is filled only
    when asked for, since it carries whole-trace arrays.
    """

    start_time: float
    end_time: float
    direction: Direction
    trapezoid_parameters: TrapezoidFit | None = None
    additional_graph_data: SegmentGraphData | None = None
