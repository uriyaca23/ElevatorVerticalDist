"""Typed input and output of the public prediction API.

* :class:`PredictionInput`  — one ride to measure: the session's streams, the
  ride interval, and an optional manual :class:`TrapezoidShape`.
* :class:`PredictionOutput` — one algorithm's Δh estimate for that ride.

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

import math
from typing import Any

import pandas as pd
from pydantic import Field, field_validator, model_validator

from .common import Direction, PyramidModel, check_interval, frame_or_none

__all__ = [
    "TrapezoidShape",
    "PredictionInput",
    "PredictionOutput",
]


class TrapezoidShape(PyramidModel):
    """A manually edited trapezoid pulse shape (overrides the fitted one)."""

    W: float          #: half-width, seconds (> 0)
    f: float          #: plateau fraction in [0, 1]
    abs_A: float      #: absolute peak amplitude, m/s² (>= 0)

    @model_validator(mode="after")
    def _finite_and_in_range(self) -> "TrapezoidShape":
        for name in ("W", "f", "abs_A"):
            v = getattr(self, name)
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v!r}")
        if self.W <= 0:
            raise ValueError(f"W must be > 0 (seconds), got {self.W!r}")
        if not 0.0 <= self.f <= 1.0:
            raise ValueError(f"f must be in [0, 1], got {self.f!r}")
        if self.abs_A < 0:
            raise ValueError(f"abs_A must be >= 0 (m/s²), got {self.abs_A!r}")
        return self


class PredictionInput(PyramidModel):
    """One ride to measure, on the session's own time axis.

    The frames are the *whole* session (not a pre-cut ride): the
    accelerometer algorithms cut the ride and the stationary windows around
    it themselves, which they need for gravity calibration. ``parameters``
    is an optional manual trapezoid override, used only by the trapezoid
    algorithm; ``None`` means the algorithm fits its own.
    """

    accelerometer: pd.DataFrame | None = None
    gyroscope: pd.DataFrame | None = None
    barometer: pd.DataFrame | None = None
    start_time: float
    end_time: float
    direction: Direction
    parameters: TrapezoidShape | None = None

    check_frames = field_validator(
        "accelerometer", "gyroscope", "barometer", mode="before",
    )(frame_or_none)

    @model_validator(mode="after")
    def _interval_valid(self) -> "PredictionInput":
        check_interval(self.start_time, self.end_time)
        return self


class PredictionOutput(PyramidModel):
    """One algorithm's Δh estimate for one ride.

    ``height_m`` is signed (up +, down −) and ``direction`` is its sign. On
    rejected rides ``accepted`` is False and ``reject_reason`` says why;
    ``ci_m`` / ``sigma_m`` are then NaN or inf. ``additional_graph_data``
    holds algorithm-specific extras (fitted parameters, the smoothed signal
    and fitted template, quality features); its keys differ per algorithm
    and per fit mode, so read it with ``.get``.
    """

    direction: Direction
    height_m: float            #: signed Δh, metres
    ci_m: float                #: 90 % CI half-width, metres
    score: float               #: quality score: 0 = excellent, higher = worse
    accepted: bool             #: passed the quality filter
    reject_reason: str = ""    #: empty when accepted
    sigma_m: float             #: theoretical σ of the Δh error, before conformal scaling
    additional_graph_data: dict[str, Any] = Field(default_factory=dict)
