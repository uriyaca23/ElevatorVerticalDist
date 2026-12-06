"""Typed output of the session-level API (:mod:`pyramidElevatorDist.session`).

* :class:`RidePrediction` — one ride: where it is, which way, its Δh.
* :class:`RideSummary`    — ride counts, the net Δh of the accepted rides
  and the floors it makes.
* :class:`SessionAnalysis` — every ride a segmentor found in a session,
  each predicted, and their summary.

Times are seconds on the package's session axis (see
:mod:`.segmentation`); :attr:`SessionAnalysis.origin_ms` is that axis's
zero as Unix-epoch milliseconds.
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import model_validator

from .common import Direction, PyramidModel

__all__ = ["DirectionSource", "RidePrediction", "RideSummary", "SessionAnalysis"]

#: Where a ride's direction came from: the segmentor that found the ride,
#: the caller, the barometric height difference over the interval, or the
#: segmentor's fit inside a hand-marked interval.
DirectionSource = Literal["segmentor", "given", "barometer", "interval_fit"]


class RidePrediction(PyramidModel):
    """One ride and its predicted Δh.

    When the predictor failed, ``height_m`` / ``ci_m`` are ``None``,
    ``accepted`` is ``False`` and ``reject_reason`` names the error.
    """

    start_time: float                        #: seconds (session axis)
    end_time: float
    direction: Direction
    direction_source: DirectionSource = "segmentor"
    predictor: str                           #: the predictor's algorithm name
    height_m: float | None = None            #: signed Δh, metres
    ci_m: float | None = None                #: 90 % CI half-width, metres
    accepted: bool = False                   #: passed the predictor's quality filter
    reject_reason: str = ""

    @model_validator(mode="after")
    def _interval(self) -> "RidePrediction":
        if not (math.isfinite(self.start_time) and math.isfinite(self.end_time)
                and self.end_time > self.start_time):
            raise ValueError(
                f"need finite end_time > start_time, got "
                f"{self.start_time!r}, {self.end_time!r}")
        return self


class RideSummary(PyramidModel):
    """Counts and the net height of a list of rides."""

    rides: int
    accepted: int                            #: accepted rides with a Δh
    net_height_m: float                      #: sum of the accepted rides' Δh
    floor_height_m: float
    floors: int                              #: round(net_height_m / floor_height_m)


class SessionAnalysis(PyramidModel):
    """A session segmented by ``segmentor``, every ride predicted by
    ``predictor``."""

    segmentor: str
    predictor: str
    origin_ms: float                         #: t = 0 of the session axis, epoch ms
    rides: list[RidePrediction]
    summary: RideSummary
