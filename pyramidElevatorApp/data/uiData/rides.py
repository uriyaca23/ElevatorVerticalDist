"""Rides in real time: the library's session API, in Unix-epoch ms.

The library (:mod:`pyramidElevatorDist.session`) works in seconds from the
session's first sample; the GT, the sensor files and the UI work in epoch
ms. This module calls the library and keeps its results as :class:`Ride`
records, which are the library's :class:`~pyramidElevatorDist.RidePrediction`
plus an id, where the ride came from, and its epoch-ms times.

* :func:`analyze`       — every ride a segmentor finds, each predicted.
* :func:`predictManual` — the Δh of a hand-marked interval.
* :func:`gtRide`        — a marked interval as a GT ride (barometer Δh).
* :func:`barometerRides` — the barometer segmentor's rides (GT suggestions).
* :func:`summary`       — net Δh and floors of a list of rides.
* :func:`rideDetail`    — one ride's template-match fit (R² heatmaps, lobes,
  correlation) and trapezoid Δh fit, for the detail graphs.
* :func:`predictAll`    — every predictor's Δh of one ride (the report's
  per-algorithm table).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel

from pyramidElevatorDist import (
    PREDICT_ALGORITHM_CONFIG,
    SEGMENT_ALGORITHM_CONFIG,
    PredictAlgorithm,
    PredictionAlgorithm,
    PredictionAlgorithmFactory,
    PredictionInput,
    PredictionOutput,
    RidePrediction,
    RideSummary,
    SegmentAlgorithm,
    SegmentationAlgorithm,
    SegmentationAlgorithmFactory,
    analyzeSession,
    predictInterval,
    sessionOrigin,
    summarizeRides,
)
from pyramidElevatorDist.exceptions import (
    InvalidSegmentError,
    MissingSensorError,
    PyramidElevatorDistError,
)

__all__ = [
    "Ride", "Analysis", "STREAMS",
    "DEFAULT_SEGMENTOR", "DEFAULT_PREDICTOR",
    "SUGGESTION_SEGMENTOR", "SUGGESTION_PREDICTOR",
    "streams", "analyze", "predictManual", "gtRide", "barometerRides", "summary",
    "Lobe", "RideDetail", "rideDetail", "DETAIL_SEGMENTOR", "DETAIL_PREDICTOR",
    "DETAIL_PAD_S", "predictAll",
]

#: The sensor streams the algorithms take.
STREAMS = ("accelerometer", "gyroscope", "magnetometer", "barometer")

#: The algorithms an analysis runs with unless others are picked.
DEFAULT_SEGMENTOR = SegmentAlgorithm.ACC_TEMPLATE_MATCH.value
DEFAULT_PREDICTOR = PredictAlgorithm.TRAPEZOID_ACCEL.value
#: GT suggestions: the rides the barometer finds, with the barometric
#: height difference as their height (the GT's own source).
SUGGESTION_SEGMENTOR = SegmentAlgorithm.PRESSURE_FILTER.value
SUGGESTION_PREDICTOR = PredictAlgorithm.BAROMETER_HEIGHT_DIFF.value
#: A ride's detail: the template-match fit (its R² heatmaps) and the
#: trapezoid Δh fit, whatever algorithms found the ride.
DETAIL_SEGMENTOR = SegmentAlgorithm.ACC_TEMPLATE_MATCH.value
DETAIL_PREDICTOR = PredictAlgorithm.TRAPEZOID_ACCEL.value
#: The detail's correlation curves cover the ride plus this much each side.
DETAIL_PAD_S = 10.0


class Ride(RidePrediction):
    """A :class:`~pyramidElevatorDist.RidePrediction` placed in real time."""

    id: str                                     #: unique on its screen
    #: found by the segmentor / a found ride moved by hand / marked by hand /
    #: a GT suggestion
    source: Literal["found", "edited", "manual", "suggestion"]
    start_ms: float                             #: Unix-epoch ms
    end_ms: float


class Analysis(BaseModel):
    """A session segmented with ``segmentor``, every ride predicted with
    ``predictor``. ``error`` says why there are no rides when the session
    can't be analysed (no accelerometer, …)."""

    segmentor: str
    predictor: str
    rides: list[Ride] = []
    error: str = ""


def streams(sensors: Any) -> dict[str, pd.DataFrame | None]:
    """The four streams of a session given as a dbFetching ``SensorData``, a
    ``SegmentorInput`` or a mapping; an empty stream is ``None``."""
    out = {}
    for name in STREAMS:
        frame = (sensors.get(name) if isinstance(sensors, Mapping)
                 else getattr(sensors, name, None))
        out[name] = frame if frame is not None and len(frame) else None
    return out


@lru_cache(maxsize=None)
def segmentor(name: str) -> SegmentationAlgorithm:
    """The segmentor ``name``, built once."""
    return SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(algorithm=name))


@lru_cache(maxsize=None)
def predictor(name: str) -> PredictionAlgorithm:
    """The predictor ``name``, built once."""
    return PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(algorithm=name))


def analyze(sensors: Any, segmentorName: str = DEFAULT_SEGMENTOR,
            predictorName: str = DEFAULT_PREDICTOR, *,
            source: Literal["found", "suggestion"] = "found") -> Analysis:
    """:func:`pyramidElevatorDist.analyzeSession` in epoch ms. A session the
    library can't analyse comes back with ``error`` set."""
    result = Analysis(segmentor=segmentorName, predictor=predictorName)
    try:
        found = analyzeSession(streams(sensors), segmentor(segmentorName),
                               predictor(predictorName))
    except PyramidElevatorDistError as e:
        result.error = f"{segmentorName}: {e}"
        return result
    result.rides = [_placed(r, found.origin_ms, f"{source}-{i}", source)
                    for i, r in enumerate(found.rides)]
    return result


def predictManual(sensors: Any, startMs: float, endMs: float,
                  direction: str = "auto", predictorName: str = DEFAULT_PREDICTOR,
                  rideId: str | None = None) -> Ride:
    """:func:`pyramidElevatorDist.predictInterval` on ``[startMs, endMs]``;
    ``direction`` ``"auto"`` lets the library work it out. Raises
    :class:`ValueError` with a message for the user when the interval or
    the direction can't be used."""
    s = streams(sensors)
    try:
        origin = sessionOrigin(s)
    except MissingSensorError:
        raise ValueError("the session has no accelerometer or barometer data") from None
    startMs, endMs = float(startMs), float(endMs)
    if not (math.isfinite(startMs) and math.isfinite(endMs)) or endMs <= startMs:
        raise ValueError("the marked interval needs start < end")
    if direction not in ("auto", "up", "down"):
        raise ValueError(f"direction must be auto, up or down, not {direction!r}")
    try:
        ride = predictInterval(s, (startMs - origin) / 1000.0, (endMs - origin) / 1000.0,
                               predictor(predictorName),
                               None if direction == "auto" else direction)
    except InvalidSegmentError:
        raise ValueError("couldn't tell the direction of the marked interval; "
                         "pick up or down") from None
    return Ride(**ride.model_dump(), id=rideId or f"manual-{int(startMs)}",
                source="manual", start_ms=startMs, end_ms=endMs)


def gtRide(sensors: Any, startMs: float, endMs: float, direction: str = "auto",
           predictorName: str = DEFAULT_PREDICTOR) -> Ride:
    """A marked interval as a GT ride: its height is the barometric height
    difference when the session has a barometer (the GT's own source),
    else ``predictorName``'s Δh."""
    using = (SUGGESTION_PREDICTOR if streams(sensors)["barometer"] is not None
             else predictorName)
    return predictManual(sensors, startMs, endMs, direction, using)


def barometerRides(sensors: Any) -> list[Ride]:
    """The rides the barometer segmentor finds, each with the barometric
    height difference. Empty without a barometer."""
    if streams(sensors)["barometer"] is None:
        return []
    return analyze(sensors, SUGGESTION_SEGMENTOR, SUGGESTION_PREDICTOR,
                   source="suggestion").rides


def summary(rides: list[RidePrediction]) -> RideSummary:
    """:func:`pyramidElevatorDist.summarizeRides`: counts, net Δh, floors."""
    return summarizeRides(rides)


def _placed(ride: RidePrediction, origin: float, rideId: str,
            source: Literal["found", "suggestion"]) -> Ride:
    return Ride(**ride.model_dump(), id=rideId, source=source,
                start_ms=origin + 1000.0 * ride.start_time,
                end_ms=origin + 1000.0 * ride.end_time)


# --------------------------------------------------------------------------
# One ride in detail
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Lobe:
    """One lobe of the template-match pulse pair, in epoch ms."""

    t_ms: float                  #: lobe centre
    a_peak: float                #: signed peak amplitude, m/s²
    half_width_s: float          #: trapezoid half-width W
    frac_flat: float             #: plateau fraction f
    r2: float                    #: local R²


@dataclass(frozen=True)
class RideDetail:
    """What the detail graphs of one ride show; times in epoch ms.

    The template-match part (``lobes``, ``heatmaps``, the correlation) is
    empty with ``fit_note`` saying why when nothing fits the interval; the
    trapezoid part (``template_*``) likewise with ``template_note``.
    """

    start_ms: float
    end_ms: float
    direction: str
    # template-match fit
    lobes: tuple[Lobe, Lobe] | None = None
    joint_r2: float | None = None
    heatmaps: tuple[np.ndarray, np.ndarray] | None = None   #: R² over (W, f)
    grid_w_s: np.ndarray | None = None
    grid_f: np.ndarray | None = None
    correlation_ms: np.ndarray | None = None
    best_pos_r2: np.ndarray | None = None
    best_neg_r2: np.ndarray | None = None
    fit_note: str = ""
    # trapezoid Δh fit
    template_ms: np.ndarray | None = None
    a_smooth: np.ndarray | None = None        #: the vertical a the fit was made on
    a_template: np.ndarray | None = None      #: the fitted trapezoid pair
    template_params: dict[str, float] = field(default_factory=dict)
    template_note: str = ""
    height_m: float | None = None
    ci_m: float | None = None
    accepted: bool = False
    reject_reason: str = ""


def rideDetail(sensors: Any, startMs: float, endMs: float, direction: str) -> RideDetail:
    """The ride in ``[startMs, endMs]`` through the template-match fit
    (``findSegmentInGivenInterval`` with its graph data) and the trapezoid
    predictor (``predictSegment``)."""
    s = streams(sensors)
    try:
        origin = sessionOrigin(s)
    except MissingSensorError:
        raise ValueError("the session has no accelerometer or barometer data") from None
    startMs, endMs = float(startMs), float(endMs)
    if s["accelerometer"] is None:
        note = "no accelerometer: no trapezoid fit"
        return RideDetail(startMs, endMs, direction, fit_note=note, template_note=note)
    lo, hi = (startMs - origin) / 1000.0, (endMs - origin) / 1000.0
    return RideDetail(startMs, endMs, direction,
                      **_templateMatch(s, origin, lo, hi, direction),
                      **_trapezoid(s, lo, hi, direction))


def _templateMatch(s: dict, origin: float, lo: float, hi: float,
                   direction: str) -> dict[str, Any]:
    try:
        fit = segmentor(DETAIL_SEGMENTOR).findSegmentInGivenInterval(
            s, lo, hi, direction, include_graph_data=True)
    except PyramidElevatorDistError as e:
        return {"fit_note": f"{type(e).__name__}: {e}"}
    if fit is None or fit.trapezoid_parameters is None or fit.additional_graph_data is None:
        return {"fit_note": "no trapezoid pulse pair fits this interval"}
    p, g = fit.trapezoid_parameters, fit.additional_graph_data
    lobes = tuple(Lobe(t_ms=origin + 1000.0 * L.t_c, a_peak=L.a_peak,
                       half_width_s=L.half_width_s, frac_flat=L.frac_flat,
                       r2=L.r2_local) for L in (p.lobe1, p.lobe2))
    t_ms = origin + 1000.0 * g.correlation_t
    pad = 1000.0 * DETAIL_PAD_S
    near = (t_ms >= origin + 1000.0 * lo - pad) & (t_ms <= origin + 1000.0 * hi + pad)
    return {"lobes": lobes, "joint_r2": p.joint_r2_mean,
            "heatmaps": (g.heatmap_lobe1, g.heatmap_lobe2),
            "grid_w_s": g.grid_w_s, "grid_f": g.grid_f,
            "correlation_ms": t_ms[near], "best_pos_r2": g.best_pos_r2[near],
            "best_neg_r2": g.best_neg_r2[near]}


def _trapezoid(s: dict, lo: float, hi: float, direction: str) -> dict[str, Any]:
    try:
        out = predictor(DETAIL_PREDICTOR).predictSegment(PredictionInput(
            accelerometer=s["accelerometer"], gyroscope=s["gyroscope"],
            barometer=s["barometer"], start_time=lo, end_time=hi, direction=direction))
    except (PyramidElevatorDistError, ValueError) as e:
        return {"template_note": f"{type(e).__name__}: {e}"}
    result = {"height_m": _finite(out.height_m), "ci_m": _finite(out.ci_m),
              "accepted": bool(out.accepted), "reject_reason": out.reject_reason}
    g = out.additional_graph_data
    t_ms = np.asarray(g.get("timestamp_ms", []), dtype=float)
    if "a_template" not in g or not t_ms.size:
        return {**result, "template_note": "no trapezoid fit"
                + (f" ({out.reject_reason})" if out.reject_reason else "")}
    params = dict(g.get("params") or {})
    for name in ("t_c1", "t_c2"):           # seconds from the window's first sample
        if name in params:
            params[f"{name}_ms"] = t_ms[0] + 1000.0 * float(params[name])
    return {**result, "template_ms": t_ms,
            "a_smooth": np.asarray(g["a_smooth"], dtype=float),
            "a_template": np.asarray(g["a_template"], dtype=float),
            "template_params": params}


def predictAll(sensors: Any, startMs: float, endMs: float,
               direction: str) -> dict[str, PredictionOutput | str]:
    """Every predictor's Δh of the ride in ``[startMs, endMs]``, by
    algorithm name: the library's ``PredictionOutput``, or why that
    predictor couldn't run (no barometer, …)."""
    s = streams(sensors)
    try:
        origin = sessionOrigin(s)
    except MissingSensorError:
        raise ValueError("the session has no accelerometer or barometer data") from None
    lo, hi = (float(startMs) - origin) / 1000.0, (float(endMs) - origin) / 1000.0
    out: dict[str, PredictionOutput | str] = {}
    for algorithm in PredictAlgorithm:
        try:
            out[algorithm.value] = predictor(algorithm.value).predictSegment(PredictionInput(
                accelerometer=s["accelerometer"], gyroscope=s["gyroscope"],
                barometer=s["barometer"], start_time=lo, end_time=hi,
                direction=direction))
        except (PyramidElevatorDistError, ValueError) as e:
            out[algorithm.value] = f"{type(e).__name__}: {e}"
    return out


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None
