"""Session-level API: a whole session, or one hand-marked interval, from
raw streams to Δh.

* :func:`analyzeSession`  — every ride a segmentor finds, each with a
  predictor's Δh, and the net height / floors.
* :func:`predictInterval` — the Δh of one interval; works out the direction
  when it isn't given.
* :func:`summarizeRides`  — ride counts, net Δh of the accepted rides,
  floors.
* :func:`sessionOrigin`   — the session axis's zero as Unix-epoch ms.

All take the algorithms already built (``SegmentationAlgorithmFactory`` /
``PredictionAlgorithmFactory``), so a caller builds each once and reuses
it. Times are seconds on the session axis (see
:mod:`pyramidElevatorDist.types.segmentation`).
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Any, Iterable, Mapping

from ._validation import check_interval_bounds, coerce_segmentor_input
from .exceptions import (
    ConfigurationError,
    InputTypeError,
    InvalidSegmentError,
    MissingSensorError,
    PyramidElevatorDistError,
)
from .prediction import (
    PREDICT_ALGORITHM_CONFIG,
    PredictAlgorithm,
    PredictionAlgorithm,
    PredictionAlgorithmFactory,
)
from .segmentation import (
    SEGMENT_ALGORITHM_CONFIG,
    SegmentAlgorithm,
    SegmentationAlgorithm,
    SegmentationAlgorithmFactory,
)
from .types import Direction, PredictionInput, SegmentorInput
from .types.session import DirectionSource, RidePrediction, RideSummary, SessionAnalysis

__all__ = [
    "FLOOR_HEIGHT_M", "MIN_BAROMETER_CLIMB_M",
    "analyzeSession", "predictInterval", "summarizeRides", "sessionOrigin",
]

log = logging.getLogger(__name__)

#: Net height / this = floors.
FLOOR_HEIGHT_M = 3.0
#: :func:`predictInterval` takes the direction from the barometer when the
#: barometric height difference over the interval is at least this.
MIN_BAROMETER_CLIMB_M = 0.5


def sessionOrigin(data: SegmentorInput | Mapping[str, Any]) -> float:
    """The session axis's zero as Unix-epoch ms: the first accelerometer
    sample, else the first barometer sample. Add ``1000 * start_time`` to
    it to place a ride in real time."""
    func = "sessionOrigin"
    return _origin(coerce_segmentor_input(data, func=func), func)


def analyzeSession(data: SegmentorInput | Mapping[str, Any],
                   segmentor: SegmentationAlgorithm,
                   predictor: PredictionAlgorithm, *,
                   floor_height_m: float = FLOOR_HEIGHT_M) -> SessionAnalysis:
    """Every ride ``segmentor`` finds in ``data``, each with ``predictor``'s
    Δh, and their :func:`summarizeRides`.

    A ride the predictor can't handle stays in the list, rejected with the
    error as its ``reject_reason``; errors about the session itself (a
    stream the segmentor needs is missing, a malformed frame) raise.
    """
    func = "analyzeSession"
    _check_built(segmentor, SegmentationAlgorithm, "segmentor", func)
    _check_built(predictor, PredictionAlgorithm, "predictor", func)
    data = coerce_segmentor_input(data, func=func)
    origin = _origin(data, func)
    rides = [_predict(data, predictor, seg.start_time, seg.end_time,
                      seg.direction, "segmentor")
             for seg in segmentor.findSegmentsInData(data)]
    return SessionAnalysis(
        segmentor=segmentor.name, predictor=predictor.name, origin_ms=origin,
        rides=rides, summary=summarizeRides(rides, floor_height_m=floor_height_m))


def predictInterval(data: SegmentorInput | Mapping[str, Any],
                    start_time: float, end_time: float,
                    predictor: PredictionAlgorithm,
                    direction: Direction | None = None, *,
                    segmentor: SegmentationAlgorithm | None = None,
                    ) -> RidePrediction:
    """``predictor``'s Δh of the ride in ``[start_time, end_time]``.

    Without ``direction``, the barometric height difference over the
    interval decides when it is at least :data:`MIN_BAROMETER_CLIMB_M`;
    otherwise ``segmentor``'s fit inside the interval does (default: the
    ``acc_template_match`` segmentor). :class:`InvalidSegmentError` when
    neither can tell. As in :func:`analyzeSession`, a prediction that fails
    comes back rejected rather than raising.
    """
    func = "predictInterval"
    _check_built(predictor, PredictionAlgorithm, "predictor", func)
    if segmentor is not None:
        _check_built(segmentor, SegmentationAlgorithm, "segmentor", func)
    data = coerce_segmentor_input(data, func=func)
    t_lo, t_hi = check_interval_bounds(start_time, end_time, func=func)
    _origin(data, func)
    if direction is None:
        direction, source = _intervalDirection(data, t_lo, t_hi, segmentor, func)
    elif direction in ("up", "down"):
        source = "given"
    else:
        raise InvalidSegmentError(
            f"{func}: direction must be 'up', 'down' or None, got {direction!r}.")
    return _predict(data, predictor, t_lo, t_hi, direction, source)


def summarizeRides(rides: Iterable[RidePrediction], *,
                   floor_height_m: float = FLOOR_HEIGHT_M) -> RideSummary:
    """How many rides, how many accepted (with a Δh), their net Δh, and the
    floors it makes at ``floor_height_m`` per floor."""
    func = "summarizeRides"
    rides = list(rides)
    for i, ride in enumerate(rides):
        if not isinstance(ride, RidePrediction):
            raise InputTypeError(
                f"{func}: rides[{i}] must be a RidePrediction, got "
                f"{type(ride).__name__}.")
    if isinstance(floor_height_m, bool) or not isinstance(floor_height_m, (int, float)) \
            or not math.isfinite(floor_height_m) or floor_height_m <= 0:
        raise ConfigurationError(
            f"{func}: floor_height_m must be a positive number, got {floor_height_m!r}.")
    accepted = [r for r in rides if r.accepted and r.height_m is not None]
    net = float(sum(r.height_m for r in accepted))
    return RideSummary(rides=len(rides), accepted=len(accepted), net_height_m=net,
                       floor_height_m=float(floor_height_m),
                       floors=int(round(net / floor_height_m)))


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------

def _origin(data: SegmentorInput, func: str) -> float:
    first = data.accelerometer if data.accelerometer is not None else data.barometer
    if first is None or not len(first):
        raise MissingSensorError(
            f"{func}: the session needs an accelerometer or a barometer stream; "
            f"both are missing.")
    return float(first["timestamp_ms"].iloc[0])


def _check_built(algorithm: object, base: type, name: str, func: str) -> None:
    if not isinstance(algorithm, base):
        factory = ("SegmentationAlgorithmFactory" if base is SegmentationAlgorithm
                   else "PredictionAlgorithmFactory")
        raise InputTypeError(
            f"{func}: '{name}' must be a built {base.__name__} "
            f"({factory}.from_config(...)), got {type(algorithm).__name__}.")


def _predict(data: SegmentorInput, predictor: PredictionAlgorithm,
             start_time: float, end_time: float, direction: Direction,
             source: DirectionSource) -> RidePrediction:
    ride = RidePrediction(start_time=start_time, end_time=end_time,
                          direction=direction, direction_source=source,
                          predictor=predictor.name)
    try:
        out = predictor.predictSegment(PredictionInput(
            accelerometer=data.accelerometer, gyroscope=data.gyroscope,
            barometer=data.barometer, start_time=start_time,
            end_time=end_time, direction=direction))
    except (PyramidElevatorDistError, ValueError) as e:
        return ride.model_copy(update={"reject_reason": f"{type(e).__name__}: {e}"})
    return ride.model_copy(update={
        "height_m": _finite(out.height_m), "ci_m": _finite(out.ci_m),
        "accepted": bool(out.accepted), "reject_reason": out.reject_reason})


def _intervalDirection(data: SegmentorInput, t_lo: float, t_hi: float,
                       segmentor: SegmentationAlgorithm | None,
                       func: str) -> tuple[Direction, DirectionSource]:
    if data.barometer is not None:
        try:
            # barometer_height_diff reports the measured sign, whatever
            # direction it is told.
            out = _builtPredictor(PredictAlgorithm.BAROMETER_HEIGHT_DIFF.value).predictSegment(
                PredictionInput(accelerometer=data.accelerometer, barometer=data.barometer,
                                start_time=t_lo, end_time=t_hi, direction="up"))
            if out.accepted and math.isfinite(out.height_m) \
                    and abs(out.height_m) >= MIN_BAROMETER_CLIMB_M:
                return ("up" if out.height_m > 0 else "down"), "barometer"
        except PyramidElevatorDistError as e:
            log.info("%s: no barometric direction: %s", func, e)
    if data.accelerometer is not None:
        segmentor = segmentor or _builtSegmentor(SegmentAlgorithm.ACC_TEMPLATE_MATCH.value)
        try:
            fit = segmentor.findSegmentInGivenInterval(
                data, t_lo, t_hi, include_graph_data=False)
        except (PyramidElevatorDistError, NotImplementedError) as e:
            log.info("%s: no fit in the interval: %s", func, e)
            fit = None
        if fit is not None:
            return fit.direction, "interval_fit"
    raise InvalidSegmentError(
        f"{func}: can't tell the direction of [{t_lo:g}, {t_hi:g}] s (no clear "
        f"barometric climb and no ride fit); pass direction='up' or 'down'.")


@lru_cache(maxsize=None)
def _builtSegmentor(name: str) -> SegmentationAlgorithm:
    return SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(algorithm=name))


@lru_cache(maxsize=None)
def _builtPredictor(name: str) -> PredictionAlgorithm:
    return PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(algorithm=name))


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None
