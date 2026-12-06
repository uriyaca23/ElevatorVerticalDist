"""Shared input-validation helpers for the public entry points.

They only *reject malformed input* — every behavior of the algorithms
themselves (empty results, ``None`` on no-fit, reject outputs, ...) is
unchanged. Frame checks raise the specific
:mod:`pyramidElevatorDist.exceptions` subclass and name the entry point
(``func``) and the offending field (``param``).
"""
from __future__ import annotations

import math
from typing import Mapping, TypeVar

import numpy as np
import pandas as pd
from pydantic import ValidationError

from .exceptions import (
    InputTypeError,
    InvalidSegmentError,
    InvalidTrapezoidParamsError,
    MissingSensorError,
    UnknownReconstructError,
)
from .physics.reconstruct_az import RECONSTRUCT_CHOICES
from .schemas import ACC_SCHEMA, GYRO_SCHEMA, MAG_SCHEMA, PRS_SCHEMA
from .types.common import PyramidModel
from .types.prediction import PredictionInput
from .types.segmentation import SegmentorInput

M = TypeVar("M", bound=PyramidModel)


# --------------------------------------------------------------------------
# Sensor frames
# --------------------------------------------------------------------------

def validate_acc(acc: object, *, func: str,
                 param: str = "accelerometer") -> pd.DataFrame:
    return ACC_SCHEMA.validate(acc, func=func, param=param)


def validate_gyro(gyro: object, *, func: str,
                  param: str = "gyroscope") -> pd.DataFrame | None:
    """Validate an optional gyro stream.

    ``None`` — and, deliberately, an *empty* frame — mean "no gyroscope":
    the reconstruction stages treat a missing/empty gyro as a no-op and the
    UIs pass ``sensors.get("GYR")`` which may be empty. Anything non-empty
    must satisfy the gyro schema.
    """
    if gyro is None:
        return None
    if isinstance(gyro, pd.DataFrame) and len(gyro) == 0:
        return None
    return GYRO_SCHEMA.validate(gyro, func=func, param=param)


def validate_mag(mag: object, *, func: str,
                 param: str = "magnetometer") -> pd.DataFrame | None:
    """Validate an optional magnetometer stream (empty ≡ absent)."""
    if mag is None:
        return None
    if isinstance(mag, pd.DataFrame) and len(mag) == 0:
        return None
    return MAG_SCHEMA.validate(mag, func=func, param=param)


def validate_prs(prs: object, *, func: str, param: str = "barometer",
                 allow_empty: bool = False) -> pd.DataFrame | None:
    """Validate an optional pressure stream.

    With ``allow_empty=True`` (the prediction path) an empty frame is
    passed through so the barometer algorithm can report its documented
    ``"no_pressure"`` rejection.
    """
    if prs is None:
        return None
    if allow_empty and isinstance(prs, pd.DataFrame) and len(prs) == 0:
        return prs
    return PRS_SCHEMA.validate(prs, func=func, param=param)


def require_sensor(frame: pd.DataFrame | None, *, field: str, func: str,
                   needed_by: str) -> None:
    """Raise :class:`MissingSensorError` when ``frame`` was not provided."""
    if frame is None:
        raise MissingSensorError(
            f"{func}: {needed_by} needs the '{field}' stream, but the input "
            f"has {field}=None. Pass a DataFrame for '{field}'."
        )


def check_reconstruct(reconstruct: object, *, func: str) -> str:
    """Validate a ``reconstruct`` method name against RECONSTRUCT_CHOICES.

    Always validated — even without a gyro — so a typo can never silently
    degrade to the no-reconstruction path.
    """
    if not isinstance(reconstruct, str):
        raise InputTypeError(
            f"{func}: parameter 'reconstruct' must be a str, got "
            f"{type(reconstruct).__name__}."
        )
    if reconstruct not in RECONSTRUCT_CHOICES:
        raise UnknownReconstructError(
            f"{func}: unknown reconstruct method {reconstruct!r}; choose "
            f"one of {tuple(RECONSTRUCT_CHOICES)!r} (names are "
            f"case-sensitive)."
        )
    return reconstruct


# --------------------------------------------------------------------------
# Typed inputs
# --------------------------------------------------------------------------

def _coerce(data: object, model: type[M], *, func: str, example: str) -> M:
    """A ``model`` instance from itself or from a mapping of its fields.

    Raises :class:`InputTypeError` for anything else, and re-raises pydantic
    errors unchanged so the caller can map them to a specific exception.
    """
    if isinstance(data, model):
        return data
    if not isinstance(data, Mapping):
        raise InputTypeError(
            f"{func}: parameter 'data' must be a {model.__name__} or a "
            f"mapping like {example}, got {type(data).__name__}."
        )
    try:
        return model.model_validate(dict(data))
    except InputTypeError as exc:  # a non-DataFrame sensor stream
        raise InputTypeError(f"{func}: {exc}") from None


def coerce_segmentor_input(data: object, *, func: str) -> SegmentorInput:
    """Coerce + validate the frames of a SegmentorInput-or-mapping.

    Every provided frame is checked against its schema; empty gyroscope /
    magnetometer / barometer frames are normalized to ``None``. Which
    streams are *required* is up to each algorithm's ``verifyInput``.
    """
    try:
        data = _coerce(data, SegmentorInput, func=func,
                       example="{'accelerometer': acc_df}")
    except ValidationError as exc:
        raise InputTypeError(
            f"{func}: invalid 'data' — {_summarize(exc)}. Expected a "
            f"SegmentorInput or a mapping with keys among accelerometer, "
            f"gyroscope, magnetometer, barometer."
        ) from exc
    barometer = validate_prs(data.barometer, func=func, allow_empty=True)
    return SegmentorInput(
        accelerometer=(None if data.accelerometer is None
                       else validate_acc(data.accelerometer, func=func)),
        gyroscope=validate_gyro(data.gyroscope, func=func),
        magnetometer=validate_mag(data.magnetometer, func=func),
        barometer=(None if barometer is not None and len(barometer) == 0
                   else barometer),
    )


def coerce_prediction_input(data: object, *, func: str) -> PredictionInput:
    """Coerce a PredictionInput-or-mapping (frames are checked later, by the
    chosen algorithm's ``verifyInput``)."""
    try:
        return _coerce(
            data, PredictionInput, func=func,
            example=("{'accelerometer': acc_df, 'start_time': 12.0, "
                     "'end_time': 20.5, 'direction': 'up'}"),
        )
    except ValidationError as exc:
        if any(err.get("loc", ())[:1] == ("parameters",)
               for err in exc.errors()):
            raise InvalidTrapezoidParamsError(
                f"{func}: invalid 'parameters' — {_summarize(exc)}. Expected "
                f"{{'W': float > 0, 'f': float in [0, 1], "
                f"'abs_A': float >= 0}}."
            ) from exc
        raise InvalidSegmentError(
            f"{func}: invalid 'data' — {_summarize(exc)}. Expected "
            f"{{'start_time': float, 'end_time': float, "
            f"'direction': 'up'|'down'}} with finite end_time > start_time."
        ) from exc


def check_interval_bounds(start_time: object, end_time: object, *,
                          func: str) -> tuple[float, float]:
    """``(start_time, end_time)`` as floats: numbers with finite
    ``end_time > start_time``."""
    for name, v in (("start_time", start_time), ("end_time", end_time)):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
            raise InputTypeError(
                f"{func}: parameter '{name}' must be a number (seconds), got "
                f"{type(v).__name__}."
            )
    lo, hi = float(start_time), float(end_time)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise InvalidSegmentError(
            f"{func}: need finite end_time > start_time, got "
            f"start_time={lo!r}, end_time={hi!r}."
        )
    return lo, hi


def _summarize(exc: ValidationError) -> str:
    """One-line human summary of a pydantic ValidationError."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "value"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
