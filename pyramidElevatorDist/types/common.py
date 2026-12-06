"""Shared pieces of the public models: the pydantic base, numpy-array field
types, the ride ``Direction``, and the field checks both stages use."""
from __future__ import annotations

import math
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PlainSerializer,
    ValidationInfo,
)

from ..exceptions import InputTypeError

#: Ride direction, shared by the segmentation and prediction models.
Direction = Literal["up", "down"]


class PyramidModel(BaseModel):
    """Base for every public result/spec model.

    * ``arbitrary_types_allowed`` — numpy arrays are first-class fields.
    * ``validate_assignment`` — mutating a field re-validates it.
    * ``extra="forbid"`` — unknown keys fail loudly (catches typos like
      ``"star_s"`` that a plain dict would swallow).
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=True,
        extra="forbid",
    )


def _as_1d_float64(v: object) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"expected a 1-D float array, got shape {arr.shape}")
    return arr


def _as_2d_float64(v: object) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D float array, got shape {arr.shape}")
    return arr


def _array_to_list(v: np.ndarray) -> list:
    return v.tolist()


#: 1-D float64 ndarray field — coerced via ``np.asarray``; serialized to a
#: plain list only in ``model_dump(mode="json")``.
FloatArray1D = Annotated[
    np.ndarray,
    BeforeValidator(_as_1d_float64),
    PlainSerializer(_array_to_list, when_used="json"),
]

#: 2-D float64 ndarray field.
FloatArray2D = Annotated[
    np.ndarray,
    BeforeValidator(_as_2d_float64),
    PlainSerializer(_array_to_list, when_used="json"),
]


def frame_or_none(value: Any, info: ValidationInfo) -> pd.DataFrame | None:
    """Field validator: a sensor stream is a ``DataFrame`` or ``None``.

    Only the type is checked here; columns are validated against
    :mod:`pyramidElevatorDist.schemas` by whoever needs the stream.
    """
    if value is not None and not isinstance(value, pd.DataFrame):
        raise InputTypeError(
            f"field '{info.field_name}' must be a pandas.DataFrame or None, "
            f"got {type(value).__name__}."
        )
    return value


def check_interval(start_time: float, end_time: float) -> None:
    """Raise ``ValueError`` unless ``start_time < end_time``, both finite."""
    if not (math.isfinite(start_time) and math.isfinite(end_time)):
        raise ValueError(
            f"start_time/end_time must be finite, got start_time="
            f"{start_time!r}, end_time={end_time!r}"
        )
    if end_time <= start_time:
        raise ValueError(
            f"end_time must be > start_time, got start_time={start_time!r}, "
            f"end_time={end_time!r}"
        )
