"""The interface every segmentation algorithm implements.

A :class:`SegmentationAlgorithm` is registered with
:class:`~.factory.SegmentationAlgorithmFactory`, which builds it from a
``SEGMENT_ALGORITHM_CONFIG``. It loads its hyperparameters from the
``hyperparameters.yaml`` next to its code (validated against its
``CONFIG_MODEL``) and offers:

* :meth:`~SegmentationAlgorithm.findSegmentsInData` — every ride in a
  session, as :class:`~pyramidElevatorDist.types.SegmentorOutput` models.
* :meth:`~SegmentationAlgorithm.findSegmentInGivenInterval` — the ride inside
  one hand-marked interval (algorithms that can fit one).
* :meth:`~SegmentationAlgorithm.detect` — the research table: one row per
  ride with ``start_ci`` / ``end_ci`` / ``duration`` / ``type`` /
  ``probability_ci``, on the algorithm's own input frame. The evaluation
  harnesses use it.

Both typed methods take the raw sensor streams (a
:class:`~pyramidElevatorDist.types.SegmentorInput` or a mapping of its
fields) and run :meth:`~SegmentationAlgorithm.verifyInput` first. Whatever
preparation an algorithm needs — resampling, orientation reconstruction,
pressure → altitude — it does itself, as its YAML says.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Mapping

import pandas as pd
from pydantic import BaseModel

from pyramidElevatorDist._validation import (
    check_interval_bounds,
    coerce_segmentor_input,
)
from pyramidElevatorDist.exceptions import InvalidSegmentError
from pyramidElevatorDist.schemas import SEGMENTS_TABLE_SCHEMA
from pyramidElevatorDist.types.common import Direction
from pyramidElevatorDist.types.segmentation import SegmentorInput, SegmentorOutput
from pyramidElevatorDist.utils.hyperparameters import load_hyperparameters

__all__ = ["SegmentationAlgorithm"]


class SegmentationAlgorithm(ABC):
    """Base class of every registered segmentation algorithm.

    Subclasses set :attr:`HYPERPARAMETERS_PATH` and :attr:`CONFIG_MODEL`,
    register themselves with ``@SegmentationAlgorithmFactory.register(...)``
    (which sets :attr:`name`), and implement :meth:`verifyInput`,
    :meth:`_detect` and :meth:`_find_segments` (plus
    :meth:`_find_segment_in_interval` when they can fit a hand-marked
    interval).

    Parameters
    ----------
    config:
        Ready hyperparameters; ``None`` loads ``HYPERPARAMETERS_PATH``.
    overrides:
        Values replacing individual YAML entries (ignored with ``config``).
    """

    #: Registry name, set by the factory's ``register`` decorator.
    name: ClassVar[str] = ""
    #: The algorithm's ``hyperparameters.yaml``.
    HYPERPARAMETERS_PATH: ClassVar[Path]
    #: The pydantic model the YAML is validated against.
    CONFIG_MODEL: ClassVar[type[BaseModel]]

    def __init__(self, config: BaseModel | None = None, *,
                 overrides: Mapping[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_hyperparameters(
            self.HYPERPARAMETERS_PATH, self.CONFIG_MODEL, overrides,
        )

    # ------------------------------------------------------------------
    # Typed API
    # ------------------------------------------------------------------
    def findSegmentsInData(
        self,
        data: SegmentorInput | Mapping[str, Any],
        include_graph_data: bool = False,
    ) -> list[SegmentorOutput]:
        """Detect every elevator ride in a session.

        Parameters
        ----------
        data:
            A :class:`SegmentorInput` or a mapping of its fields: the raw
            sensor streams, at any (even variable) sample rate.
        include_graph_data:
            Also fill ``additional_graph_data`` for every ride (algorithms
            that have any). Off by default: it carries whole-trace arrays.

        Returns
        -------
        list[SegmentorOutput]
            One per detected ride, in time order. Times are seconds from the
            first accelerometer sample (the first barometer sample when no
            accelerometer is given).
        """
        func = f"{type(self).__name__}.findSegmentsInData"
        data = coerce_segmentor_input(data, func=func)
        self.verifyInput(data, func=func)
        return self._find_segments(data, include_graph_data=include_graph_data)

    def findSegmentInGivenInterval(
        self,
        data: SegmentorInput | Mapping[str, Any],
        start_time: float,
        end_time: float,
        direction: Direction | None = None,
        force_fresh_fit: bool = False,
        include_graph_data: bool = True,
    ) -> SegmentorOutput | None:
        """The ride inside a user-marked interval ``[start_time, end_time]``
        (seconds, on the axis :meth:`findSegmentsInData` uses), or ``None``
        when the window holds none. ``direction`` (``"up"`` / ``"down"``),
        when given, tells the algorithm which ride to look for."""
        func = f"{type(self).__name__}.findSegmentInGivenInterval"
        data = coerce_segmentor_input(data, func=func)
        t_lo, t_hi = check_interval_bounds(start_time, end_time, func=func)
        if direction not in (None, "up", "down"):
            raise InvalidSegmentError(
                f"{func}: direction must be 'up', 'down' or None, got "
                f"{direction!r}."
            )
        self.verifyInput(data, func=func)
        return self._find_segment_in_interval(
            data, t_lo, t_hi, direction=direction,
            force_fresh_fit=bool(force_fresh_fit),
            include_graph_data=include_graph_data,
        )

    @abstractmethod
    def verifyInput(self, data: SegmentorInput, *,
                    func: str = "verifyInput") -> None:
        """Raise unless every stream this algorithm needs is present.
        ``func`` names the entry point in error messages."""

    # ------------------------------------------------------------------
    # Research API
    # ------------------------------------------------------------------
    def detect(self, data: pd.DataFrame,
               gyro: pd.DataFrame | None = None) -> pd.DataFrame:
        """The ride table on the algorithm's own input frame (see each
        algorithm's :meth:`_detect`), validated against
        ``SEGMENTS_TABLE_SCHEMA``."""
        out = self._detect(data, gyro=gyro)
        # A violation is a package bug (InternalContractError), never a
        # caller error.
        return SEGMENTS_TABLE_SCHEMA.validate(
            out, func=f"{type(self).__name__}.detect", param="return",
            internal=True,
        )

    # ------------------------------------------------------------------
    # Implementations
    # ------------------------------------------------------------------
    @abstractmethod
    def _detect(self, data: pd.DataFrame, *,
                gyro: pd.DataFrame | None) -> pd.DataFrame:
        """The unvalidated ride table for :meth:`detect`."""

    @abstractmethod
    def _find_segments(self, data: SegmentorInput, *,
                       include_graph_data: bool) -> list[SegmentorOutput]:
        """:meth:`findSegmentsInData` on validated input."""

    def _find_segment_in_interval(
        self, data: SegmentorInput, t_lo: float, t_hi: float, *,
        direction: Direction | None,
        force_fresh_fit: bool, include_graph_data: bool,
    ) -> SegmentorOutput | None:
        """:meth:`findSegmentInGivenInterval` on validated input."""
        raise NotImplementedError(
            f"the {self.name} segmentor cannot fit a hand-marked interval"
        )
