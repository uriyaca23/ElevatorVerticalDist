"""Public typed models of the pyramidElevatorDist API.

* :mod:`.segmentation` — :class:`SegmentorInput` → :class:`SegmentorOutput`
  (+ :class:`TrapezoidFit`, :class:`TrapezoidLobe`, :class:`SegmentGraphData`).
* :mod:`.prediction` — :class:`PredictionInput` → :class:`PredictionOutput`
  (+ :class:`TrapezoidShape`).
* :mod:`.session` — what :mod:`pyramidElevatorDist.session` returns:
  :class:`RidePrediction`, :class:`RideSummary`, :class:`SessionAnalysis`.
* :mod:`.common` — the shared base model, array field types and
  :data:`Direction`.
"""
from .common import Direction, FloatArray1D, FloatArray2D, PyramidModel  # noqa: F401
from .prediction import (  # noqa: F401
    PredictionInput,
    PredictionOutput,
    TrapezoidShape,
)
from .segmentation import (  # noqa: F401
    SegmentGraphData,
    SegmentorInput,
    SegmentorOutput,
    TrapezoidFit,
    TrapezoidLobe,
)
from .session import (  # noqa: F401
    DirectionSource,
    RidePrediction,
    RideSummary,
    SessionAnalysis,
)

__all__ = [
    "PyramidModel",
    "FloatArray1D",
    "FloatArray2D",
    "Direction",
    "SegmentorInput",
    "TrapezoidLobe",
    "TrapezoidFit",
    "SegmentGraphData",
    "SegmentorOutput",
    "TrapezoidShape",
    "PredictionInput",
    "PredictionOutput",
    "DirectionSource",
    "RidePrediction",
    "RideSummary",
    "SessionAnalysis",
]
