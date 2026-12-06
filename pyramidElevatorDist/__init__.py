"""pyramidElevatorDist — estimate elevator vertical travel from phone sensors.

Each stage is an algorithm you build from a config through its factory, then
call::

    from pyramidElevatorDist import (
        SEGMENT_ALGORITHM_CONFIG, SegmentationAlgorithmFactory,
        PREDICT_ALGORITHM_CONFIG, PredictionAlgorithmFactory,
        PredictionInput,
    )

    segmentor = SegmentationAlgorithmFactory.from_config(
        SEGMENT_ALGORITHM_CONFIG(algorithm="acc_template_match"))
    predictor = PredictionAlgorithmFactory.from_config(
        PREDICT_ALGORITHM_CONFIG(algorithm="trapezoid_accel"))

    for ride in segmentor.findSegmentsInData({"accelerometer": acc}):
        out = predictor.predictSegment(PredictionInput(
            accelerometer=acc, start_time=ride.start_time,
            end_time=ride.end_time, direction=ride.direction))

* ``segmentor.findSegmentsInData(data)``                 — every ride.
* ``segmentor.findSegmentInGivenInterval(data, s, e)``   — the ride in one
                                                          hand-marked interval.
* ``predictor.predictSegment(data)``                     — Δh + CI of one ride.
* ``analyzeSession(data, segmentor, predictor)``        — every ride with its
                                                          Δh, net height and
                                                          floors.
* ``predictInterval(data, s, e, predictor)``            — Δh of one
                                                          hand-marked interval
                                                          (direction worked out
                                                          when not given).
* ``reconstructedSignal(acc, gyro, reconstruct)``        — whole-trace vertical
                                                          accel for display.
* ``barometricAltitude(prs)``                            — whole-trace
                                                          barometric altitude.

Both stages take the raw sensor streams — a :class:`SegmentorInput` /
:class:`PredictionInput` or a mapping of the same fields; frames are pandas
DataFrames with ``timestamp_ms`` plus ``x``, ``y``, ``z`` (or ``pressure``
for the barometer), see :mod:`.schemas`. Every algorithm loads its
hyperparameters from the ``hyperparameters.yaml`` next to its code,
including how it prepares the raw data (resampling, orientation
reconstruction); ``overrides`` on the config replaces values for one run.
"""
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
from .session import (
    FLOOR_HEIGHT_M,
    analyzeSession,
    predictInterval,
    sessionOrigin,
    summarizeRides,
)
from .signal import (
    RECONSTRUCT_CHOICES,
    DisplaySeries,
    barometricAltitude,
    displaySeries,
    reconstructedSignal,
)
from .prediction.algorithms import CalibrationSample
from .types import (
    Direction,
    PredictionInput,
    PredictionOutput,
    RidePrediction,
    RideSummary,
    SegmentGraphData,
    SessionAnalysis,
    SegmentorInput,
    SegmentorOutput,
    TrapezoidFit,
    TrapezoidLobe,
    TrapezoidShape,
)
from .schemas import (
    ACC_SCHEMA,
    ALTITUDE_SCHEMA,
    FrameSchema,
    GYRO_SCHEMA,
    MAG_SCHEMA,
    PRS_SCHEMA,
    RECONSTRUCTED_SIGNAL_SCHEMA,
    SEGMENTS_TABLE_SCHEMA,
)
from .exceptions import (
    BadDtypeError,
    CalibrationFileError,
    ConfigurationError,
    DataNotFoundError,
    EmptyInputError,
    FrameValidationError,
    InputTypeError,
    InternalContractError,
    InvalidSegmentError,
    InvalidTrapezoidParamsError,
    MissingColumnsError,
    MissingSensorError,
    NaNValuesError,
    NonMonotonicTimestampsError,
    PyramidElevatorDistError,
    UnknownAlgorithmError,
    UnknownReconstructError,
)

__version__ = "0.4.0"

__all__ = [
    # stages: factories, configs, algorithm interfaces
    "SegmentationAlgorithmFactory",
    "SEGMENT_ALGORITHM_CONFIG",
    "SegmentAlgorithm",
    "SegmentationAlgorithm",
    "PredictionAlgorithmFactory",
    "PREDICT_ALGORITHM_CONFIG",
    "PredictAlgorithm",
    "PredictionAlgorithm",
    # whole sessions / hand-marked intervals
    "analyzeSession",
    "predictInterval",
    "summarizeRides",
    "sessionOrigin",
    # display helpers
    "reconstructedSignal",
    "displaySeries",
    "barometricAltitude",
    # choice constants
    "RECONSTRUCT_CHOICES",
    "FLOOR_HEIGHT_M",
    # typed models
    "Direction",
    "SegmentorInput",
    "SegmentorOutput",
    "TrapezoidLobe",
    "TrapezoidFit",
    "SegmentGraphData",
    "PredictionInput",
    "PredictionOutput",
    "TrapezoidShape",
    "DisplaySeries",
    "CalibrationSample",
    "RidePrediction",
    "RideSummary",
    "SessionAnalysis",
    # frame schemas
    "FrameSchema",
    "ACC_SCHEMA",
    "GYRO_SCHEMA",
    "MAG_SCHEMA",
    "PRS_SCHEMA",
    "RECONSTRUCTED_SIGNAL_SCHEMA",
    "ALTITUDE_SCHEMA",
    "SEGMENTS_TABLE_SCHEMA",
    # exceptions
    "PyramidElevatorDistError",
    "InputTypeError",
    "FrameValidationError",
    "MissingColumnsError",
    "EmptyInputError",
    "BadDtypeError",
    "NaNValuesError",
    "NonMonotonicTimestampsError",
    "InvalidSegmentError",
    "InvalidTrapezoidParamsError",
    "MissingSensorError",
    "UnknownAlgorithmError",
    "UnknownReconstructError",
    "CalibrationFileError",
    "ConfigurationError",
    "DataNotFoundError",
    "InternalContractError",
]
