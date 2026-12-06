"""The package exposes exactly its stage factories, configs and algorithm
interfaces, display helpers, choice constants, typed models, frame schemas,
and exceptions — the only surface the UIs are allowed to call."""
from __future__ import annotations

import pyramidElevatorDist as pkg
from pyramidElevatorDist import prediction, segmentation, signal


_STAGES = {
    "SegmentationAlgorithmFactory", "SEGMENT_ALGORITHM_CONFIG",
    "SegmentAlgorithm", "SegmentationAlgorithm",
    "PredictionAlgorithmFactory", "PREDICT_ALGORITHM_CONFIG",
    "PredictAlgorithm", "PredictionAlgorithm",
}

_PUBLIC_FUNCS = {"reconstructedSignal", "displaySeries",
                 "barometricAltitude", "analyzeSession", "predictInterval",
                 "summarizeRides", "sessionOrigin"}

_CHOICE_CONSTANTS = {"RECONSTRUCT_CHOICES", "FLOOR_HEIGHT_M"}

_MODELS = {
    "Direction", "SegmentorInput", "SegmentorOutput", "TrapezoidLobe",
    "TrapezoidFit", "SegmentGraphData", "PredictionInput", "PredictionOutput",
    "TrapezoidShape", "DisplaySeries", "CalibrationSample",
    "RidePrediction", "RideSummary", "SessionAnalysis",
}

_SCHEMAS = {
    "FrameSchema", "ACC_SCHEMA", "GYRO_SCHEMA", "MAG_SCHEMA", "PRS_SCHEMA",
    "RECONSTRUCTED_SIGNAL_SCHEMA", "ALTITUDE_SCHEMA", "SEGMENTS_TABLE_SCHEMA",
}

_EXCEPTIONS = {
    "PyramidElevatorDistError", "InputTypeError", "FrameValidationError",
    "MissingColumnsError", "EmptyInputError", "BadDtypeError",
    "NaNValuesError", "NonMonotonicTimestampsError",
    "InvalidSegmentError", "InvalidTrapezoidParamsError", "MissingSensorError",
    "UnknownAlgorithmError", "UnknownReconstructError",
    "CalibrationFileError", "ConfigurationError", "InternalContractError",
    "DataNotFoundError",
}


def test_top_level_exports():
    assert set(pkg.__all__) == (
        _STAGES | _PUBLIC_FUNCS | _CHOICE_CONSTANTS | _MODELS | _SCHEMAS
        | _EXCEPTIONS
    )
    for name in _PUBLIC_FUNCS:
        assert callable(getattr(pkg, name))
    for name in pkg.__all__:
        assert getattr(pkg, name) is not None
    assert isinstance(pkg.RECONSTRUCT_CHOICES, list)
    assert pkg.RECONSTRUCT_CHOICES[0] == "none"
    assert pkg.__version__ == "0.4.0"


def test_each_stage_is_a_factory_built_object():
    seg = pkg.SegmentationAlgorithmFactory.from_config(
        pkg.SEGMENT_ALGORITHM_CONFIG(algorithm="acc_template_match"))
    pred = pkg.PredictionAlgorithmFactory.from_config(
        pkg.PREDICT_ALGORITHM_CONFIG(algorithm="trapezoid_accel"))
    for method in ("findSegmentsInData", "findSegmentInGivenInterval",
                   "verifyInput", "detect"):
        assert callable(getattr(seg, method))
    for method in ("predictSegment", "verifyInput", "predictWindow"):
        assert callable(getattr(pred, method))


def test_submodule_exports():
    assert segmentation.__all__ == [
        "SEGMENT_ALGORITHM_CONFIG", "SegmentAlgorithm",
        "SegmentationAlgorithm", "SegmentationAlgorithmFactory",
    ]
    assert prediction.__all__ == [
        "PREDICT_ALGORITHM_CONFIG", "PredictAlgorithm",
        "PredictionAlgorithm", "PredictionAlgorithmFactory",
    ]
    assert signal.__all__ == [
        "reconstructedSignal", "barometricAltitude", "displaySeries",
        "DisplaySeries", "RECONSTRUCT_CHOICES",
    ]


def test_exception_hierarchy():
    for name in _EXCEPTIONS:
        exc = getattr(pkg, name)
        assert issubclass(exc, pkg.PyramidElevatorDistError)
    assert issubclass(pkg.InputTypeError, TypeError)
    assert issubclass(pkg.FrameValidationError, ValueError)
    assert issubclass(pkg.InvalidSegmentError, ValueError)
    assert issubclass(pkg.MissingSensorError, ValueError)
    assert issubclass(pkg.InvalidTrapezoidParamsError, pkg.InvalidSegmentError)


def test_documented_import_paths():
    from pyramidElevatorDist.segmentation import (  # noqa: F401
        SEGMENT_ALGORITHM_CONFIG, SegmentationAlgorithmFactory,
    )
    from pyramidElevatorDist.segmentation.algorithms import (  # noqa: F401
        PressureFilterSegmenter, TemplateMatchSegmenter,
    )
    from pyramidElevatorDist.prediction import (  # noqa: F401
        PREDICT_ALGORITHM_CONFIG, PredictionAlgorithmFactory,
    )
    from pyramidElevatorDist.signal import (  # noqa: F401
        reconstructedSignal, displaySeries, barometricAltitude,
        RECONSTRUCT_CHOICES,
    )
    from pyramidElevatorDist.types import (  # noqa: F401
        SegmentorInput, SegmentorOutput, PredictionInput, PredictionOutput,
    )
    from pyramidElevatorDist.types.segmentation import (  # noqa: F401
        SegmentorInput, SegmentorOutput, TrapezoidFit, TrapezoidLobe,
        SegmentGraphData,
    )
    from pyramidElevatorDist.types.prediction import (  # noqa: F401
        PredictionInput, PredictionOutput, TrapezoidShape,
    )
    from pyramidElevatorDist.types.common import Direction  # noqa: F401
    from pyramidElevatorDist.types.session import (  # noqa: F401
        RidePrediction, RideSummary, SessionAnalysis,
    )
    from pyramidElevatorDist.session import (  # noqa: F401
        analyzeSession, predictInterval, summarizeRides, sessionOrigin,
    )
