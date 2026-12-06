"""Δh prediction algorithms.

Every algorithm subclasses :class:`PredictionAlgorithm` (``base.py``) and is
registered with :class:`PredictionAlgorithmFactory` (``factory.py``); the
imports below are what run the registrations. Build one from a run config
with ``PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(...))``.
"""
from .base import CalibrationSample, PredictionAlgorithm
from .configTypes import (
    PREDICT_ALGORITHM_CONFIG,
    BarometerHeightDiffConfig,
    PredictAlgorithm,
    TrapezoidAccelConfig,
    ZuptAccelConfig,
)
from .factory import PredictionAlgorithmFactory

# Registration order = PredictAlgorithm order.
from .barometer_only import (
    BarometerHeightDiffEstimator,
    predict_height_difference_from_barometer,
)
from .accelerometer_only.zupt_accel import ZuptAccelEstimator
from .accelerometer_only.trapezoid_accel import TrapezoidAccelEstimator

__all__ = [
    "CalibrationSample",
    "PredictionAlgorithm",
    "PredictionAlgorithmFactory",
    "PREDICT_ALGORITHM_CONFIG",
    "PredictAlgorithm",
    "BarometerHeightDiffConfig",
    "BarometerHeightDiffEstimator",
    "predict_height_difference_from_barometer",
    "ZuptAccelConfig",
    "ZuptAccelEstimator",
    "TrapezoidAccelConfig",
    "TrapezoidAccelEstimator",
]
