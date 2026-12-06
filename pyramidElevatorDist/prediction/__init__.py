"""Prediction stage: the signed Δh of one elevator ride.

Build a predictor from its config and call it::

    from pyramidElevatorDist import (
        PREDICT_ALGORITHM_CONFIG, PredictionAlgorithmFactory, PredictionInput,
    )

    predictor = PredictionAlgorithmFactory.from_config(
        PREDICT_ALGORITHM_CONFIG(algorithm="trapezoid_accel"))
    out = predictor.predictSegment(PredictionInput(
        accelerometer=acc, start_time=12.0, end_time=20.5, direction="up"))
    out.height_m, out.ci_m, out.accepted

Each algorithm loads its own ``hyperparameters.yaml``; ``overrides`` on the
config replaces individual values for one run. The algorithms live in
:mod:`.algorithms`.
"""
from .algorithms import (
    PREDICT_ALGORITHM_CONFIG,
    PredictAlgorithm,
    PredictionAlgorithm,
    PredictionAlgorithmFactory,
)

__all__ = [
    "PREDICT_ALGORITHM_CONFIG",
    "PredictAlgorithm",
    "PredictionAlgorithm",
    "PredictionAlgorithmFactory",
]
