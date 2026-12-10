"""The settings the research evaluators run the algorithms with.

Each algorithm's ``hyperparameters.yaml`` holds the *deployed* settings: the
template-match segmentor and the trapezoid predictor score the
rotation-invariant ``|a| − g`` residual, and the accelerometer algorithms
resample their input to 50 Hz. The evaluation harnesses — and every number
in the reports — use the gravity-projected ``a_vert`` at the phone's native
sample rate instead, so they build their configs with
:func:`research_overrides`.
"""
from __future__ import annotations

from typing import Any

from pyramidElevatorDist.prediction.algorithms import (
    PredictAlgorithm,
    PredictionAlgorithmFactory,
)
from pyramidElevatorDist.segmentation.algorithms import (
    SegmentAlgorithm,
    SegmentationAlgorithmFactory,
)

__all__ = ["RESEARCH_OVERRIDES", "evaluation_overrides", "research_overrides"]

#: a_vert at the native sample rate.
RESEARCH_OVERRIDES: dict[str, Any] = {"input_signal": "a_vert", "resample_hz": None}


def research_overrides(algorithm: SegmentAlgorithm | PredictAlgorithm,
                       **extra: Any) -> dict[str, Any]:
    """The ``overrides`` for running ``algorithm`` in the research setup.

    :data:`RESEARCH_OVERRIDES`, then ``extra`` (e.g. ``reconstruct="Mahony"``
    or an explicit ``input_signal``), each kept only where the algorithm's
    config has that field — so the same call works for the barometer
    algorithms, which have none of them.
    """
    factory = (SegmentationAlgorithmFactory
               if isinstance(algorithm, SegmentAlgorithm)
               else PredictionAlgorithmFactory)
    fields = factory.get(algorithm).CONFIG_MODEL.model_fields
    merged = {**RESEARCH_OVERRIDES, **extra}
    return {k: v for k, v in merged.items() if k in fields}


def evaluation_overrides(algorithm: SegmentAlgorithm | PredictAlgorithm,
                         deployed: bool = False,
                         **extra: Any) -> dict[str, Any]:
    """The ``overrides`` an evaluation run builds ``algorithm`` with.

    :func:`research_overrides` by default. With ``deployed`` the algorithm
    runs as its ``hyperparameters.yaml`` sets it: only ``extra`` is applied
    (where the config has that field), and ``reconstruct="none"`` — the
    harnesses' default — is dropped so it never replaces the YAML's method.
    """
    if not deployed:
        return research_overrides(algorithm, **extra)
    factory = (SegmentationAlgorithmFactory
               if isinstance(algorithm, SegmentAlgorithm)
               else PredictionAlgorithmFactory)
    fields = factory.get(algorithm).CONFIG_MODEL.model_fields
    return {k: v for k, v in extra.items()
            if k in fields and not (k == "reconstruct" and v == "none")}
