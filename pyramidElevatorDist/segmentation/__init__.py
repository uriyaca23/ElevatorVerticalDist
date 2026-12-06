"""Segmentation stage: slice a sensor session into elevator rides.

Build a segmentor from its config and call it::

    from pyramidElevatorDist import (
        SEGMENT_ALGORITHM_CONFIG, SegmentationAlgorithmFactory,
    )

    segmentor = SegmentationAlgorithmFactory.from_config(
        SEGMENT_ALGORITHM_CONFIG(algorithm="acc_template_match"))
    rides = segmentor.findSegmentsInData({"accelerometer": acc})
    ride = segmentor.findSegmentInGivenInterval(
        {"accelerometer": acc}, 12.0, 20.5)

The algorithms live in :mod:`.algorithms`.
"""
from .algorithms import (
    SEGMENT_ALGORITHM_CONFIG,
    SegmentAlgorithm,
    SegmentationAlgorithm,
    SegmentationAlgorithmFactory,
)

__all__ = [
    "SEGMENT_ALGORITHM_CONFIG",
    "SegmentAlgorithm",
    "SegmentationAlgorithm",
    "SegmentationAlgorithmFactory",
]
