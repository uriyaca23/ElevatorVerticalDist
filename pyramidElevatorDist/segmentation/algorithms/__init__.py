"""Segmentation algorithms.

Every algorithm subclasses :class:`SegmentationAlgorithm` (``base.py``) and
is registered with :class:`SegmentationAlgorithmFactory` (``factory.py``);
the imports below are what run the registrations. Build one from a run
config with
``SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(...))``.
"""
from .base import SegmentationAlgorithm
from .configTypes import (
    SEGMENT_ALGORITHM_CONFIG,
    PressureFilterConfig,
    SegmentAlgorithm,
    TemplateMatchConfig,
)
from .factory import SegmentationAlgorithmFactory

# Registration order = SegmentAlgorithm order.
from .barometer_only import HeightSegmenter, PressureFilterSegmenter
from .accelerometer_only.template_match import TemplateMatchSegmenter

__all__ = [
    "SegmentationAlgorithm",
    "SegmentationAlgorithmFactory",
    "SEGMENT_ALGORITHM_CONFIG",
    "SegmentAlgorithm",
    "PressureFilterConfig",
    "PressureFilterSegmenter",
    "HeightSegmenter",
    "TemplateMatchConfig",
    "TemplateMatchSegmenter",
]
