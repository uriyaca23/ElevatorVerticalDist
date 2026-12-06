"""Evaluation metrics for ride segmentation (see ``METRICS.md``).

Stage-agnostic scoring of predicted ride intervals against ground truth;
kept out of ``segmentation/`` so evaluators and tuners import it without
pulling in any detector.
"""
from .metrics import (
    SegmentationMetrics, DetectionResult, iou, ci_center,
    IntervalPredictionMetrics,
)

__all__ = [
    "SegmentationMetrics", "DetectionResult", "iou", "ci_center",
    "IntervalPredictionMetrics",
]
