"""Public surface sanity: every export resolves, versions and choices pin."""
from __future__ import annotations

import pyramidElevatorDist as P


def test_all_exports_resolve():
    for name in P.__all__:
        assert getattr(P, name) is not None, name
    assert P.__version__ == "0.4.0"


def test_reconstruct_choices():
    assert P.RECONSTRUCT_CHOICES[0] == "none"
    assert all(isinstance(c, str) for c in P.RECONSTRUCT_CHOICES)


def test_both_stages_are_built_through_their_factories():
    assert P.SegmentationAlgorithmFactory.names() == (
        "pressure_filter", "acc_template_match")
    assert P.PredictionAlgorithmFactory.names() == (
        "barometer_height_diff", "zupt_accel", "trapezoid_accel")
    assert isinstance(P.SegmentationAlgorithmFactory.from_config(
        P.SEGMENT_ALGORITHM_CONFIG(algorithm="acc_template_match")),
        P.SegmentationAlgorithm)
    assert isinstance(P.PredictionAlgorithmFactory.from_config(
        P.PREDICT_ALGORITHM_CONFIG(algorithm="trapezoid_accel")),
        P.PredictionAlgorithm)


def test_removed_names_are_gone():
    import importlib

    # The module-level entry points became methods of the built algorithms.
    for name in ("findSegments", "findSegmentParameters",
                 "findSegmentsDetailed", "predictByParameters",
                 "findSegmentsInData", "findSegmentInGivenInterval",
                 "predictSegment", "ALGORITHM_CHOICES", "Segmenter"):
        assert not hasattr(P, name), name
    for module in ("pyramidElevatorDist.predection",
                   "pyramidElevatorDist._orchestration",
                   "pyramidElevatorDist.segmentor",
                   "pyramidElevatorDist.segmentation.algorithms.segmenter",
                   "pyramidElevatorDist.prediction.algorithms.common"):
        try:
            importlib.import_module(module)
        except ModuleNotFoundError:
            continue
        raise AssertionError(f"{module} should no longer exist")
