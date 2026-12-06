"""Exception hierarchy + message actionability."""
from __future__ import annotations

import pytest

import pyramidElevatorDist as P

from .conftest import make_ride_acc, predictor, segmentor

_ALL_EXCEPTIONS = [
    P.InputTypeError, P.FrameValidationError, P.MissingColumnsError,
    P.EmptyInputError, P.BadDtypeError, P.NaNValuesError,
    P.NonMonotonicTimestampsError, P.InvalidSegmentError,
    P.InvalidTrapezoidParamsError, P.MissingSensorError,
    P.UnknownAlgorithmError, P.UnknownReconstructError, P.CalibrationFileError,
    P.ConfigurationError, P.InternalContractError, P.DataNotFoundError,
]


def test_hierarchy():
    for exc in _ALL_EXCEPTIONS:
        assert issubclass(exc, P.PyramidElevatorDistError)
    # Frame errors keep working with legacy `except ValueError` handlers.
    for exc in (P.FrameValidationError, P.MissingColumnsError,
                P.EmptyInputError, P.BadDtypeError, P.NaNValuesError,
                P.NonMonotonicTimestampsError, P.InvalidSegmentError,
                P.InvalidTrapezoidParamsError, P.MissingSensorError,
                P.UnknownAlgorithmError, P.UnknownReconstructError):
        assert issubclass(exc, ValueError)
    assert issubclass(P.InputTypeError, TypeError)


def test_messages_are_actionable():
    """Each triggered error names the entry point, the parameter, and a
    remediation."""
    acc = make_ride_acc()

    with pytest.raises(P.MissingColumnsError) as ei:
        segmentor().findSegmentsInData({"accelerometer": acc.drop(columns=["x"])})
    msg = str(ei.value)
    assert "findSegmentsInData" in msg and "'accelerometer'" in msg
    assert "expected" in msg

    with pytest.raises(P.InvalidSegmentError) as ei:
        predictor().predictSegment({"accelerometer": acc, "start_time": 5.0,
                                    "end_time": 1.0, "direction": "up"})
    msg = str(ei.value)
    assert "predictSegment" in msg and "'data'" in msg
    assert "end_time > start_time" in msg

    with pytest.raises(P.MissingSensorError) as ei:
        predictor("barometer_height_diff").predictSegment(
            {"accelerometer": acc, "start_time": 1.0, "end_time": 5.0,
             "direction": "up"})
    msg = str(ei.value)
    assert "predictSegment" in msg and "'barometer'" in msg

    with pytest.raises(P.UnknownReconstructError) as ei:
        P.reconstructedSignal(acc, reconstruct="frobnicate")
    msg = str(ei.value)
    assert "reconstructedSignal" in msg and "'frobnicate'" in msg
    assert "none" in msg  # lists the valid choices

    one_exception_family = P.PyramidElevatorDistError
    with pytest.raises(one_exception_family):
        segmentor().findSegmentsInData("not a mapping")
    with pytest.raises(one_exception_family):
        segmentor().findSegmentsInData({"accelerometer": "not a frame"})
