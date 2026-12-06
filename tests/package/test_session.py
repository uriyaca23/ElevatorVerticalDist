"""The session-level API (pyramidElevatorDist.session) on synthetic rides."""
from __future__ import annotations

import pytest

import pyramidElevatorDist as P

from .conftest import (
    T0_MS,
    make_gyro,
    make_prs,
    make_ride_acc,
    predictor,
    segmentor,
)

# The synthetic ride's lobes are centred at 20 s and 32 s.
RIDE = (18.0, 34.0)


@pytest.fixture(scope="module")
def session():
    return {"accelerometer": make_ride_acc(), "gyroscope": make_gyro(),
            "barometer": make_prs(dh_m=3.0)}


@pytest.fixture(scope="module")
def algorithms():
    return segmentor(), predictor()


def test_session_origin():
    assert P.sessionOrigin({"accelerometer": make_ride_acc()}) == T0_MS
    assert P.sessionOrigin({"barometer": make_prs()}) == T0_MS
    with pytest.raises(P.MissingSensorError):
        P.sessionOrigin({})


def test_analyze_session(session, algorithms):
    result = P.analyzeSession(session, *algorithms)
    assert isinstance(result, P.SessionAnalysis)
    assert (result.segmentor, result.predictor) == ("acc_template_match", "trapezoid_accel")
    assert result.origin_ms == T0_MS
    (ride,) = result.rides
    assert ride.direction == "up" and ride.direction_source == "segmentor"
    assert 16.0 < ride.start_time < 20.0 and 32.0 < ride.end_time < 36.0
    assert ride.predictor == "trapezoid_accel" and ride.height_m is not None
    assert result.summary.rides == 1
    assert result.summary == P.summarizeRides(result.rides)


def test_analyze_session_matches_the_stage_methods(session, algorithms):
    """analyzeSession = findSegmentsInData + predictSegment per ride."""
    seg, pred = algorithms
    (found,) = seg.findSegmentsInData(session)
    out = pred.predictSegment(P.PredictionInput(
        accelerometer=session["accelerometer"], gyroscope=session["gyroscope"],
        barometer=session["barometer"], start_time=found.start_time,
        end_time=found.end_time, direction=found.direction))
    (ride,) = P.analyzeSession(session, seg, pred).rides
    assert (ride.start_time, ride.end_time) == (found.start_time, found.end_time)
    assert ride.height_m == out.height_m and ride.ci_m == out.ci_m
    assert ride.accepted == out.accepted


def test_analyze_session_needs_built_algorithms(session):
    with pytest.raises(P.InputTypeError, match="SegmentationAlgorithmFactory"):
        P.analyzeSession(session, "acc_template_match", predictor())
    with pytest.raises(P.InputTypeError, match="PredictionAlgorithmFactory"):
        P.analyzeSession(session, segmentor(), "trapezoid_accel")


def test_analyze_session_without_the_needed_stream_raises(algorithms):
    with pytest.raises(P.MissingSensorError):
        P.analyzeSession({"barometer": make_prs()}, *algorithms)


def test_a_failing_prediction_is_a_rejected_ride(session):
    """The barometer predictor on a session without a barometer."""
    result = P.analyzeSession({"accelerometer": session["accelerometer"]},
                              segmentor(), predictor("barometer_height_diff"))
    (ride,) = result.rides
    assert ride.accepted is False and ride.height_m is None
    assert "MissingSensorError" in ride.reject_reason
    assert result.summary.accepted == 0


def test_predict_interval_direction_from_the_barometer(session):
    ride = P.predictInterval(session, *RIDE, predictor())
    assert ride.direction == "up" and ride.direction_source == "barometer"
    assert (ride.start_time, ride.end_time) == RIDE
    # the barometer decides even against the accelerometer's pulses
    down = dict(session, barometer=make_prs(dh_m=-3.0))
    assert P.predictInterval(down, *RIDE, predictor()).direction == "down"


def test_predict_interval_direction_from_the_fit(session):
    no_baro = {"accelerometer": session["accelerometer"]}
    ride = P.predictInterval(no_baro, *RIDE, predictor())
    assert ride.direction == "up" and ride.direction_source == "interval_fit"
    flat = dict(session, barometer=make_prs(dh_m=0.0))   # no clear climb
    assert P.predictInterval(flat, *RIDE, predictor()).direction_source == "interval_fit"


def test_predict_interval_given_direction(session):
    ride = P.predictInterval(session, *RIDE, predictor(), "down")
    assert ride.direction == "down" and ride.direction_source == "given"


def test_predict_interval_rejects_bad_input(session):
    with pytest.raises(P.InvalidSegmentError):
        P.predictInterval(session, 30.0, 20.0, predictor())
    with pytest.raises(P.InvalidSegmentError):
        P.predictInterval(session, *RIDE, predictor(), "sideways")
    with pytest.raises(P.InvalidSegmentError, match="direction='up' or 'down'"):
        P.predictInterval({"barometer": make_prs(dh_m=0.0)}, *RIDE,
                          predictor("barometer_height_diff"))


def _ride(height, accepted=True):
    return P.RidePrediction(start_time=0.0, end_time=1.0, direction="up",
                            predictor="p", height_m=height, accepted=accepted)


def test_summarize_rides():
    s = P.summarizeRides([_ride(3.1), _ride(6.0), _ride(-100.0, accepted=False),
                          _ride(None)])
    assert (s.rides, s.accepted, s.floors) == (4, 2, 3)
    assert s.net_height_m == pytest.approx(9.1) and s.floor_height_m == P.FLOOR_HEIGHT_M
    assert P.summarizeRides([_ride(-7.0)], floor_height_m=3.5).floors == -2
    assert P.summarizeRides([]).net_height_m == 0.0


@pytest.mark.parametrize("bad, error", [
    ([{"height_m": 1.0}], P.InputTypeError),
])
def test_summarize_rides_takes_ride_predictions(bad, error):
    with pytest.raises(error):
        P.summarizeRides(bad)


@pytest.mark.parametrize("height", [0, -3.0, float("nan"), "3"])
def test_summarize_rides_floor_height(height):
    with pytest.raises(P.ConfigurationError):
        P.summarizeRides([], floor_height_m=height)


def test_ride_prediction_needs_an_interval():
    with pytest.raises(ValueError):
        P.RidePrediction(start_time=5.0, end_time=5.0, direction="up", predictor="p")
