"""pyramidElevatorApp.data.uiData.rides: the library's session API in epoch ms."""
from __future__ import annotations

import pandas as pd
import pytest

from pyramidElevatorDist import RidePrediction
from pyramidElevatorApp.data.uiData import gt, rides, sessions
from pyramidElevatorApp.data.dbFetching import SensorData
from tests.package.conftest import T0_MS, make_prs, make_ride_acc

from .conftest import RIDE_END_MS, RIDE_START_MS


def test_analyze_places_the_rides_in_epoch_ms(session):
    result = rides.analyze(session)
    assert result.error == ""
    (ride,) = result.rides
    assert isinstance(ride, RidePrediction)
    assert (ride.id, ride.source, ride.direction) == ("found-0", "found", "up")
    assert ride.start_ms == T0_MS + 1000 * ride.start_time
    assert RIDE_START_MS - 2000 < ride.start_ms < T0_MS + 20_000
    assert T0_MS + 32_000 < ride.end_ms < RIDE_END_MS + 2000
    assert ride.predictor == rides.DEFAULT_PREDICTOR and ride.height_m is not None


def test_analyze_without_data_says_why():
    assert rides.analyze(SensorData()).error
    result = rides.analyze(SensorData(barometer=make_prs()))
    assert result.rides == [] and result.error.startswith("acc_template_match")


def test_analysis_round_trips_through_json(session):
    result = rides.analyze(session)
    assert rides.Analysis.model_validate(result.model_dump()) == result


def test_predict_manual_keeps_the_marked_times(session):
    ride = rides.predictManual(session, RIDE_START_MS, RIDE_END_MS, rideId="m1")
    assert (ride.id, ride.source) == ("m1", "manual")
    assert (ride.start_ms, ride.end_ms) == (RIDE_START_MS, RIDE_END_MS)
    assert ride.direction == "up" and ride.direction_source == "barometer"
    given = rides.predictManual(session, RIDE_START_MS, RIDE_END_MS, "down")
    assert given.direction_source == "given"


@pytest.mark.parametrize("start,end,direction,message", [
    (RIDE_END_MS, RIDE_START_MS, "up", "start < end"),
    (RIDE_START_MS, RIDE_END_MS, "sideways", "auto, up or down"),
])
def test_predict_manual_rejects_bad_input(session, start, end, direction, message):
    with pytest.raises(ValueError, match=message):
        rides.predictManual(session, start, end, direction)


def test_predict_manual_says_when_the_direction_is_unknown():
    with pytest.raises(ValueError, match="pick up or down"):
        rides.predictManual(SensorData(barometer=make_prs(dh_m=0.0)),
                            RIDE_START_MS, RIDE_END_MS)
    with pytest.raises(ValueError, match="no accelerometer or barometer"):
        rides.predictManual(SensorData(), RIDE_START_MS, RIDE_END_MS)


def test_gt_ride_takes_the_barometer_height(session):
    ride = rides.gtRide(session, RIDE_START_MS, RIDE_END_MS)
    assert ride.predictor == rides.SUGGESTION_PREDICTOR
    assert ride.height_m == pytest.approx(3.0, abs=0.5)
    no_baro = SensorData(accelerometer=session.accelerometer)
    assert rides.gtRide(no_baro, RIDE_START_MS, RIDE_END_MS).predictor == \
        rides.DEFAULT_PREDICTOR


def test_barometer_rides(session):
    (found,) = rides.barometerRides(session)
    assert (found.source, found.direction) == ("suggestion", "up")
    assert found.height_m == pytest.approx(3.0, abs=0.5)
    assert rides.barometerRides(SensorData(accelerometer=make_ride_acc())) == []


def test_gt_suggestions_skip_rides_the_gt_covers(session, monkeypatch):
    monkeypatch.setattr(sessions, "loadSession", lambda target: session)
    target = sessions.experimentTarget(1)
    (suggestion,) = sessions.gtSuggestions(target, None)
    covered = pd.DataFrame({"start_ms": [suggestion.start_ms + 1000],
                            "end_ms": [suggestion.end_ms - 1000]})
    assert sessions.gtSuggestions(target, covered) == []
    elsewhere = pd.DataFrame({"start_ms": [T0_MS + 50_000], "end_ms": [T0_MS + 55_000]})
    assert len(sessions.gtSuggestions(target, elsewhere)) == 1


def test_stored_analyses_and_manual_rides(session, monkeypatch):
    calls = []
    monkeypatch.setattr(sessions, "loadSession", lambda target: calls.append(1) or session)
    target = sessions.experimentTarget(1)
    first = sessions.getAnalysis(target, rides.DEFAULT_SEGMENTOR, rides.DEFAULT_PREDICTOR)
    again = sessions.getAnalysis(target, rides.DEFAULT_SEGMENTOR, rides.DEFAULT_PREDICTOR)
    assert again == first and len(calls) == 1          # the second one was stored
    manual = sessions.predictManual(target, RIDE_START_MS, RIDE_END_MS)
    sessions.saveManualRides(target, [manual])
    assert sessions.manualRides(target) == [manual]


def test_summary_is_the_library_summary(session):
    found = rides.analyze(session).rides
    manual = rides.predictManual(session, RIDE_START_MS, RIDE_END_MS)
    totals = rides.summary(found + [manual])
    assert totals.rides == 2 and totals.floor_height_m == 3.0


def test_overlapping_gt_picks_the_largest_overlap():
    frame = pd.DataFrame({"start_ms": [0, 10, 100], "end_ms": [12, 30, 200],
                          "height_diff_m": [1.0, 2.0, 3.0]})

    class R:
        start_ms, end_ms = 8, 25
    assert gt.overlappingGt(R, frame)["height_diff_m"] == 2.0
    R.start_ms, R.end_ms = 50, 60
    assert gt.overlappingGt(R, frame) is None
    assert gt.notInGt([R], frame) == [R]


def test_ride_detail_has_both_fits(session):
    detail = rides.rideDetail(session, RIDE_START_MS, RIDE_END_MS, "up")
    assert detail.fit_note == "" and detail.template_note == ""
    first, second = detail.lobes
    assert first.t_ms == pytest.approx(T0_MS + 20_000, abs=500)
    assert second.t_ms == pytest.approx(T0_MS + 32_000, abs=500)
    assert first.a_peak > 0 > second.a_peak and detail.joint_r2 > 0.8
    pos, neg = detail.heatmaps
    assert pos.shape == neg.shape == (len(detail.grid_w_s), len(detail.grid_f))
    # the correlation is cut to the ride plus DETAIL_PAD_S each side
    pad = rides.DETAIL_PAD_S * 1000
    assert RIDE_START_MS - pad - 100 <= detail.correlation_ms[0]
    assert detail.correlation_ms[-1] <= RIDE_END_MS + pad + 100
    assert len(detail.correlation_ms) == len(detail.best_pos_r2) == len(detail.best_neg_r2)
    # the trapezoid fit: epoch-ms samples inside the ride, the same Δh as predictManual
    assert len(detail.template_ms) == len(detail.a_smooth) == len(detail.a_template)
    assert RIDE_START_MS <= detail.template_ms[0] < detail.template_ms[-1] <= RIDE_END_MS
    assert {"t_c1_ms", "t_c2_ms"} <= set(detail.template_params)
    manual = rides.predictManual(session, RIDE_START_MS, RIDE_END_MS, "up")
    assert detail.height_m == pytest.approx(manual.height_m)
    assert detail.accepted == manual.accepted


def test_ride_detail_without_an_accelerometer_says_so():
    detail = rides.rideDetail(SensorData(barometer=make_prs()), RIDE_START_MS,
                              RIDE_END_MS, "up")
    assert detail.lobes is None and detail.template_ms is None
    assert "no accelerometer" in detail.fit_note
    with pytest.raises(ValueError, match="no accelerometer or barometer"):
        rides.rideDetail(SensorData(), RIDE_START_MS, RIDE_END_MS, "up")
