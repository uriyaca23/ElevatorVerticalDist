"""Production runs with the dbFetchProd fetch functions faked: synthetic GPS that stays,
walks ~1 km and stays again, and the synthetic ride session."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gps_stay", reason="the gps_stay detector isn't installed")

from pyramidElevatorDist import SegmentorInput  # noqa: E402
from pyramidElevatorApp.data.uiData import sessions, workspace  # noqa: E402
from pyramidElevatorApp.data.uiData import rides as ridesData  # noqa: E402
from pyramidElevatorApp.data.dbFetching import dbFetchProd  # noqa: E402
from pyramidElevatorApp.data.uiData.production import runs  # noqa: E402
from tests.package.conftest import T0_MS  # noqa: E402

HOME = (32.0853, 34.7818)


def _gps() -> pd.DataFrame:
    """10 min at HOME, 10 min walking ~1.1 km north-east, 10 min there (1 Hz)."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 1800)
    walk = np.clip((t - 600) / 600.0, 0.0, 1.0)
    lat = HOME[0] + 0.008 * walk + rng.normal(0, 2e-5, t.size)
    lon = HOME[1] + 0.008 * walk + rng.normal(0, 2e-5, t.size)
    return pd.DataFrame({"timestamp_ms": T0_MS - 300_000 + t * 1000,
                         "latitude": lat, "longitude": lon,
                         "accuracy": np.full(t.size, 8.0)})


@pytest.fixture
def fake_fetch(monkeypatch, session):
    asked = []

    def fetchGps(userId, startMs, endMs):
        return _gps()

    def fetchSensorData(userId, startMs, endMs):
        asked.append((startMs, endMs))
        clip = lambda f: f[(f.timestamp_ms >= startMs) & (f.timestamp_ms <= endMs)]
        return SegmentorInput(accelerometer=clip(session.accelerometer),
                              gyroscope=clip(session.gyroscope),
                              barometer=clip(session.barometer))
    monkeypatch.setattr(dbFetchProd, "fetchGps", fetchGps)
    monkeypatch.setattr(dbFetchProd, "fetchSensorData", fetchSensorData)
    return asked


def test_a_run_finds_the_entrances_and_analyses_each(fake_fetch, session):
    run = runs.createRun("user 1", T0_MS - 300_000, T0_MS + 1_500_000)
    assert run.error == "" and run.gps_fixes == 1800
    assert run.run_id.endswith("-user-1")
    assert len(run.entrances) >= 1
    first = run.entrances[0]
    assert first.direction == "stay_to_move"
    window = runs.ENTRANCE_WINDOW_MIN * 60_000
    assert (first.window_start_ms, first.window_end_ms) == (
        first.timestamp_ms - window, first.timestamp_ms + window)
    assert fake_fetch[0] == (first.window_start_ms, first.window_end_ms)
    assert first.rides == 1 and first.net_height_m is not None
    # the fake fetch has no magnetometer; the GPS covers the window
    assert first.missing == ["magnetometer"] and not first.fetch_failed
    assert not runs.hasNoSensorData(first)

    # Stored, listed and read back.
    assert [r.run_id for r in runs.listRuns()] == [run.run_id]
    assert runs.loadRun(run.run_id) == run
    assert len(runs.runGps(run.run_id)) == 1800
    s = runs.loadEntranceSession(run.run_id, 0)
    # the whole synthetic session lies inside the entrance's window
    assert s.accelerometer["timestamp_ms"].tolist() == \
        session.accelerometer["timestamp_ms"].tolist()
    assert s.gps["timestamp_ms"].between(first.window_start_ms, first.window_end_ms).all()

    # The entrance's analysis was stored where the analysis screen looks.
    target = sessions.entranceTarget(run.run_id, 0)
    assert workspace.exists(workspace.analysisKey(sessions.prefix(target), run.segmentor,
                                                  run.predictor))
    assert len(sessions.getAnalysis(target, run.segmentor, run.predictor).rides) == 1

    # And the UI shows them.
    pytest.importorskip("dash")
    from pyramidElevatorApp.ui import callbacks
    for path in (f"/production/{run.run_id}", f"/production/{run.run_id}/0"):
        page = str(callbacks.route(path))
        assert "There is no page" not in page and "nothing stored" not in page
    runPage = str(callbacks.route(f"/production/{run.run_id}"))
    for control in ("run-map", "entrances-grid", "only-rides", "open-entrance"):
        assert control in runPage
    assert "from centre" not in runPage and "stay min" not in runPage
    # the report is the entrance's, on its analysis screen
    assert "entrance-pdf" in str(callbacks.route(f"/production/{run.run_id}/0"))


def test_the_centre_keeps_only_nearby_entrances(fake_fetch):
    near = runs.createRun("u", T0_MS, T0_MS + 1, center=HOME)
    assert all(e.distance_from_center_m <= 1000 for e in near.entrances)
    assert near.entrances
    far = runs.createRun("u", T0_MS, T0_MS + 1, center=(0.0, 0.0))
    assert far.entrances == [] and "no house entrance" in far.error


def test_an_entrance_says_what_its_fetch_brought_nothing_of(fake_fetch, monkeypatch):
    empty = SegmentorInput()
    monkeypatch.setattr(dbFetchProd, "fetchSensorData", lambda *a: empty)
    (first, *_) = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000).entrances
    assert first.missing == list(runs.STREAMS) and runs.hasNoSensorData(first)
    assert not first.fetch_failed and first.rides == 0

    def broken(*a):
        raise TimeoutError("the production store timed out")
    monkeypatch.setattr(dbFetchProd, "fetchSensorData", broken)
    (first, *_) = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000).entrances
    assert first.fetch_failed and runs.hasNoSensorData(first)
    assert first.error == "fetching sensors: the production store timed out"

    # GPS that misses the entrance's window
    gps = runs.runGps(runs.listRuns()[0].run_id)
    entrance = first.model_copy(update={"window_start_ms": 0, "window_end_ms": 1})
    assert runs._fixesIn(gps, entrance) == 0 and runs._fixesIn(gps, first) > 0


def test_an_older_run_gets_what_its_entrances_missed_worked_out(fake_fetch):
    run = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000)
    key = f"{workspace.runPrefix(run.run_id)}/run.json"
    stored = workspace.readJson(key)
    for entrance in stored["entrances"]:       # as a run stored before these were kept
        del entrance["missing"], entrance["fetch_failed"]
    workspace.writeJson(key, stored)
    prefix = workspace.entrancePrefix(run.run_id, 0)
    workspace.delete(f"{prefix}/sensors/barometer.csv")

    loaded = runs.loadRun(run.run_id)
    assert loaded.entrances[0].missing == ["magnetometer", "barometer"]
    assert "missing" in workspace.readJson(key)["entrances"][0]       # and stored


def test_a_run_without_gps_is_stored_with_its_error(monkeypatch):
    monkeypatch.setattr(dbFetchProd, "fetchGps", lambda *a: pd.DataFrame(
        columns=["timestamp_ms", "latitude", "longitude"]))
    run = runs.createRun("u", 1, 2)
    assert run.error == "no GPS fixes in that time"
    assert runs.listRuns()[0].run_id == run.run_id


@pytest.mark.parametrize("args", [("", 1, 2), ("u", 2, 1), ("u", 1, 2, (91.0, 0.0))])
def test_bad_run_requests_raise(args):
    with pytest.raises(ValueError):
        runs.createRun(*args)


def test_run_ids_are_unique(fake_fetch, monkeypatch):
    monkeypatch.setattr(dbFetchProd, "fetchGps", lambda *a: pd.DataFrame(
        columns=["timestamp_ms", "latitude", "longitude"]))
    ids = {runs.createRun("u", 1, 2).run_id for _ in range(3)}
    assert len(ids) == 3


# --------------------------------------------------------------------------
# What is stored is used first
# --------------------------------------------------------------------------

WINDOW = ("u", T0_MS - 300_000, T0_MS + 1_500_000)


def _countGps(monkeypatch) -> list:
    asked, fetchGps = [], dbFetchProd.fetchGps
    monkeypatch.setattr(dbFetchProd, "fetchGps", lambda *a: asked.append(a) or fetchGps(*a))
    return asked


def _countAnalyses(monkeypatch) -> list:
    done, analyze = [], ridesData.analyze
    monkeypatch.setattr(ridesData, "analyze", lambda *a: done.append(a) or analyze(*a))
    return done


def test_the_same_request_opens_its_stored_run(fake_fetch, monkeypatch):
    gpsAsked, analysed = _countGps(monkeypatch), _countAnalyses(monkeypatch)
    run = runs.findOrCreateRun(*WINDOW)
    fetched, computed = list(fake_fetch), len(analysed)
    assert fetched and len(gpsAsked) == 1 and computed == len(run.entrances)
    target = sessions.entranceTarget(run.run_id, 0)
    sessions.deleteSegments(target, run.segmentor, run.predictor, ["found-0"])

    again = runs.findOrCreateRun(*WINDOW)
    assert again == runs.loadRun(run.run_id)
    assert fake_fetch == fetched and len(gpsAsked) == 1 and len(analysed) == computed
    assert [r.run_id for r in runs.listRuns()] == [run.run_id]
    assert sessions.currentRun(again).entrances[0].rides == 0      # with its edits
    # another centre is another request
    assert runs.findRun(*WINDOW, HOME) is None

    # "fetch and analyse again": a new run, all of it fetched and analysed
    fresh = runs.findOrCreateRun(*WINDOW, forceFetch=True)
    assert fresh.run_id != run.run_id and fresh.entrances[0].rides == 1
    assert fake_fetch == fetched + fetched and len(gpsAsked) == 2
    assert len(analysed) == 2 * computed
    assert runs.findOrCreateRun(*WINDOW).run_id == fresh.run_id    # the newest


def test_a_new_run_takes_what_earlier_runs_stored(fake_fetch, monkeypatch):
    gpsAsked, analysed = _countGps(monkeypatch), _countAnalyses(monkeypatch)
    first = runs.createRun(*WINDOW)
    fetched, computed = list(fake_fetch), len(analysed)

    near = runs.findOrCreateRun(*WINDOW, center=HOME)     # same window, another centre
    assert near.run_id != first.run_id and near.entrances
    assert fake_fetch == fetched and len(gpsAsked) == 1 and len(analysed) == computed
    byTime = {e.timestamp_ms: e for e in first.entrances}
    for entrance in near.entrances:
        old = byTime[entrance.timestamp_ms]
        assert (entrance.rides, entrance.net_height_m, entrance.missing) == \
            (old.rides, old.net_height_m, old.missing)
        a = runs.loadEntranceSession(first.run_id, old.index)
        b = runs.loadEntranceSession(near.run_id, entrance.index)
        pd.testing.assert_frame_equal(a.accelerometer, b.accelerometer)
        assert sessions.getAnalysis(sessions.entranceTarget(near.run_id, entrance.index),
                                    near.segmentor, near.predictor) == \
            sessions.getAnalysis(sessions.entranceTarget(first.run_id, old.index),
                                 first.segmentor, first.predictor)
    assert len(analysed) == computed


def test_a_window_inside_an_earlier_one_is_cut_from_it(fake_fetch, monkeypatch):
    gpsAsked = _countGps(monkeypatch)
    inside = ("u", T0_MS, T0_MS + 1_200_000)
    runs.createRun(*WINDOW)
    runs.createRun(*inside)
    assert len(gpsAsked) == 2        # the dummy answers a miss with all of its experiment

    monkeypatch.setattr(dbFetchProd, "sourceNote", lambda: "")      # the real source
    runs.createRun(*WINDOW)
    assert len(gpsAsked) == 3        # the dummy's runs aren't used for it
    run = runs.createRun(*inside)
    assert len(gpsAsked) == 3
    gps = runs.runGps(run.run_id)
    assert len(gps) == 1201 and gps["timestamp_ms"].between(*inside[1:]).all()


def test_a_run_is_opened_again_only_if_it_finished_well(fake_fetch):
    run = runs.createRun(*WINDOW)
    key = f"{workspace.runPrefix(run.run_id)}/run.json"
    stored = workspace.readJson(key)
    assert stored["finished"] is True

    workspace.writeJson(key, {**stored, "finished": False})        # died half-way
    assert runs.findRun(*WINDOW) is None
    failed = [{**e, "fetch_failed": True} for e in stored["entrances"]]
    workspace.writeJson(key, {**stored, "entrances": failed})
    assert runs.findRun(*WINDOW) is None
    older = {k: v for k, v in stored.items() if k != "finished"}  # stored before it was kept
    workspace.writeJson(key, older)
    assert runs.findRun(*WINDOW).run_id == run.run_id


def test_stay_track_keeps_the_best_fix_per_second():
    gps = pd.DataFrame({"timestamp_ms": [1_000_100, 1_000_900, 1_002_000],
                        "latitude": [1.0, 2.0, 3.0], "longitude": [1.0, 2.0, 3.0],
                        "accuracy": [50.0, 5.0, None]})
    track = runs.stayTrack(gps)
    assert track["lat"].tolist() == [2.0, 3.0]
    assert str(track["timestamp"].dt.tz) == "UTC"


def test_the_dummy_fetch_says_it_is_a_dummy():
    assert dbFetchProd.IS_DUMMY
    assert str(dbFetchProd.DUMMY_EXPERIMENT_ID) in dbFetchProd.sourceNote()


# --------------------------------------------------------------------------
# The entrance map, the counts as edited, the report
# --------------------------------------------------------------------------

def test_the_map_around_each_entrance_is_stored(fake_fetch):
    run = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000)
    key = f"{workspace.runPrefix(run.run_id)}/entranceMap.json"
    assert workspace.exists(key)
    contexts = runs.entranceContexts(run.run_id)
    assert sorted(contexts) == [e.index for e in run.entrances]
    left = contexts[0]                       # the first one leaves HOME
    assert not left.arriving and not left.unobserved and left.notes == []
    assert len(left.stay) > 300 and left.hull.isPolygon and left.hull.area_m2 > 0
    assert 0 < len(left.movement) <= left.movement_total
    assert left.entrance_fix.t_ms == run.entrances[0].timestamp_ms
    assert left.previous_fix.t_ms < left.entrance_fix.t_ms
    min_lon, min_lat, max_lon, max_lat = left.bounds()
    assert min_lat <= HOME[0] <= max_lat and min_lon <= HOME[1] <= max_lon
    # A run stored before the map was kept gets it worked out again, the same.
    workspace.delete(key)
    assert runs.entranceContexts(run.run_id) == contexts
    assert workspace.exists(key)


def test_the_run_map_has_the_stays_and_movements(fake_fetch):
    run = runs.createRun(*WINDOW)
    key = f"{workspace.runPrefix(run.run_id)}/timeline.json"
    assert workspace.exists(key)
    timeline = runs.runTimeline(run.run_id)
    assert len(timeline.stays) == 2 and len(timeline.movements) == 1
    walk = timeline.movements[0]
    assert walk.fixes > 300 and 2 <= len(walk.path) < walk.fixes
    assert walk.distance_m == pytest.approx(1_100, rel=0.25)    # ~1.1 km north-east
    assert len(timeline.places()) == 2
    assert runs.runTimeline(run.run_id) is timeline              # read once
    # a run stored before the timeline was kept gets it worked out again
    workspace.delete(key)
    again = runs.runTimeline(run.run_id)
    assert again == timeline and workspace.exists(key)
    # the entrances' stays keep all their fixes' count
    context = runs.entranceContexts(run.run_id)[0]
    assert context.stayFixes == context.stay_total >= len(context.stay) > 0


def test_an_entrance_keeps_its_window_of_the_gps(fake_fetch):
    run = runs.createRun(*WINDOW)
    first = run.entrances[0]
    prefix = workspace.entrancePrefix(run.run_id, 0)
    stored = workspace.readFrame(f"{prefix}/gps.csv")
    assert len(stored) and stored["timestamp_ms"].between(
        first.window_start_ms, first.window_end_ms).all()
    gps = runs.loadEntranceSession(run.run_id, 0).gps
    pd.testing.assert_frame_equal(gps, stored)
    # an older run, without it: cut out of the run's GPS, the same
    workspace.delete(f"{prefix}/gps.csv")
    sessions.clearCache()
    pd.testing.assert_frame_equal(runs.loadEntranceSession(run.run_id, 0).gps, gps,
                                  check_dtype=False)


def test_convex_hull_of_a_square():
    from pyramidElevatorApp.data.uiData.production.entranceMap import convexHull
    d = 0.001                                # ~111 m of latitude
    hull = convexHull([0, 0, d, d, d / 2], [0, d, 0, d, d / 2])
    assert hull.isPolygon and len(hull.lat) == 5          # 4 corners, closed
    assert hull.area_m2 == pytest.approx(111_195 * d * 111_195 * d, rel=0.01)
    assert not convexHull([1.0, 1.0], [2.0, 2.0]).isPolygon
    assert convexHull([], []).lat == []


def test_the_run_counts_follow_the_edits(fake_fetch):
    run = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000)
    assert sessions.currentRun(run).entrances[0].rides == 1
    target = sessions.entranceTarget(run.run_id, 0)
    sessions.deleteSegments(target, run.segmentor, run.predictor, ["found-0"])
    first = sessions.currentRun(run).entrances[0]
    assert (first.rides, first.accepted, first.net_height_m) == (0, 0, 0.0)
    assert runs.loadRun(run.run_id).entrances[0].rides == 1    # the stored run is as found


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf))


def test_the_entrance_report_follows_the_edits(fake_fetch):
    pytest.importorskip("reportlab")
    from pyramidElevatorApp.data.uiData.production import report
    run = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000)
    build = lambda: report.entranceReport(run.run_id, 0, segmentor=run.segmentor,
                                          predictor=run.predictor, tz="Asia/Jerusalem",
                                          reconstruct="Madgwick")
    pdf = build()
    assert pdf.startswith(b"%PDF")
    # the cover, the signal and the rides, a page per ride, how to read
    assert _pages(pdf) == 3 + 1
    target = sessions.entranceTarget(run.run_id, 0)
    sessions.deleteSegments(target, run.segmentor, run.predictor, ["found-0"])
    assert _pages(build()) == 3                     # the deleted ride is gone
    sessions.restoreFound(target, run.segmentor, run.predictor)
    (ride,) = sessions.segments(target, run.segmentor, run.predictor)
    sessions.saveManualRides(target, [sessions.predictManual(
        target, ride.start_ms + 60_000, ride.end_ms + 60_000, "up", rideId="m1")])
    assert _pages(build()) == 3 + 2                 # and a manual one is in
    assert report.reportFileName("2026 run/1", 3) == "elevator_2026_run_1_entrance_3.pdf"


def test_a_report_of_an_entrance_that_is_not_there(fake_fetch):
    pytest.importorskip("reportlab")
    from pyramidElevatorDist.exceptions import DataNotFoundError
    from pyramidElevatorApp.data.uiData.production import report
    run = runs.createRun("u", T0_MS - 300_000, T0_MS + 1_500_000)
    with pytest.raises(DataNotFoundError):
        report.entranceReport(run.run_id, 99, segmentor=run.segmentor,
                              predictor=run.predictor, tz="UTC")


def test_report_text_is_reordered_only_when_hebrew():
    pytest.importorskip("reportlab")
    from pyramidElevatorApp.data.uiData.production.report import _rtl
    assert _rtl("+7.20") == "+7.20" and _rtl("acc_template_match") == "acc_template_match"
    assert _rtl("כניסה") == "הסינכ"
    assert _rtl("<b>סיבה:</b> x") == "<b>:הביס</b> x"
