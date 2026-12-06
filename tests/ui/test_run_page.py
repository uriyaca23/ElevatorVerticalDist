"""The run page: entrance pins, the entrance's layers on the map, the summary."""
from __future__ import annotations

from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext, Fix, Fixes, Hull
from pyramidElevatorApp.data.uiData.production.runs import DATA_STREAMS, Entrance, Run
from pyramidElevatorApp.ui import callbacks, layout, tables
from pyramidElevatorApp.ui.get_real_world_map import _pinLabels, get_real_world_map, pinId
from tests.package.conftest import T0_MS


def _entrance(index=0, rides=2, lat=32.0, lon=34.8, direction="move_to_stay"):
    return Entrance(index=index, timestamp_ms=T0_MS, direction=direction, lat=lat, lon=lon,
                    stay_duration_s=600.0, window_start_ms=T0_MS - 1, window_end_ms=T0_MS + 1,
                    rides=rides, accepted=rides, net_height_m=6.0 if rides else 0.0,
                    floors=2 if rides else 0)


def _context():
    return EntranceContext(
        index=0, arriving=True,
        stay=Fixes(lat=[32.0, 32.0001, 32.0001], lon=[34.8, 34.8, 34.8001],
                   t_ms=[T0_MS, T0_MS + 1000, T0_MS + 2000]),
        hull=Hull(lat=[32.0, 32.0001, 32.0001, 32.0], lon=[34.8, 34.8, 34.8001, 34.8],
                  area_m2=50.0),
        movement=Fixes(lat=[31.99, 31.995], lon=[34.79, 34.795],
                       t_ms=[T0_MS - 60_000, T0_MS - 1000]),
        movement_total=2, entrance_fix=Fix(lat=32.0, lon=34.8, t_ms=T0_MS),
        previous_fix=Fix(lat=31.995, lon=34.795, t_ms=T0_MS - 1000))


def test_a_click_picks_the_pin_or_the_nearest_one():
    pins = [{"id": "0", "lat": 32.0, "lon": 34.8}, {"id": "1", "lat": 32.01, "lon": 34.8}]
    assert pinId({"points": [{"customdata": "pin:1"}]}) == "1"
    near = {"points": [{"customdata": 7.0, "lat": 32.0002, "lon": 34.8}]}   # a GPS fix
    assert pinId(near, pins) == "0" and pinId(near) is None
    far = {"points": [{"lat": 32.005, "lon": 34.8}]}
    assert pinId(far, pins) is None and pinId(None, pins) is None


def test_pins_at_one_place_share_a_label():
    pins = [{"lat": 32.0, "lon": 34.8, "label": "#0"},
            {"lat": 32.01, "lon": 34.8, "label": "#1"},
            {"lat": 32.00005, "lon": 34.8, "label": "#2"}]
    assert _pinLabels(pins) == ["", "#1", "#0 / #2"]


def test_the_map_draws_the_picked_entrance():
    figure = get_real_world_map(None, markers=[callbacks._runMarker(_entrance(), True)],
                                entrance=_context(), uirevision="run:0")
    names = [t.name for t in figure.data]
    for name in ("stay hull", "stay fixes", "movement before", "entrance (switch)",
                 "entrances"):
        assert name in names
    assert figure.layout.uirevision == "run:0"
    assert 31.99 < figure.layout.map.center.lat < 32.0001
    only = get_real_world_map(None, entrance=_context(), entranceLayers=["entrance"])
    assert "stay hull" not in [t.name for t in only.data]


def test_markers_and_summary_say_how_many_rides():
    picked = callbacks._runMarker(_entrance(rides=2), True)
    none = callbacks._runMarker(_entrance(index=1, rides=0), False)
    assert picked["label"] == "#0 · 2 rides" and picked["color"] == "#d50000"
    assert none["label"] == "#1 · 0 rides" and none["color"] == "#9aa5b1"
    text = str(callbacks._entranceSummary(_entrance(), _context()))
    assert "#0 arrival" in text and "2 elevator ride(s)" in text and "+2 floors" in text
    assert "movement before: 2 of 2 fixes" in text
    assert "no elevator rides" in str(callbacks._entranceSummary(_entrance(rides=0), None))
    assert "Click an entrance" in str(callbacks._entranceSummary(None, None))


def test_data_tags_say_what_the_fetch_brought_nothing_of():
    full = _entrance(index=0).model_copy(update={"missing": []})
    partial = _entrance(index=1).model_copy(update={"missing": ["barometer", "gps"]})
    noAcc = _entrance(index=2).model_copy(update={"missing": ["accelerometer"]})
    empty = _entrance(index=3, rides=0).model_copy(update={"missing": list(DATA_STREAMS)})
    failed = _entrance(index=4, rides=0).model_copy(update={
        "missing": list(DATA_STREAMS), "fetch_failed": True,
        "error": "fetching sensors: timed out"})
    assert tables.dataTags(full) == []
    assert tables.dataTags(partial) == [("no barometer", "warn"), ("no GPS", "warn")]
    assert tables.dataTags(noAcc) == [("no accelerometer", "bad")]
    assert tables.dataTags(empty) == [("no sensor data", "bad"), ("no GPS", "warn")]
    assert tables.dataTags(failed) == [("fetch failed", "bad")]
    assert tables.dataTags(_entrance()) == []        # not worked out: nothing said

    rows = tables.entranceRows([full, partial, empty])
    assert [r["data"] for r in rows] == ["", "no barometer · no GPS",
                                         "no sensor data · no GPS"]
    assert [r["data_level"] for r in rows] == ["ok", "warn", "bad"]

    # the pin, the line under the map, the entrance screen
    pin = callbacks._runMarker(empty, False)
    assert pin["label"] == "#3 · no data" and "no sensor data" in pin["hover"]
    assert callbacks._runMarker(full, False)["label"] == "#0 · 2 rides"
    assert "no sensor data" in str(callbacks._entranceSummary(empty, None))
    screen = str(layout.analysisPage({"kind": "production", "run": "r", "entrance": 3},
                                     [], "info", "production",
                                     dataTags=tables.dataTags(empty)))
    assert "no sensor data" in screen and "data-tag bad" in screen

    # the runs list and the run page
    run = Run(run_id="r", user_id="u", start_ms=1, end_ms=2, created_ms=3,
              segmentor="s", predictor="p", gps_fixes=10,
              entrances=[full, partial, empty, failed])
    row = tables.runRows([run])[0]
    assert (row["data"], row["data_level"]) == ("2 without data · 1 partial", "bad")
    noGps = run.model_copy(update={"gps_fixes": 0, "entrances": []})
    assert tables.runRows([noGps])[0]["data"] == "no GPS"
    clean = run.model_copy(update={"entrances": [full]})
    assert (tables.runRows([clean])[0]["data"], tables.runRows([clean])[0]["data_level"]) \
        == ("", "ok")
    page = str(layout.runPage(run, tables.entranceRows(run.entrances)))
    assert "2 of 4 entrance(s) came back without sensor data" in page
