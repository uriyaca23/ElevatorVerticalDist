"""The run page: entrance pins, the entrance's layers on the map, the summary."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext, Fix, Fixes, Hull
from pyramidElevatorApp.data.uiData.production.runs import DATA_STREAMS, Entrance, Run
from pyramidElevatorApp.ui import callbacks, layout, tables
from pyramidElevatorApp.ui.mapLayers import _pinLabels, gpsMap, pinId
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
    home = [{"lat": 32.0, "lon": 34.8, "label": f"#{i}"} for i in range(40)]
    assert _pinLabels(home) == [""] * 39 + ["40 entrances here"]


def test_the_map_draws_the_picked_entrance():
    figure = gpsMap(None, markers=[callbacks._runMarker(_entrance(), True)],
                                entrance=_context(), uirevision="run:0")
    names = [t.name for t in figure.data]
    for name in ("stay hull", "stay fixes", "movement before", "entrance (switch)",
                 "entrances"):
        assert name in names
    assert figure.layout.uirevision == "run:0"
    assert 31.99 < figure.layout.map.center.lat < 32.0001
    only = gpsMap(None, entrance=_context(), entranceLayers=["entrance"])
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


# --------------------------------------------------------------------------
# A long run on the map: stays and movements, never too many points
# --------------------------------------------------------------------------

def _timeline():
    from pyramidElevatorApp.data.uiData.production.timeline import Movement, Stay, Timeline
    day = 86_400_000
    stays = [Stay(start_ms=T0_MS + d * day, end_ms=T0_MS + d * day + 9 * 3_600_000,
                  lat=32.0 + (d % 2) * 0.02, lon=34.8, radius_m=40.0, fixes=32_400)
             for d in range(60)]                                   # two places, 60 stays
    n = 400
    moves = [Movement(start_ms=T0_MS + d * day, end_ms=T0_MS + d * day + 1_800_000,
                      fixes=1800, distance_m=2_200.0,
                      path=Fixes(lat=list(np.linspace(32.0, 32.02, n)), lon=[34.8] * n,
                                 t_ms=list(T0_MS + d * day + np.arange(n) * 4500)))
             for d in range(60)]
    return Timeline(stays=stays, movements=moves)


def test_a_run_is_drawn_as_its_places_and_movements():
    figure = gpsMap(None, timeline=_timeline(), maxPoints=4000,
                                markers=[callbacks._runMarker(_entrance(), False)])
    byName = {t.name: t for t in figure.data}
    places = byName["places stayed at (size: time there)"]
    assert len(places.lat) == 2 and "30 stays" in places.hovertext[0]
    assert places.text[0] == "11.2 days"                   # 30 × 9 h, on the circle
    path = byName["movements"]
    points = byName["movement times"]
    assert len(points.lat) <= 4000 and len(path.lat) == len(points.lat) + 59
    assert "movement" in points.hovertext[0] and "2.2 km" in points.hovertext[0]
    assert "entrances" in byName and figure.layout.showlegend
    assert not figure.layout.annotations                    # it has something to show
    assert 32.0 < figure.layout.map.center.lat < 32.02
    # the time colour bar names dates over two months
    assert "/" in figure.data[2].marker.colorbar.ticktext[0]


def test_a_long_track_is_thinned_to_the_budget():
    n = 200_000
    gps = pd.DataFrame({"timestamp_ms": T0_MS + np.arange(n) * 1000,
                        "latitude": 32.0 + np.arange(n) * 1e-7, "longitude": 34.8,
                        "accuracy": 5.0})
    figure = gpsMap(gps, maxPoints=3000)
    coloured = next(t for t in figure.data if t.name == "GPS (colour = time)")
    assert len(coloured.lat) == 3000
    assert coloured.marker.color[0] == T0_MS and coloured.marker.color[-1] == T0_MS + (n - 1) * 1000
    focused = gpsMap(gps, focus=(T0_MS, T0_MS + 60_000_000), maxPoints=3000)
    assert all(len(t.lat) <= 3000 for t in focused.data)


def test_a_picked_entrance_is_drawn_alone():
    context = _context()
    many = 20_000
    context = context.model_copy(update={"stay": Fixes(
        lat=[32.0] * many, lon=[34.8] * many, t_ms=list(range(T0_MS, T0_MS + many))),
        "stay_total": 50_000})
    gps = pd.DataFrame({"timestamp_ms": [T0_MS], "latitude": [40.0], "longitude": [30.0]})
    figure = gpsMap(gps, entrance=context, maxPoints=1000)
    names = [t.name for t in figure.data]
    assert "other fixes" not in names and "GPS (colour = time)" not in names
    stay = next(t for t in figure.data if t.name == "stay fixes")
    hull = next(t for t in figure.data if t.name == "stay hull")
    assert len(stay.lat) == 1000 and "50,000 fixes" in hull.hovertext
    assert not figure.layout.annotations and not figure.layout.showlegend


def test_the_summary_without_a_pick_tells_the_run():
    text = str(callbacks._entranceSummary(None, None, _timeline()))
    assert "60 stays at 2 places" in text and "60 movements, 132.0 km" in text
    assert "Click an entrance" in text


# --------------------------------------------------------------------------
# The map itself (get_real_world_map.py) and drawing on it (mapDrawing.py)
# --------------------------------------------------------------------------

def test_the_map_source_draws_points_and_lines_and_reads_clicks():
    from pyramidElevatorApp.ui import mapDrawing as draw
    from pyramidElevatorApp.ui.get_real_world_map import get_real_world_map
    figure = get_real_world_map((34.8, 32.0, 34.81, 32.01), message="nothing here",
                                legend=True, uirevision="r")
    assert 32.0 < figure.layout.map.center.lat < 32.01 and figure.layout.showlegend
    assert figure.layout.annotations[0].text == "nothing here"
    draw.addPoints(figure, [32.0, 32.01], [34.8, 34.81], name="dots", color=[1, 2],
                   colorscale=[[0, "#000"], [1, "#fff"]],
                   colorbar={"title": "t", "values": [1, 2], "labels": ["a", "b"]},
                   labels=["one", ""], hover=["h1", "h2"], ids=["pin:3", None])
    draw.addLines(figure, [([32.0, 32.01], [34.8, 34.8]), ([32.0], [34.81])],
                  name="paths", fill="rgba(0,0,0,0.1)", hover="a path")
    dots, paths = figure.data[1], figure.data[2]
    assert dots.text == ("one", "") and dots.marker.colorbar.ticktext == ("a", "b")
    assert paths.lat == (32.0, 32.01, None, 32.0) and paths.hovertext == "a path"
    assert get_real_world_map().layout.map.center.lat == 32.08   # nothing: Tel Aviv
    click = {"points": [{"lat": 32.0, "lon": 34.8, "customdata": "pin:3"}]}
    assert draw.clickedPoints(click) == [{"lat": 32.0, "lon": 34.8, "id": "pin:3"}]
    assert draw.clickedPoints(None) == []


def test_what_the_map_shows_goes_only_through_the_map_source():
    """Another map source means rewriting get_real_world_map.py (and, for
    another library, mapDrawing.py) alone."""
    import inspect
    from pyramidElevatorApp.ui import get_real_world_map as source
    from pyramidElevatorApp.ui import mapLayers
    text = inspect.getsource(mapLayers)
    assert "import plotly" not in text and "Scattermap" not in text
    public = [name for name, obj in inspect.getmembers(source, inspect.isfunction)
              if obj.__module__ == source.__name__ and not name.startswith("_")]
    assert public == ["get_real_world_map"]
