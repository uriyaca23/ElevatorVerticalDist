"""The map, the sensor figure, and the Dash app's pages and helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyramidElevatorApp.data.uiData import rides, sessions
from pyramidElevatorApp.ui import callbacks, figures, layout
from pyramidElevatorApp.ui.app import create_app
from pyramidElevatorApp.data.uiData.rides import RideDetail, rideDetail
from pyramidElevatorApp.ui.figures import (
    BAND_LABELS, BAND_STYLES, GRAPH_ROWS, decimate, rideDetailFigure, sensorFigure,
)
from pyramidElevatorApp.ui.get_real_world_map import MAP_STYLE, get_real_world_map
from pyramidElevatorApp.ui.times import formatLocal
from tests.package.conftest import T0_MS

from .conftest import RIDE_END_MS, RIDE_START_MS


def _gps(n=100):
    return pd.DataFrame({"timestamp_ms": T0_MS + np.arange(n) * 1000,
                         "latitude": 32.0 + np.arange(n) * 1e-4,
                         "longitude": 34.8 + np.arange(n) * 1e-4,
                         "accuracy": np.full(n, 5.0)})


def test_map_without_gps_is_still_a_map():
    figure = get_real_world_map(None)
    assert figure.layout.map.style == MAP_STYLE
    assert figure.data[0].type == "scattermap"
    assert "no GPS" in figure.layout.annotations[0].text
    said = get_real_world_map(None, emptyMessage="this experiment has no GPS fixes")
    assert said.layout.annotations[0].text == "this experiment has no GPS fixes"


def test_map_focus_colours_the_span_and_fits_it():
    gps = _gps()
    whole = get_real_world_map(gps)
    focused = get_real_world_map(gps, focus=(T0_MS + 10_000, T0_MS + 20_000),
                                 markers=[{"lat": 32.0, "lon": 34.8, "label": "#0"}])
    names = [t.name for t in focused.data]
    assert "other fixes" in names and "entrances" in names
    coloured = next(t for t in focused.data if t.name == "GPS (colour = time)")
    assert len(coloured.lat) == 11
    assert focused.layout.map.zoom > whole.layout.map.zoom
    assert focused.layout.map.center.lat == pytest.approx(32.0015)


def test_decimate_keeps_the_extremes_and_the_budget():
    t = np.arange(100_000, dtype=float)
    y = np.sin(t / 50.0)
    y[54_321] = 9.0
    td, yd = decimate(t, y, 0, 99_999, 1000)
    assert len(td) <= 1000 and yd.max() == 9.0 and np.all(np.diff(td) > 0)
    td, _ = decimate(t, y, 1000, 1100, 1000)        # a zoomed-in range: all of it
    assert td[0] == 999 and td[-1] == 1101


def test_sensor_figure_rows_bands_and_range(session):
    recon = sessions._reconstruct(session, "Madgwick")
    figure = sensorFigure(session, recon, reconstruct="Madgwick",
                          bands=[{"start_ms": RIDE_START_MS, "end_ms": RIDE_END_MS,
                                  "kind": "gt"}],
                          xrange=(RIDE_START_MS, RIDE_END_MS),
                          mark=(RIDE_START_MS + 1000, RIDE_START_MS + 2000),
                          dragMode="mark")
    names = {t.name for t in figure.data}
    assert {"acc x", "gyr z", "altitude"} <= names
    assert any("reconstructed" in n for n in names)
    assert len(figure.layout.shapes) == 2 and figure.layout.dragmode == "select"
    assert figure.layout.xaxis.range[0].startswith(
        formatLocal(RIDE_START_MS).replace(" ", "T"))
    assert len(figure.data[0].x) < len(session.accelerometer)


def test_sensor_figure_has_one_y_axis_per_graph_and_legends_for_xyz(session):
    recon = sessions._reconstruct(session, "Madgwick")
    figure = sensorFigure(session, recon, reconstruct="Madgwick")   # every graph
    # vertical a, altitude, accelerometer, gyroscope, magnetometer: one y each
    assert [figure.get_subplot(r, 1) is not None for r in range(1, 6)] == [True] * 5
    assert not any(figure.layout[f"yaxis{n}"].overlaying for n in ("", 2, 3, 4, 5))
    # the x / y / z graphs have a legend over them; a single series has none
    # (the synthetic session has no magnetometer, so its graph has neither)
    shown = [t for t in figure.data if t.showlegend]
    assert {t.legend for t in shown} == {"legend", "legend2"}
    assert {t.name[:3] for t in shown} == {"acc", "gyr"}
    for row, name in ((3, "legend"), (4, "legend2")):
        legend = figure.layout[name]
        top = figure.get_subplot(row, 1).yaxis.domain[1]
        assert legend.y == pytest.approx(top) and legend.orientation == "h"
    texts = " ".join(a.text for a in figure.layout.annotations)
    assert "no magnetometer data" in texts and "Vertical acceleration" in texts
    assert {figure.layout.dragmode for figure in (
        sensorFigure(session, recon, reconstruct="Madgwick", dragMode=mode)
        for mode in ("zoom", "pan"))} == {"zoom", "pan"}


def test_sensor_figure_shows_the_picked_graphs_in_their_order(session):
    recon = sessions._reconstruct(session, "Madgwick")
    only = sensorFigure(session, recon, reconstruct="Madgwick", rows=["altitude"])
    assert [t.name for t in only.data] == ["altitude"]
    flipped = sensorFigure(session, recon, reconstruct="Madgwick",
                           rows=["gyroscope", "vertical"])     # drawn in GRAPH_ROWS order
    titles = [a.text for a in flipped.layout.annotations if a.text.startswith("<b>")]
    assert ["Vertical" in titles[0], "Gyroscope" in titles[1]] == [True, True]
    assert flipped.layout.height < sensorFigure(session, recon,
                                                reconstruct="Madgwick").layout.height
    none = sensorFigure(session, recon, reconstruct="Madgwick", rows=[])
    assert "pick a graph" in none.layout.annotations[0].text
    assert set(GRAPH_ROWS) >= {"vertical", "altitude", "accelerometer"}


def test_segment_labels_show_once_zoomed_in(session, monkeypatch):
    band = {"start_ms": RIDE_START_MS, "end_ms": RIDE_END_MS, "kind": "manual",
            "label": "↑ +3.00 m"}
    zoomed = sensorFigure(session, None, bands=[band],
                          xrange=(RIDE_START_MS - 5000, RIDE_END_MS + 5000))
    assert "↑ +3.00 m" in [a.text for a in zoomed.layout.annotations]
    monkeypatch.setattr(figures, "LABEL_SPAN_MS", 1000)
    wide = sensorFigure(session, None, bands=[band],
                        xrange=(RIDE_START_MS - 5000, RIDE_END_MS + 5000))
    assert "↑ +3.00 m" not in [a.text for a in wide.layout.annotations]
    assert set(BAND_LABELS) == set(BAND_STYLES)


def test_ride_detail_figure(session):
    detail = rideDetail(session, RIDE_START_MS, RIDE_END_MS, "up")
    recon = sessions._reconstruct(session, "Madgwick")
    figure = rideDetailFigure(detail, recon, reconstruct="Madgwick", hasGyro=True)
    kinds = [t.type for t in figure.data]
    assert kinds.count("heatmap") == 2
    names = {t.name for t in figure.data}
    assert {"trapezoid fit", "a_z the fit used"} <= names
    best = [t for t in figure.data if t.name and t.name.startswith("best R²")]
    assert len(best) == 2
    for trace in best:      # −inf (no fit) is drawn as a gap, which plotly can draw
        y = np.asarray(trace.y, dtype=float)
        assert not np.isinf(y).any() and np.isfinite(y).any()
    empty = rideDetailFigure(RideDetail(RIDE_START_MS, RIDE_END_MS, "up",
                                        fit_note="nothing fits", template_note="no fit"),
                             None, reconstruct="Madgwick", hasGyro=False)
    texts = " ".join(a.text for a in empty.layout.annotations)
    assert "nothing fits" in texts and "no fit" in texts


def test_detail_text_and_selection(session):
    detail = rideDetail(session, RIDE_START_MS, RIDE_END_MS, "up")
    text = callbacks._detailText({"label": "segment"}, detail)
    assert text.startswith("segment up") and "joint R²" in text and "Δh" in text
    rows = [{"id": "g", "start_ms": 1.0, "end_ms": 2.0, "type": "down"}]
    assert callbacks._row({"rowId": "g"}, rows)["type"] == "down"
    assert callbacks._row({"rowId": "x"}, rows) is None and callbacks._row(None, rows) is None


def test_app_builds_and_pages_render(monkeypatch):
    app = create_app()
    assert app.layout is not None
    experiments = pd.DataFrame([{
        "id": 8, "username": "someone", "start_time": "2026-04-09T20:46:11+00:00",
        "duration_sec": 1815.0, "files": {"accel": "a", "barometer": "b"},
        "device_manufacturer": "samsung", "device_model": "X", "approved_at": None}])
    monkeypatch.setattr(callbacks, "getExperiments", lambda forceUpdate=False: experiments)
    monkeypatch.setattr(callbacks, "getMetadata", lambda eid: experiments.iloc[0].to_dict())
    pages = {path: str(callbacks.route(path)) for path in
             ("/", "/experiments", "/experiments/8", "/production", "/nowhere",
              "/experiments/abc", "/production/missing-run")}
    assert "Choose the data source" in pages["/"]
    assert "experiments-grid" in pages["/experiments"] and "someone" in pages["/experiments"]
    assert "sensors" in pages["/experiments/8"] and "gt-grid" in pages["/experiments/8"]
    for control in ("seg-edit", "seg-delete", "seg-restore", "drag-mode", "graph-rows",
                    "mark-dialog", "mark-start", "mark-end", "mark-add", "mark-save-edit",
                    "mark-add-gt", "mark-cancel", "mark-direction"):
        assert control in pages["/experiments/8"]
    for gone in ("start-earlier", "nudge-step", "edit-save", "gt-add-mark"):
        assert gone not in pages["/experiments/8"]
    assert "No runs yet" in pages["/production"]
    assert "There is no page" in pages["/nowhere"]
    assert "not an experiment id" in pages["/experiments/abc"]
    assert "nothing stored" in pages["/production/missing-run"]


def test_the_marked_interval_and_how_it_is_said(session):
    assert callbacks._markOrNone(None) is None
    assert callbacks._markOrNone({"start_ms": 5.0, "end_ms": 5.0}) is None
    assert callbacks._markOrNone({"start_ms": "1", "end_ms": 2}) == (1.0, 2.0)
    start = 1775767571017                              # 2026-04-09 23:46:11.017 local
    assert callbacks._lengthText(start, start + 7600) == "7.6 s long"
    assert callbacks._lengthText(start, start + 3_600_000) == "3600.0 s long, ends 2026-04-10"

    ride = rides.predictManual(session, RIDE_START_MS, RIDE_END_MS, "up", rideId="m")
    label = callbacks._bandLabel(ride)
    assert label.startswith("↑ +") and label.endswith(" m" if ride.accepted else " ✕")
    rejected = ride.model_copy(update={"accepted": False, "reject_reason": "low_r2"})
    assert callbacks._bandLabel(rejected).endswith(" ✕")
    assert callbacks._shortRideText(rejected).endswith("· rejected: low_r2")
    assert callbacks._bandLabel(ride.model_copy(update={"height_m": None})).strip() == "↑"
    assert callbacks._detailOf(ride) == {"start_ms": RIDE_START_MS, "end_ms": RIDE_END_MS,
                                         "direction": "up", "label": "segment"}


def test_the_popup_reads_the_typed_start_and_end():
    start = 1775767571017                              # 2026-04-09 23:46:11.017 local
    mark = {"start_ms": start, "end_ms": start + 7600}
    typed = callbacks._typedSpan
    assert typed("23:46:11.017", "23:46:18.617", mark) == (start, start + 7600)
    assert typed(" 23:46:12 ", "2026-04-09 23:46:20.5", mark) == (start + 983, start + 9483)
    # an interval over midnight: the end's time of day is on the next day
    assert typed("23:59:58", "00:00:03", {"start_ms": start, "end_ms": start + 840_000}) \
        == (start + 826_983, start + 831_983)
    with pytest.raises(ValueError, match="^start: "):
        typed("soon", "23:46:18", mark)
    with pytest.raises(ValueError, match="^end: "):
        typed("23:46:11", "25:00:00", mark)
    with pytest.raises(ValueError, match="after the start"):
        typed("23:46:18", "23:46:11", mark)
    with pytest.raises(ValueError, match="drag across"):
        typed("23:46:11", "23:46:18", None)


def test_the_production_page_searches_by_user():
    rows = [{"id": f"r{i}", "user": user, "created": "", "start": "", "end": "",
             "center": "", "entrances": 1, "rides": 0, "note": ""}
            for i, user in enumerate(["demo-user", "Dana", "other", "demo-user"])]
    page = str(layout.productionPage(rows, ""))
    assert "runs-search" in page and "runs-users" in page
    assert "4 runs of 3 users" in page
    assert [r["id"] for r in callbacks._userMatches(rows, " DEMO ")] == ["r0", "r3"]
    assert [r["id"] for r in callbacks._userMatches(rows, "da")] == ["r1"]
    assert callbacks._userMatches(rows, "nobody") == []
    assert "runs-search" not in str(layout.productionPage([], ""))   # nothing to search



def test_relayout_ranges():
    rng = callbacks._relayoutRange
    assert rng(None) is None and rng({"dragmode": "select"}) is None
    assert rng({"xaxis.autorange": True}) == "auto"
    lo, hi = rng({"xaxis3.range[0]": "2026-04-09 23:46:12", "xaxis3.range[1]":
                  "2026-04-09 23:46:11.017"})
    assert (lo, hi) == (1775767571017, 1775767572000)
    assert rng({"xaxis.range": ["2026-04-09 23:46:11.017", "2026-04-09 23:46:12"]}) \
        == (1775767571017, 1775767572000)


def test_row_span_reads_rides_and_edited_gt_rows():
    rides = [{"id": "found-0", "start_ms": 1.0, "end_ms": 2.0}]
    assert callbacks._rowSpan({"rowId": "found-0"}, rides) == (1.0, 2.0)
    assert callbacks._rowSpan({"rowId": "nope"}, rides) is None
    gt = [{"id": "g", "start": "2026-04-09 23:46:11.017", "end": "2026-04-09 23:46:12.000"}]
    assert callbacks._rowSpan({"rowId": "g"}, gt) == (1775767571017, 1775767572000)


def test_center_needs_both_coordinates():
    assert callbacks._center(None, "") is None
    assert callbacks._center("32.1", " 34.8 ") == (32.1, 34.8)
    with pytest.raises(ValueError):
        callbacks._center("32.1", None)
    with pytest.raises(ValueError):
        callbacks._center("north", "34.8")
