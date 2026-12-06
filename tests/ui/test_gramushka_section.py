"""The gramushka section under an experiment's graphs (the plan's PDF, the
floors read off it, the GT rides walked over them) and the experiments'
temperature."""
from __future__ import annotations

import pandas as pd
from dash import no_update

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import Gramushka, RemoteFetchError
from pyramidElevatorApp.data.uiData import gramushka as g
from pyramidElevatorApp.ui import callbacks, layout, tables
from pyramidElevatorApp.ui.app import create_app
from pyramidElevatorApp.ui.figures import floorWalkFigure
from tests.data.test_gramushka import BAROMETER, FLOORS, GT, PLAN

META = {"id": 8, "username": "someone", "start_time": "2026-04-09T20:46:11+00:00",
        "duration_sec": 1815.0, "files": {"accel": "a", "barometer": "b"},
        "device_manufacturer": "samsung", "device_model": "X", "approved_at": None,
        "recording_settings": {"gramushka_path": PLAN, "start_floor": "Ground Floor",
                               "temperature_c": 14}}
TARGET = {"kind": "experiment", "id": 8}


def _view(floors=None) -> g.GramushkaView:
    walk = g.floorWalk(GT, BAROMETER, floors=floors, startFloor="Ground Floor",
                       temperatureC=14.0)
    return g.GramushkaView(
        experiment_id=8, pdf=PLAN, name="haari3", start_floor="Ground Floor",
        temperature_c=14.0, walk=walk,
        extraction=g.Extraction(pdf=PLAN, floors=floors, method="by hand") if floors else None)


def _section(monkeypatch, view, src=None) -> dict:
    def gramushkaView(target):
        if isinstance(view, Exception):
            raise view
        return view
    monkeypatch.setattr(callbacks.sessions, "gramushkaView", gramushkaView)
    return callbacks.gramushkaSection(TARGET, src)


def _find(component, componentId):
    """The component with ``componentId`` in a layout tree."""
    if getattr(component, "id", None) == componentId:
        return component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, (str, int, float)):
            found = _find(child, componentId)
            if found is not None:
                return found
    return None


# --------------------------------------------------------------------------
# On the experiment's screen
# --------------------------------------------------------------------------

def test_the_section_is_under_the_graphs_of_experiments_only(monkeypatch):
    monkeypatch.setattr(callbacks, "getMetadata", lambda eid: META)
    screen = callbacks.route("/experiments/8")
    for part in ("gramushka-section", "gramushka-pdf", "gramushka-floors",
                 "gramushka-walk", "gramushka-rides"):
        assert _find(screen, part) is not None, part
    assert _find(screen, "gramushka-section").style == {}
    assert _find(screen, "sensors") is not None
    entrance = layout.analysisPage({"kind": "production", "run": "r", "entrance": 0},
                                   [], "", "production")
    assert _find(entrance, "gramushka-section").style == {"display": "none"}
    assert "There is no page" in str(callbacks.route("/experiments/8/gramushka"))


def test_the_screen_and_the_list_show_the_temperature(monkeypatch):
    monkeypatch.setattr(callbacks, "getMetadata", lambda eid: META)
    screen = callbacks.route("/experiments/8")
    assert "14 °C" in str(screen)
    # large, under the GT title (not in the info line)
    fact = str(layout._temperatureFact(14.0))
    assert "fact-value" in fact and "14 °C" in fact and fact in str(screen)
    monkeypatch.setattr(callbacks, "getMetadata",
                        lambda eid: {**META, "recording_settings": None})
    assert "no temperature recorded" in str(callbacks.route("/experiments/8"))
    rows = tables.experimentRows(pd.DataFrame([META, {**META, "id": 9,
                                                      "recording_settings": None}]))
    assert [r["temperature_c"] for r in rows] == [14.0, None]
    assert "temperature_c" in str(layout.experimentsPage(rows, []))


# --------------------------------------------------------------------------
# What the section shows
# --------------------------------------------------------------------------

def test_before_the_floors_are_extracted(monkeypatch):
    shown = _section(monkeypatch, _view())
    assert shown[("gramushka-pdf", "src")] == "/gramushka/8.pdf"
    assert shown[("gramushka-body", "style")] == {}
    assert shown[("gramushka-floors-box", "style")] == {"display": "none"}
    assert "not extracted yet" in str(shown[("gramushka-floors-note", "children")])
    assert shown[("gramushka-floors-empty", "children")].startswith("Once the floors")
    status = shown[("gramushka-status", "children")]
    assert "plan haari3" in status and "start floor Ground Floor" in status
    assert "°C" not in status          # it is under the GT title, large
    hidden = {c["field"] for c in shown[("gramushka-rides", "columnDefs")] if c.get("hide")}
    assert {"floors", "snap_m", "gap_m"} <= hidden
    assert "No floors to snap to yet" in str(shown[("gramushka-how", "children")])
    assert len(shown[("gramushka-rides", "rowData")]) == 2


def test_with_the_floors(monkeypatch):
    shown = _section(monkeypatch, _view(FLOORS))
    assert shown[("gramushka-floors-box", "style")] == {}
    assert shown[("gramushka-floors-note", "children")] == "by hand"
    assert len(shown[("gramushka-floors", "rowData")]) == len(FLOORS)
    assert not any(c.get("hide") for c in shown[("gramushka-rides", "columnDefs")])
    how = str(shown[("gramushka-how", "children")])
    assert "From the start floor, Ground Floor" in how and "at 14 °C" in how
    # a GT save walks it again, but leaves the PDF where it is (at a page)
    again = _section(monkeypatch, _view(FLOORS), src="/gramushka/8.pdf?page=2#page=2")
    assert again[("gramushka-pdf", "src")] is no_update


def test_without_a_gramushka_or_when_it_fails(monkeypatch):
    shown = _section(monkeypatch, g.GramushkaView(experiment_id=8))
    assert shown[("gramushka-status", "children")].startswith("none")
    assert shown[("gramushka-body", "style")] == {"display": "none"}
    assert set(shown) == {("gramushka-status", "children"), ("gramushka-body", "style")}
    shown = _section(monkeypatch, RemoteFetchError("offline"))
    assert "couldn't load the gramushka: offline" in str(shown[("gramushka-status", "children")])
    assert shown[("gramushka-body", "style")] == {"display": "none"}


def test_a_walked_ride_zooms_the_graphs():
    rows = tables.walkRows(_view(FLOORS).walk)
    span = callbacks._rowSpan({"rowId": rows[1]["id"]}, rows)
    assert span == (GT["start_ms"][0], GT["end_ms"][0])        # ride 2, the later one


# --------------------------------------------------------------------------
# The PDF, the profile, the rows
# --------------------------------------------------------------------------

def test_the_app_serves_the_pdf(monkeypatch):
    client = create_app().server.test_client()
    monkeypatch.setattr(callbacks, "experimentPlan", lambda eid: Gramushka(PLAN, b"%PDF-1.4 x"))
    r = client.get("/gramushka/8.pdf")
    assert r.status_code == 200 and r.mimetype == "application/pdf"
    assert r.data == b"%PDF-1.4 x" and 'filename="haari3.pdf"' in r.headers["Content-Disposition"]
    monkeypatch.setattr(callbacks, "experimentPlan", lambda eid: None)
    assert client.get("/gramushka/9.pdf").status_code == 404


def test_a_floors_page_opens_the_pdf_there():
    assert layout.gramushkaPdfUrl(8) == "/gramushka/8.pdf"
    assert layout.gramushkaPdfUrl(8, 3) == "/gramushka/8.pdf?page=3#page=3"


def test_the_profile():
    figure = floorWalkFigure(_view(FLOORS).walk, FLOORS)
    names = [t.name for t in figure.data]
    assert "the rides" in names and "barometer estimate" in names
    assert len(figure.data[0].x) == 4                        # 2 rides, start + end each
    labels = [a.text for a in figure.layout.annotations]
    assert any(t.startswith("Floor 4") for t in labels)      # floors in range only
    assert figure.layout.yaxis.title.text.startswith("m, from the plan")
    flagged = figure.data[-1].marker.color
    assert flagged[1] != flagged[0]                          # ride 2 is flagged
    plain = floorWalkFigure(_view().walk)
    assert plain.layout.yaxis.title.text == "m, from the start (0)"
    assert not plain.layout.annotations
    empty = floorWalkFigure(g.FloorWalk())
    assert "no GT rides" in empty.layout.annotations[0].text


def test_the_rows():
    floors = tables.floorRows(g.Extraction(pdf=PLAN, floors=FLOORS))
    assert [r["floor"] for r in floors][:2] == ["Roof", "Floor 4"]     # highest first
    assert floors[0]["step_m"] == 4.0 and floors[-1]["step_m"] is None
    assert tables.floorRows(None) == []
    rows = tables.walkRows(_view(FLOORS).walk)
    assert [r["ride"] for r in rows] == [1, 2]
    assert rows[1]["floors"] == "Floor 3 → Floor 4" and rows[1]["walked"]   # the stairs
    assert not rows[0]["walked"] and rows[1]["flagged"]
    assert all(r["floors"] == "" and not r["walked"] for r in tables.walkRows(_view().walk))
