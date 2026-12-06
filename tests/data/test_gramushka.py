"""The gramushka: the extraction (floors read off the plan) and the walk of
the GT rides over the floors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import Gramushka
from pyramidElevatorApp.data.uiData import gramushka as g
from pyramidElevatorApp.data.uiData import workspace

T0 = 1_775_767_571_000
PLAN = "web-assets/gramushka/buildings/haari3.pdf"
FLOORS = [g.Floor(name=n, elevation_m=e, page=1) for n, e in
          (("Ground Floor", 0.0), ("Floor 1", 3.0), ("Floor 2", 6.0),
           ("Floor 3", 9.0), ("Floor 4", 12.0), ("Roof", 16.0))]


def _barometer(profile: list[tuple[float, float]], seconds: int = 120) -> pd.DataFrame:
    """1 Hz pressure (ISA, 15 °C) along a piecewise-linear altitude profile
    of ``(second, metres)`` points."""
    t = np.arange(seconds, dtype=float)
    altitude = np.interp(t, [p[0] for p in profile], [p[1] for p in profile])
    pressure = 1013.25 * (1.0 - altitude / (288.15 / 0.0065)) ** 5.255
    return pd.DataFrame({"timestamp_ms": (T0 + t * 1000).astype("int64"),
                         "pressure": pressure})


#: Up 6 m (ride 1, 11-18 s), 3 m up the stairs (40-60 s), up 4.9 m (ride 2,
#: 81-88 s): 9 + 4.9 = 13.9 m is 1.9 m from Floor 4, so it is flagged.
BAROMETER = _barometer([(0, 0), (11, 0), (18, 6), (40, 6), (60, 9), (81, 9),
                        (88, 13.9), (119, 13.9)])
GT = pd.DataFrame({
    "start_ms": [T0 + 80_000, T0 + 10_000, T0 + 30_000],
    "end_ms": [T0 + 90_000, T0 + 20_000, T0 + 35_000],
    "type": ["up", "up", "outside"],           # not a ride: left out
    "height_diff_m": [3.0, 6.0, None],
})


# --------------------------------------------------------------------------
# The extraction
# --------------------------------------------------------------------------

def test_an_extraction_is_lowest_first_and_checked():
    e = g.Extraction(pdf=PLAN, floors=[FLOORS[2], FLOORS[0], FLOORS[1]])
    assert [f.name for f in e.floors] == ["Ground Floor", "Floor 1", "Floor 2"]
    with pytest.raises(ValidationError, match="unique"):
        g.Extraction(pdf=PLAN, floors=[FLOORS[0], g.Floor(name="ground floor ",
                                                          elevation_m=1.0)])
    with pytest.raises(ValidationError):
        g.Extraction(pdf=PLAN, floors=[])
    with pytest.raises(ValidationError):
        g.Extraction(pdf=PLAN, floors=[g.Floor(name="x", elevation_m=float("nan"))])


def test_an_extraction_is_stored_by_its_pdf(local_data):
    assert g.extractionKey(PLAN) == "gramushka/buildings/haari3.json"
    assert g.loadExtraction(PLAN) is None
    e = g.Extraction(pdf=PLAN, floors=FLOORS, method="by hand", extracted_by="me")
    g.saveExtraction(e)
    assert (local_data / "workspace" / "gramushka" / "buildings" / "haari3.json").is_file()
    assert g.loadExtraction(PLAN) == e
    workspace.writeJson(g.extractionKey(PLAN), {"pdf": PLAN, "floors": []})
    assert g.loadExtraction(PLAN) is None             # no longer reads as one


def test_finding_the_start_floor():
    assert g.findFloor(FLOORS, " floor 3 ").name == "Floor 3"
    assert g.findFloor(FLOORS, "Roof").name == "Roof"
    street = [g.Floor(name="Upper Basement", elevation_m=-3.3),
              g.Floor(name="Street Level / Ground", elevation_m=0.0),
              g.Floor(name="Floor 1", elevation_m=15.8)]
    assert g.findFloor(street, "Ground Floor").name == "Street Level / Ground"
    hebrew = [g.Floor(name="מרתף", elevation_m=-3.0), g.Floor(name="כניסה", elevation_m=0.2)]
    assert g.findFloor(hebrew, "קומת קרקע").name == "כניסה"
    assert g.findFloor(FLOORS, "Floor 9") is None
    assert g.findFloor([g.Floor(name="Floor 10", elevation_m=30.0)], "Floor 1") is None
    assert g.findFloor([g.Floor(name="Floor 1 (lobby)", elevation_m=3.0)],
                       "floor 1").name == "Floor 1 (lobby)"
    assert g.findFloor(FLOORS, None) is None and g.findFloor([], "Roof") is None


def test_the_experiments_temperature():
    assert g.experimentTemperature({"recording_settings": {"temperature_c": "30"}}) == 30.0
    assert g.experimentTemperature({"recording_settings": {"temperature_c": None}}) is None
    for meta in ({}, {"recording_settings": None}, {"recording_settings": float("nan")}):
        assert g.experimentTemperature(meta) is None


# --------------------------------------------------------------------------
# The walk
# --------------------------------------------------------------------------

def test_the_walk_snaps_each_ride_and_the_stairs_between_them():
    walk = g.floorWalk(GT, BAROMETER, floors=FLOORS, startFloor="Ground Floor")
    assert walk.snapped and walk.start_floor == "Ground Floor" and walk.notes == []
    first, second = walk.steps
    assert (first.index, first.direction, first.gt_m) == (0, "up", 6.0)
    assert first.gap_m == pytest.approx(0.0, abs=1e-6)
    assert first.barometer_m == pytest.approx(6.0, abs=1e-6)
    assert (first.from_floor, first.to_floor, first.height_m) == ("Ground Floor", "Floor 2", 6.0)
    assert not first.flagged
    # the stairs: 3 m up between the rides, so ride 2 starts on Floor 3
    assert second.gap_m == pytest.approx(3.0, abs=1e-6)
    assert (second.from_floor, second.from_m) == ("Floor 3", 9.0)
    assert second.estimate_m == pytest.approx(13.9, abs=1e-6)
    assert (second.to_floor, second.height_m) == ("Floor 4", 3.0)      # = the GT
    assert second.snap_m == pytest.approx(1.9, abs=1e-6) and second.flagged


def test_without_floors_the_walk_adds_up_the_gt():
    walk = g.floorWalk(GT, BAROMETER)
    assert not walk.snapped and walk.start_m == 0.0 and walk.notes == []
    assert [(s.from_m, s.to_m) for s in walk.steps] == [(0.0, 6.0), (6.0, 9.0)]
    assert walk.steps[1].estimate_m == pytest.approx(6.0 + 4.9, abs=1e-6)
    assert all(s.to_floor == "" and s.snap_m is None for s in walk.steps)


def test_a_start_floor_not_on_the_plan_snaps_nothing():
    walk = g.floorWalk(GT, BAROMETER, floors=FLOORS, startFloor="Floor 9")
    assert not walk.snapped and "isn't one of the plan's floors" in walk.notes[0]
    walk = g.floorWalk(GT, BAROMETER, floors=FLOORS, startFloor=None)
    assert not walk.snapped and "no start floor" in walk.notes[0]


def test_without_a_barometer_the_gt_is_snapped():
    walk = g.floorWalk(GT, None, floors=FLOORS, startFloor="Ground Floor")
    assert walk.snapped and "no barometer" in walk.notes[0]
    assert [s.to_floor for s in walk.steps] == ["Floor 2", "Floor 3"]
    assert all(s.barometer_m is None and s.gap_m is None and s.snap_m == 0.0
               for s in walk.steps)


def test_no_gt_no_steps():
    assert g.floorWalk(None, BAROMETER, floors=FLOORS, startFloor="Roof").steps == []
    assert g.floorWalk(GT.iloc[0:0], BAROMETER).steps == []


# --------------------------------------------------------------------------
# An experiment's page
# --------------------------------------------------------------------------

@pytest.fixture
def experiment(monkeypatch):
    """Experiment 8 with the plan; experiment 9 without one."""
    settings = {"start_floor": "Ground Floor", "temperature_c": 15,
                "gramushka_path": PLAN}
    monkeypatch.setattr(g, "getMetadata", lambda eid: {"id": eid, "recording_settings":
                                                       settings if eid == 8 else None})
    monkeypatch.setattr(g, "getGramushka", lambda eid, forceUpdate=False:
                        Gramushka(PLAN, b"%PDF") if eid == 8 else None)
    monkeypatch.setattr(g, "loadGt", lambda eid: GT)


def test_an_experiments_gramushka(experiment):
    view = g.experimentGramushka(8, BAROMETER)
    assert (view.pdf, view.name, view.start_floor, view.temperature_c) == \
        (PLAN, "haari3", "Ground Floor", 15.0)
    assert view.extraction is None and not view.walk.snapped and len(view.walk.steps) == 2
    g.saveExtraction(g.Extraction(pdf=PLAN, floors=FLOORS))
    view = g.experimentGramushka(8, BAROMETER)
    assert view.extraction.floors == FLOORS and view.walk.snapped
    assert [s.to_floor for s in view.walk.steps] == ["Floor 2", "Floor 4"]


def test_an_experiment_without_a_gramushka(experiment):
    view = g.experimentGramushka(9, BAROMETER)
    assert view.pdf is None and view.start_floor is None
    # no floors, but the barometer's estimate of each GT ride still (the GT table shows it)
    assert not view.walk.snapped and all(s.barometer_m is not None for s in view.walk.steps)


def test_the_screen_walks_with_the_sessions_barometer(experiment, monkeypatch):
    from pyramidElevatorApp.data.dbFetching import SensorData
    from pyramidElevatorApp.data.uiData import sessions
    monkeypatch.setattr(sessions, "loadSession", lambda target: SensorData(barometer=BAROMETER))
    view = sessions.gramushkaView(sessions.experimentTarget(8))
    assert view.walk.steps[0].barometer_m == pytest.approx(6.0, abs=1e-6)
    with pytest.raises(ValueError):
        sessions.gramushkaView(sessions.entranceTarget("run", 0))
