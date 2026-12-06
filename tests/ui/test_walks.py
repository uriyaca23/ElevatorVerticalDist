"""The walks: the list, a walk's view (every phone on one clock) and their pages."""
from __future__ import annotations

import pandas as pd

from pyramidElevatorApp.data.experimentGroups import groundTruth as gtm
from pyramidElevatorApp.data.experimentGroups import pipeline, store
from pyramidElevatorApp.data.uiData import groups
from pyramidElevatorApp.ui import callbacks, layout, tables
from pyramidElevatorApp.ui.figures import walkFigure
from tests.data import test_experiment_groups as eg

SHIFTS = {11: 0, 12: 2000, 13: -1500}


def _sensors(eid: int) -> pd.DataFrame:
    return eg._barometer(SHIFTS[eid])


def _walk(monkeypatch) -> str:
    table = pd.DataFrame([eg._row(11, "a", eg.T0 - 5000, 3.4), eg._row(12, "b", eg.T0 - 4000, 3.4),
                          eg._row(13, "c", eg.T0 - 3000, 3.4)])
    gid = pipeline.runGroup(table)[0].id
    pipeline.saveBuildingJson({"id": "bs-test-1", "name": "Test tower", "city": "Be'er Sheva",
                               "groups": [gid], "plans": ["buildings/bs-test-1/plans/bs-test-1-1.pdf"],
                               "lat": 31.25, "lon": 34.79, "status": {"locate": "done", "plan": "done"}})
    pipeline.saveExtractionJson({"pdf": "buildings/bs-test-1/plans/bs-test-1-1.pdf",
                                 "floors": [f.model_dump() for f in eg.FLOORS]}, "bs-test-1")
    monkeypatch.setattr(gtm, "phoneRides", lambda b: eg._phone(int(b["timestamp_ms"].iloc[0] - eg.T0)))
    pipeline.runGt(store.allGroups(), sensors=_sensors, gps=lambda eid: None)
    return gid


def test_the_list_and_a_walks_view(monkeypatch):
    gid = _walk(monkeypatch)
    [row] = groups.listWalks()
    assert (row["id"], row["phones"], row["recordings"]) == (gid, 3, "11, 12, 13")
    assert row["building"] == "Test tower" and row["fit"] == "3/3" and row["rides"] == 3

    view = groups.walkView(gid, sensors=_sensors)
    assert [m["id"] for m in view.members] == [11, 12, 13]
    assert all(m["local_gt"] == "edited" for m in view.members)
    assert [m["offset_s"] for m in view.members] == [0.0, 2.0, -1.5]
    # the GT walk Ground → Floor 2 → Floor 3 → Ground, and every phone's
    # barometer on the walk's clock, anchored on it
    assert [h for _, h in view.walk] == [0.0, 6.0, 6.0, 9.0, 9.0, 0.0]
    assert len(view.traces) == 3
    for trace in view.traces:
        at = trace.t_ms.searchsorted(eg.T0 + 45_000)          # between the first two rides
        assert abs(trace.height_m[at] - 6.0) < 0.3
    assert view.fit == (3, 3)


def test_the_experiments_by_walk(monkeypatch):
    gid = _walk(monkeypatch)
    experiments = [{"id": i, "start": f"2026-11-18 13:0{i - 10}", "group": gid, "user": "u"}
                   for i in (11, 12, 13)] + [{"id": 99, "start": "2026-11-19 10:00", "group": ""}]
    walkRows = groups.listWalks()
    closed = tables.experimentTree(experiments, walkRows)
    assert [r["id"] for r in closed] == [f"walk:{gid}", 99]
    assert closed[0]["kind"] == "walk" and closed[0]["name"].startswith("▸")
    assert closed[0]["device"] == "3 recordings, 3 phones" and "Test tower" in closed[0]["building"]
    opened = tables.experimentTree(experiments, walkRows, [gid])
    assert [r["id"] for r in opened] == [f"walk:{gid}", 11, 12, 13, 99]
    assert opened[0]["name"].startswith("▾") and opened[1]["walk"] == gid
    page = str(layout.experimentsPage(experiments, walkRows))
    assert "experiments-grid" in page and "walkOrder" in page and "1 walks" in page


def test_the_walk_section_and_no_walk_pages(monkeypatch):
    gid = _walk(monkeypatch)
    view = groups.walkView(gid, sensors=_sensors)
    status, children = layout.walkSection(view, walkFigure(view), 12)
    text = str(children)
    assert gid in status and "3 phones" in status
    for part in ("walk-graph", "walk-recordings", "walk-rides", "Test tower", "Floor 2"):
        assert part in text
    assert groups.walkOfExperiment(12, sensors=_sensors).record.id == gid
    assert groups.walkOfExperiment(999) is None
    assert "There is no page" in str(callbacks.route("/groups"))
    assert "Walks" not in str(callbacks.route("/"))


def test_the_gt_table_gets_the_barometer_and_the_floors():
    from pyramidElevatorApp.data.uiData.gramushka import floorWalk
    gt = pd.DataFrame({"start_ms": [eg.T0 + 20_000, eg.T0 + 60_000, eg.T0 + 100_000],
                       "end_ms": [eg.T0 + 30_000, eg.T0 + 66_000, eg.T0 + 115_000],
                       "type": ["up", "up", "down"], "height_diff_m": [6.0, 3.0, -9.0],
                       "description": [None] * 3})
    walk = floorWalk(gt, eg._barometer(), floors=eg.FLOORS, startFloor="Ground Floor")
    rows = tables.gtRows(gt, walk)
    assert [r["floors"] for r in rows] == ["Ground Floor → Floor 2", "Floor 2 → Floor 3",
                                           "Floor 3 → Ground Floor"]
    assert [round(r["baro_m"]) for r in rows] == [6, 3, -9]
    assert all(r["snap_m"] < 0.2 for r in rows)
    assert "baro_m" not in tables.gtRows(gt)[0]                 # no walk: just the GT
    assert tables.gtFrame(rows).equals(tables.gtFrame(tables.gtRows(gt)))
