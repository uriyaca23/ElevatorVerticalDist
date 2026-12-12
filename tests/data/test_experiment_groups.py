"""Experiment groups: grouping the recordings, a group's position, its
temperature, its GT from the phones' barometers, and the steps that store
them."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyramidElevatorApp.data.experimentGroups import (
    groundTruth as gtm, grouping, location, pipeline, store, weather,
)
from pyramidElevatorApp.data.experimentGroups.groundTruth import PhoneRide
from pyramidElevatorApp.data.uiData import gt as uiGt
from pyramidElevatorApp.data.uiData.gramushka import Floor

T0 = 1_795_000_000_000          # 2026-11-18 (UTC)
MIN = 60_000


def _row(eid: int, device: str, start: float, minutes: float, *, legacy: bool = False,
         gps: bool = True, **settings) -> dict:
    stamp = lambda ms: pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()   # noqa: E731
    rs = {"source": "legacy_import", **settings} if legacy else dict(settings)
    return {"id": eid, "device_id": device, "device_model": f"model-{device}",
            "username": f"user-{device}", "start_time": stamp(start),
            "end_time": stamp(start + minutes * MIN), "recording_settings": rs,
            "files": {"barometer": "b.csv", **({"loc": "l.csv"} if gps else {})}}


TABLE = pd.DataFrame([
    # a walk on 4 phones, started within 40 s of each other
    _row(1, "a", T0, 10), _row(2, "b", T0 + 20_000, 9.5), _row(3, "c", T0 + 40_000, 10),
    _row(4, "d", T0 + 5_000, 10),
    # the next walk, 15 min later, on 3 of them (one restarted)
    _row(5, "a", T0 + 25 * MIN, 5), _row(6, "b", T0 + 25 * MIN, 5),
    _row(7, "a", T0 + 25 * MIN + 2 * MIN, 2.5),
    # alone
    _row(8, "c", T0 + 60 * MIN, 3),
    # a wrong clock
    _row(9, "e", pd.Timestamp("2022-09-03", tz="UTC").value // 1_000_000, 3),
])


# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------

def test_recordings_of_one_walk_are_one_group():
    groups = grouping.groupRecordings(TABLE)
    assert [g.ids for g in groups] == [[9], [1, 4, 2, 3], [5, 6, 7], [8]]
    assert groups[1].id == "g20261118-1306-1"          # local time (11:06 UTC), lowest id
    assert groups[1].flags == []
    assert groups[2].flags == ["same_phone_twice"]
    assert groups[3].flags == ["single"]
    assert "implausible_date" in groups[0].flags


def test_one_phone_twice_in_a_row_is_two_groups():
    table = pd.DataFrame([_row(1, "a", T0, 5), _row(2, "a", T0 + 5 * MIN, 5)])
    assert [g.ids for g in grouping.groupRecordings(table)] == [[1], [2]]


def test_a_small_overlap_is_not_the_same_walk():
    table = pd.DataFrame([_row(1, "a", T0, 10), _row(2, "b", T0 + 8 * MIN, 10)])
    assert len(grouping.groupRecordings(table)) == 2


# --------------------------------------------------------------------------
# Location
# --------------------------------------------------------------------------

def _fixes(points: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """``(seconds from T0, lat, lon, accuracy)``."""
    return pd.DataFrame([{"timestamp_ms": T0 + s * 1000, "latitude": la, "longitude": lo,
                          "accuracy": acc} for s, la, lo, acc in points])


def _walk(minutes: float = 10, start: float = T0) -> grouping.ExperimentGroup:
    m = grouping.Member(id=1, device="a", start_ms=int(start),
                        end_ms=int(start + minutes * MIN), has_gps=True)
    return grouping.ExperimentGroup(id="g", members=[m], start_ms=m.start_ms, end_ms=m.end_ms)


def test_the_position_is_where_the_phones_went_indoors():
    outside = [(s, 31.2600 + s * 1e-5, 34.8000, 5.0) for s in range(0, 30)]
    door = [(s, 31.2700, 34.8100, 8.0) for s in range(30, 40)]
    later = [(500, 31.30, 34.90, 30.0)]            # inaccurate: ignored
    found = location.locate(_walk(), _fixes(outside + door + later))
    assert found.position.source == "gps_entry"
    assert found.position.lat == pytest.approx(31.27)
    assert found.started_outdoors is True and found.first_fix_s == 0


def test_without_an_indoor_stretch_it_is_the_median_and_without_fixes_none():
    steady = [(s, 31.25, 34.79, 10.0) for s in range(0, 600, 30)]
    found = location.locate(_walk(), _fixes(steady))
    assert found.position.source == "gps_median"
    late = location.locate(_walk(), _fixes([(200, 31.25, 34.79, 10.0)]))
    assert late.started_outdoors is False
    assert location.locate(_walk(), _fixes([])).position is None


def _record(gid: str, start: float, minutes: float, lat: float | None = None,
            lon: float | None = None) -> store.GroupRecord:
    group = _walk(minutes, start).model_copy(update={"id": gid})
    loc = store.Location()
    if lat is not None:
        loc.position = store.Position(lat=lat, lon=lon, source="gps_entry", fixes=10)
    return store.GroupRecord(group=group, location=loc)


def test_groups_without_gps_borrow_from_their_neighbours_and_sites_join():
    a = _record("a", T0, 5, 31.2500, 34.7900)
    b = _record("b", T0 + 10 * MIN, 5)                     # between a and c
    c = _record("c", T0 + 20 * MIN, 5, 31.2502, 34.7901)   # 25 m from a
    d = _record("d", T0 + 300 * MIN, 5)                    # nobody near in time
    assert location.borrowFromNeighbours([a, b, c, d]) == ["b"]
    assert b.location.position.source == "neighbours"
    assert "location_from_neighbours" in b.flags
    assert d.location.position is None
    sites = location.assignSites([a, b, c, d], {})
    assert len(sites) == 1 and sorted(next(iter(sites.values()))["groups"]) == ["a", "b", "c"]
    assert location.typedPosition("32.0658, 34.8233").lat == 32.0658
    assert location.typedPosition("מלון פרמיה מלניום") is None


# --------------------------------------------------------------------------
# Weather
# --------------------------------------------------------------------------

def _archive(calls: list):
    def fetch(params):
        calls.append(params)
        day = params["start_date"]
        times = [f"{day}T{h:02d}:00" for h in range(24)]
        return {"hourly": {"time": times, "temperature_2m": [float(h) for h in range(24)]}}
    return fetch


def test_the_temperature_is_interpolated_and_each_day_fetched_once():
    calls: list = []
    start = pd.Timestamp("2026-11-18T10:00", tz="UTC").value // 1_000_000
    t = weather.temperatureAt(31.26245, 34.80461, start, start + 60 * MIN, fetch=_archive(calls))
    assert (t.value_c, t.min_c, t.max_c) == (10.5, 10.0, 11.0)
    assert calls[0]["latitude"] == 31.26 and calls[0]["longitude"] == 34.8   # rounded
    weather.temperatureAt(31.26245, 34.80461, start, start + 60 * MIN, fetch=_archive(calls))
    assert len(calls) == 1                                  # kept in the workspace


# --------------------------------------------------------------------------
# GT
# --------------------------------------------------------------------------

FLOORS = [Floor(name=n, elevation_m=e) for n, e in
          (("Basement", -3.0), ("Ground Floor", 0.0), ("Floor 1", 3.0), ("Floor 2", 6.0),
           ("Floor 3", 9.0))]

#: Up 6 m (20-30 s), up 3 m (60-66 s), down 9 m (100-115 s): Ground → 2 → 3 → Basement.
PROFILE = [(0, 0), (20, 0), (30, 6), (60, 6), (66, 9), (100, 9), (115, 0), (150, 0)]
RIDES = [(20, 30, "up", 6.0), (60, 66, "up", 3.0), (100, 115, "down", -9.0)]


def _barometer(shift_ms: int = 0, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    t = np.arange(0, 150, 0.5)
    altitude = np.interp(t, [p[0] for p in PROFILE], [p[1] for p in PROFILE])
    altitude = altitude + np.random.default_rng(seed).normal(0, noise, t.size)
    pressure = 1013.25 * (1.0 - altitude / (288.15 / 0.0065)) ** 5.255
    return pd.DataFrame({"timestamp_ms": (T0 + shift_ms + t * 1000).astype("int64"),
                         "pressure": pressure})


def _phone(shift_ms: int, skip: tuple[int, ...] = (), jitter_ms: int = 0) -> list[PhoneRide]:
    return [PhoneRide(T0 + shift_ms + a * 1000 + jitter_ms, T0 + shift_ms + b * 1000, d, h)
            for i, (a, b, d, h) in enumerate(RIDES) if i not in skip]


def _group3() -> grouping.ExperimentGroup:
    members = [grouping.Member(id=i, device=str(i), start_ms=T0 - 5000, end_ms=T0 + 200_000,
                               has_barometer=True) for i in (11, 12, 13)]
    return grouping.ExperimentGroup(id="gx", members=members, start_ms=T0 - 5000,
                                    end_ms=T0 + 200_000)


def test_the_phones_rides_line_up_across_clock_offsets():
    found = {11: _phone(0), 12: _phone(2000, jitter_ms=300), 13: _phone(-1500, skip=(1,))}
    found[13].append(PhoneRide(T0 + 140_000, T0 + 145_000, "up", 2.0))   # only phone 13
    line = gtm.lineUp(found)
    assert line.reference == 11
    assert line.offsets[12] == pytest.approx(2150, abs=1) and line.offsets[13] == -1500
    assert [len(c.rides) for c in line.clusters] == [3, 2, 3]       # the lone ride is out
    # phone 13 missed the second ride: it gets the consensus on its clock
    start, _ = line.interval(line.clusters[1], 13)
    assert start == pytest.approx(T0 + 60_000 - 1500, abs=200)


def test_a_clock_off_by_more_than_half_a_ride_still_lines_up():
    # 13 s off: no ride overlaps its reference ride by half until shifted
    found = {11: _phone(0), 12: _phone(0), 13: _phone(13_000)}
    line = gtm.lineUp(found)
    assert line.offsets[13] == 13_000
    assert [len(c.rides) for c in line.clusters] == [3, 3, 3] and not line.dropped
    # evenly spaced rides: the shift that matches them all wins, not a
    # neighbour's that matches all but one
    even = [PhoneRide(T0 + k * 20_000, T0 + k * 20_000 + 8000, "down", -3.0) for k in range(6)]
    late = [PhoneRide(r.start_ms + 13_000, r.end_ms + 13_000, "down", -3.0) for r in even]
    assert gtm.lineUp({11: even, 12: late}).offsets[12] == 13_000


def test_a_ride_its_recording_started_during_is_not_in_its_gt():
    group = _group3()
    late = group.members[2].model_copy(update={"start_ms": T0 + 25_000})   # mid first ride
    group = group.model_copy(update={"members": [*group.members[:2], late]})
    found = {11: _phone(0), 12: _phone(0), 13: _phone(0, skip=(0,))}
    summary, frames = gtm.buildGt(group, {11: _barometer(), 12: _barometer(), 13: _barometer()},
                                  floors=FLOORS, startFloor="Ground Floor", line=gtm.lineUp(found))
    assert len(summary.rides) == 3 and "13" not in summary.rides[0].intervals
    assert len(frames[11]) == 3 and frames[13]["type"].tolist() == ["up", "down"]
    assert any("not in 13's GT, its recording started during the ride" in d
               for d in summary.dropped)


def test_the_gt_walks_the_floors_and_goes_to_every_phone():
    group = _group3()
    found = {11: _phone(0), 12: _phone(2000), 13: _phone(-1500, skip=(1,))}
    barometers = {11: _barometer(0), 12: _barometer(2000, 0.05), 13: _barometer(-1500)}
    line = gtm.lineUp(found)
    summary, frames = gtm.buildGt(group, barometers, floors=FLOORS, startFloor="Ground Floor",
                                  startFloorSource="given", line=line)
    assert summary.snapped and summary.start_floor == "Ground Floor"
    assert [(r.height_m, r.from_floor, r.to_floor) for r in summary.rides] == [
        (6.0, "Ground Floor", "Floor 2"), (3.0, "Floor 2", "Floor 3"),
        (-9.0, "Floor 3", "Ground Floor")]
    assert [r.agree for r in summary.rides] == [3, 3, 3]
    assert set(frames) == {11, 12, 13}
    assert frames[12]["start_ms"].iloc[0] == T0 + 2000 + 20_000     # its own clock
    assert frames[13]["type"].tolist() == ["up", "up", "down"]
    assert frames[11]["description"].iloc[0].startswith("experiment-groups gx · Ground Floor→Floor 2")


def test_without_floors_the_heights_are_the_barometers():
    line = gtm.lineUp({11: _phone(0), 12: _phone(0)})
    summary, _ = gtm.buildGt(_group3(), {11: _barometer(), 12: _barometer()},
                             floors=None, startFloor=None, line=line)
    assert not summary.snapped
    assert [round(r.height_m) for r in summary.rides] == [6, 3, -9]


def test_the_start_floor():
    line = gtm.lineUp({11: _phone(0)})
    baro = {11: _barometer()}
    assert gtm.chooseStartFloor(FLOORS, given="floor 1") == ("Floor 1", "given")
    assert gtm.chooseStartFloor(FLOORS, typed="Ground Floor") == ("Ground Floor", "metadata")
    assert gtm.chooseStartFloor(FLOORS, startedOutdoors=True) == \
        ("Ground Floor", "entrance (started outdoors)")
    # the barometer since the previous walk beats an early GPS fix
    assert gtm.chooseStartFloor(FLOORS, startedOutdoors=True, previous="Floor 2") == \
        ("Floor 2", "previous walk")
    # unless its walk fits the floors clearly worse than the best start floor's
    assert gtm.chooseStartFloor(FLOORS, startedOutdoors=False, previous="Floor 1", line=line,
                                barometers=baro) == ("Ground Floor", "best fit")
    assert gtm.chooseStartFloor(FLOORS, startedOutdoors=False, previous="Ground Floor",
                                line=line, barometers=baro) == ("Ground Floor", "previous walk")
    # indoors from the start: the floor whose walk fits; the plan has no
    # floor above Floor 3, so only Ground and Basement fit 6 + 3 up
    name, source = gtm.chooseStartFloor(FLOORS, startedOutdoors=False, line=line,
                                        barometers=baro)
    assert (name, source) == ("Ground Floor", "best fit")
    assert gtm.chooseStartFloor(None) == (None, "no floors")


# --------------------------------------------------------------------------
# The steps, end to end on a private workspace
# --------------------------------------------------------------------------

def store_extraction():
    from pyramidElevatorApp.data.uiData.gramushka import loadExtraction
    return loadExtraction("buildings/bs-test-1/plans/bs-test-1-1.pdf")


def test_the_steps_store_everything_and_the_gt_becomes_a_local_edit(monkeypatch):
    table = pd.DataFrame([_row(11, "a", T0 - 5000, 3.4), _row(12, "b", T0 - 4000, 3.4),
                          _row(13, "c", T0 - 3000, 3.4)])
    records = pipeline.runGroup(table)
    assert len(records) == 1 and store.allGroups()[0].group.ids == [11, 12, 13]
    gid = records[0].id

    gps = _fixes([(s, 31.25, 34.79, 5.0) for s in range(-5, 10)])
    pipeline.runLocate(store.allGroups(), gps=lambda eid: gps)
    record = store.loadGroup(gid)
    assert record.status["locate"] == "done" and record.location.started_outdoors
    assert record.location.site in store.loadSites()

    pipeline.runWeather(store.allGroups(), fetch=_archive([]))
    assert store.loadGroup(gid).temperature.value_c is not None

    # no building yet: the gt waits
    pipeline.runGt(store.allGroups(), sensors=lambda eid: None, gps=lambda eid: None)
    assert store.loadGroup(gid).status["gt"] == "pending"

    pipeline.saveBuildingJson({"id": "bs-test-1", "address": "Test 1", "city": "Be'er Sheva",
                               "groups": [gid], "plans": ["buildings/bs-test-1/plans/bs-test-1-1.pdf"],
                               "status": {"locate": "done", "plan": "done"}})
    pipeline.saveExtractionJson({"pdf": "buildings/bs-test-1/plans/bs-test-1-1.pdf",
                                 "floors": [f.model_dump() for f in FLOORS]}, "bs-test-1")
    assert store.loadGroup(gid).building == "bs-test-1"

    shifts = {11: 0, 12: 2000, 13: -1500}
    monkeypatch.setattr(gtm, "phoneRides", lambda b: _phone(int(b["timestamp_ms"].iloc[0] - T0)))
    report = pipeline.checkFloors(store.allGroups(), store_extraction(),
                                  sensors=lambda eid: _barometer(shifts[eid]), gps=lambda eid: gps)
    assert (report["rides"], report["fit"]) == (3, 3)
    assert uiGt.isEdited(12) is False                     # a dry run saves nothing
    pipeline.runGt(store.allGroups(), sensors=lambda eid: _barometer(shifts[eid]),
                   gps=lambda eid: gps)
    record = store.loadGroup(gid)
    assert record.status["gt"] == "done", record.log[-1]
    assert record.gt.start_floor_source == "entrance (started outdoors)"
    saved = uiGt.loadGt(12)
    assert saved["height_diff_m"].tolist() == [6.0, 3.0, -9.0]
    assert saved["start_ms"].iloc[0] == T0 + 2000 + 20_000
    lines = store.readRunLog()
    assert {l["step"] for l in lines} >= {"group", "locate", "weather", "gt"}
    assert pipeline.statusTable(store.allGroups())["gt"].tolist() == ["done"]


def test_a_wrong_phone_clock_and_stale_fixes():
    day = 86_400_000
    gps = _fixes([(s, 31.25, 34.79, 5.0) for s in range(0, 30)])
    gps["provider"] = "gps"
    gps["timeUTC"] = gps["timestamp_ms"] + 1500 * day          # the clock is 1500 days slow
    stale = {"timestamp_ms": T0 - 1000, "latitude": 32.0, "longitude": 34.7, "accuracy": 5.0,
             "provider": "fused", "timeUTC": T0 + 1496 * day}  # a 4-day-old cached fix
    gps = pd.concat([pd.DataFrame([stale]), gps], ignore_index=True)
    assert location.clockOffsetMs(gps) == 1500 * day
    walk = _walk()
    fixes = location.groupFixes(walk, lambda eid: gps)
    assert len(fixes) == 30 and fixes["latitude"].eq(31.25).all()      # the stale fix is out
    loc = location.locate(walk, fixes)
    assert loc.clock_offset_ms == 1500 * day and loc.position.lat == 31.25
    right = gps.assign(timeUTC=gps["timestamp_ms"] + 200)                # a right clock
    assert location.locate(walk, location.groupFixes(walk, lambda eid: right)).clock_offset_ms is None
    assert location.clockOffsetMs(_fixes([(0, 31.25, 34.79, 5.0)])) is None   # no timeUTC


def test_a_walk_that_overlaps_the_previous_one_starts_where_it_ended():
    def record(gid, eid, start, end):
        m = grouping.Member(id=eid, device="a", start_ms=start, end_ms=end, has_barometer=True)
        return store.GroupRecord(group=grouping.ExperimentGroup(id=gid, members=[m],
                                                                start_ms=start, end_ms=end))
    before = record("ga", 11, T0, T0 + 150_000)           # ends on the ground floor (PROFILE)
    ride = store.GtRide(start_ms=T0 + 100_000, end_ms=T0 + 115_000, direction="down",
                        height_m=-9.0, from_floor="Floor 3", to_floor="Ground Floor", phones=1,
                        agree=1, intervals={"11": [T0 + 100_000, T0 + 115_000]})
    summary = store.GtSummary(snapped=True, rides=[ride])
    after = record("gb", 12, T0 + 145_000, T0 + 300_000)  # began 5 s before ga ended
    now = _barometer().iloc[-10:]                          # standing on the ground floor
    chained = pipeline._previousFloor(after, (before, summary), {12: now}, FLOORS, None,
                                      lambda eid: _barometer())
    assert chained is not None and chained[0] == "Ground Floor"
    early = record("gc", 13, T0 + 110_000, T0 + 300_000)  # began during that last ride
    during = _barometer().iloc[220:]
    assert pipeline._previousFloor(early, (before, summary), {13: during}, FLOORS, None,
                                   lambda eid: _barometer()) is None


def test_a_ride_with_no_floor_near_takes_the_barometers_height():
    # up 11 m from the ground: the nearest floor (Floor 3, +9, the top) is 2 m away
    t = np.arange(0, 60, 0.5)
    altitude = np.interp(t, [0, 20, 30, 60], [0, 0, 11.0, 11.0])
    baro = pd.DataFrame({"timestamp_ms": (T0 + t * 1000).astype("int64"),
                         "pressure": 1013.25 * (1.0 - altitude / (288.15 / 0.0065)) ** 5.255})
    m = grouping.Member(id=11, device="a", start_ms=T0, end_ms=T0 + 60_000, has_barometer=True)
    group = grouping.ExperimentGroup(id="gy", members=[m], start_ms=T0, end_ms=T0 + 60_000)
    line = gtm.lineUp({11: [PhoneRide(T0 + 20_000, T0 + 30_000, "up", 11.0)]})
    summary, frames = gtm.buildGt(group, {11: baro}, floors=FLOORS, startFloor="Ground Floor",
                                  line=line)
    [ride] = summary.rides
    assert summary.snapped and not ride.floor_match and ride.flagged
    assert ride.height_m == pytest.approx(11.0, abs=0.05)
    assert "barometer Δh (no floor within 1.5 m" in frames[11]["description"].iloc[0]
    assert frames[11]["height_diff_m"].iloc[0] == pytest.approx(11.0, abs=0.05)


def test_a_walk_with_no_position_takes_the_nearest_walks_temperature():
    pipeline.runGroup(pd.DataFrame([_row(11, "a", T0, 3), _row(12, "b", T0 + 60 * MIN, 3)]))
    near, lost = sorted(store.allGroups(), key=lambda r: r.group.start_ms)
    near.temperature = store.Temperature(value_c=21.5, source=weather.SOURCE)
    store.saveGroup(near)
    pipeline.runWeather([lost], all_=store.allGroups(), fetch=_archive([]))
    lost = store.loadGroup(lost.id)
    assert lost.temperature.value_c == 21.5 and lost.status["weather"] == "flagged"
    assert lost.temperature.source == f"nearest walk {near.id}"


def test_rides_listed_by_hand_are_left_out():
    line = gtm.lineUp({11: _phone(0), 12: _phone(2000)})
    at = gtm._clock(T0 + 62_000)                         # inside the second ride
    line = gtm.dropListedRides(line, [store.SkipRide(at=at, reason="stairs")])
    assert [c.direction for c in line.clusters] == ["up", "down"] and len(line.clusters) == 2
    assert line.dropped[-1].endswith("listed by hand: stairs")
    assert gtm.dropListedRides(line, []) is line and len(line.clusters) == 2
    with pytest.raises(ValueError):
        store.SkipRide(at="25:00:00", reason="x")
    assert store.SkipRide(at="9:05:07", reason="x").at == "09:05:07"


def _mergedBarometer(shift_ms: int) -> pd.DataFrame:
    """Up 3 m (20-26 s), a 4 s stop, up 6 m (30-40 s)."""
    t = np.arange(0, 70, 0.5)
    altitude = np.interp(t, [0, 20, 26, 30, 40, 70], [0, 0, 3, 3, 9, 9])
    pressure = 1013.25 * (1.0 - altitude / (288.15 / 0.0065)) ** 5.255
    return pd.DataFrame({"timestamp_ms": (T0 + shift_ms + t * 1000).astype("int64"),
                         "pressure": pressure})


def test_a_ride_listed_by_hand_is_split_at_its_stop():
    # every phone's segmentor merged the two rides into one up 9 m (20-40 s)
    found = {eid: [PhoneRide(T0 + shift + 20_000, T0 + shift + 40_000, "up", 9.0)]
             for eid, shift in ((11, 0), (12, 2000))}
    barometers = {11: _mergedBarometer(0), 12: _mergedBarometer(2000)}
    line = gtm.lineUp(found, barometers=barometers)
    assert len(line.clusters) == 1
    split = store.SplitRide(at_ms=T0 + 2000 + 28_000, experiment=12, stop_s=4, reason="stop")
    line = gtm.splitListedRides(line, [split], barometers)
    assert [c.direction for c in line.clusters] == ["up", "up"]
    first, second = line.clusters
    assert first.end == pytest.approx(T0 + 26_000) and second.start == pytest.approx(T0 + 30_000)
    assert first.rides[12].end_ms == pytest.approx(T0 + 2000 + 26_000)     # its own clock
    assert first.rides[11].height_m == pytest.approx(3.0, abs=0.1)
    assert second.rides[12].height_m == pytest.approx(6.0, abs=0.1)
    # a split through no ride is noted and changes nothing
    stray = store.SplitRide(at_ms=T0 + 60_000, experiment=11, reason="x")
    line = gtm.splitListedRides(line, [stray], barometers)
    assert len(line.clusters) == 2 and "no ride runs through it" in line.dropped[-1]
    assert gtm.splitListedRides(line, [], barometers) is line
    with pytest.raises(ValueError):
        store.SplitRide(at_ms=T0, experiment=11, stop_s=0, reason="x")


def test_split_ride_is_stored_with_the_group():
    pipeline.runGroup(pd.DataFrame([_row(11, "a", T0, 3), _row(12, "b", T0, 3)]))
    gid = store.allGroups()[0].id
    pipeline.addSplitRide(gid, T0 + 28_000, 11, "two rides", stopS=5)
    record = pipeline.addSplitRide(gid, T0 + 29_000, 11, "two rides, 4 s stop", stopS=4)
    assert [(k.at_ms, k.stop_s, k.reason) for k in store.loadGroup(gid).split_rides] == [
        (T0 + 29_000, 4.0, "two rides, 4 s stop")]               # within 2 s: replaced
    with pytest.raises(ValueError):
        pipeline.addSplitRide(gid, T0, 99, "not in the group")
    with pytest.raises(ValueError):
        pipeline.addSplitRide(gid, T0, 11, " ")
    assert record.log[-1].endswith("two rides, 4 s stop")


def test_a_start_floor_given_by_hand():
    pipeline.runGroup(pd.DataFrame([_row(11, "a", T0, 3), _row(12, "b", T0, 3)]))
    gid = store.allGroups()[0].id
    pipeline.setStartFloor(gid, " Basement 1 ", "entered from the street")
    assert store.loadGroup(gid).start_floor == "Basement 1"
    pipeline.setStartFloor(gid, "", "back to the inferred one")
    assert store.loadGroup(gid).start_floor is None
    with pytest.raises(ValueError):
        pipeline.setStartFloor(gid, "Floor 1", "")


def test_skip_ride_is_stored_with_the_group():
    pipeline.runGroup(pd.DataFrame([_row(11, "a", T0, 3), _row(12, "b", T0, 3)]))
    gid = store.allGroups()[0].id
    pipeline.addSkipRide(gid, "14:07:51", "another building")
    record = pipeline.addSkipRide(gid, "14:07:51", "stairs")       # replaces it
    assert [(k.at, k.reason) for k in store.loadGroup(gid).skip_rides] == [("14:07:51", "stairs")]
    with pytest.raises(ValueError):
        pipeline.addSkipRide("g-nope", "14:07:51", "x")
    with pytest.raises(ValueError):
        pipeline.addSkipRide(gid, "14:07:51", " ")
    assert record.log[-1].endswith("stairs")


def test_each_phones_levels_tell_the_elevators_apart(monkeypatch):
    table = pd.DataFrame([_row(11, "a", T0 - 5000, 3.4), _row(12, "b", T0 - 4000, 3.4)])
    pipeline.runGroup(table)
    shifts = {11: 0, 12: 2000}
    monkeypatch.setattr(gtm, "phoneRides", lambda b: _phone(int(b["timestamp_ms"].iloc[0] - T0)))
    noise = {11: 0.0, 12: 0.05}                # not a copy of 11's barometer
    [group] = pipeline.elevatorLevels(store.allGroups(),
                                      sensors=lambda eid: _barometer(shifts[eid], noise[eid]),
                                      gps=lambda eid: None)
    assert [p["experiment"] for p in group["phones"]] == [11, 12]
    for phone in group["phones"]:
        levels = [(r["before_m"], r["after_m"]) for r in phone["rides"]]
        assert levels == [pytest.approx((0, 6), abs=0.1), pytest.approx((6, 9), abs=0.1),
                          pytest.approx((9, 0), abs=0.1)]
        assert phone["first_m"] == pytest.approx(0, abs=0.1)


def test_a_grouped_experiment_shows_its_buildings_plan_and_weather(monkeypatch):
    from pyramidElevatorApp.data.uiData import gramushka, workspace

    pipeline.runGroup(pd.DataFrame([_row(11, "a", T0, 3), _row(12, "b", T0, 3)]))
    record = store.allGroups()[0]
    record.temperature = store.Temperature(value_c=21.5, source="test")
    store.saveGroup(record)
    key = "buildings/bs-x/plans/bs-x-1.pdf"
    (workspace.root() / key).parent.mkdir(parents=True)
    (workspace.root() / key).write_bytes(b"%PDF-1.4 plan")
    pipeline.saveBuildingJson({"id": "bs-x", "groups": [record.id], "plans": [key],
                               "plan": key})
    monkeypatch.setattr(gramushka, "getGramushka", lambda eid, forceUpdate=False: None)
    plan = gramushka.experimentPlan(12)
    assert (plan.path, plan.data, plan.name) == (key, b"%PDF-1.4 plan", "bs-x-1")
    assert gramushka.experimentPlan(99) is None             # not grouped: its own (none)
    facts = store.experimentFacts()
    assert facts[11] == {"group": record.id, "temperature_c": 21.5, "gt_temperature_c": None,
                         "building": "bs-x"}


def test_rides_too_few_phones_saw_or_seen_outdoors_are_dropped():
    # 4 phones: a ride 2 of them saw stays, one only 1 saw is listed as dropped
    found = {11: _phone(0), 12: _phone(0, skip=(1,)), 13: _phone(0, skip=(0, 1)),
             14: _phone(0, skip=(0, 1))}
    line = gtm.lineUp(found)
    assert [len(c.rides) for c in line.clusters] == [2, 4]
    assert len(line.dropped) == 1 and "only 1 of 4 phones" in line.dropped[0]
    # two phones' segmentors merged the first two rides into one: they walk both
    a, b = _phone(0)[:2]
    merged = gtm.PhoneRide(a.start_ms, b.end_ms, "up", a.height_m + b.height_m)
    b = gtm.PhoneRide(b.start_ms, b.end_ms, "up", b.height_m)
    split = {11: [a, b], 12: [a, b], 13: [merged], 14: [merged]}
    line = gtm.lineUp(split)
    assert [sorted(c.rides) for c in line.clusters] == [[11, 12], [11, 12]]
    assert [c.seen for c in line.clusters] == [4, 4]          # 13 and 14 saw both
    assert line.interval(line.clusters[1], 13) == (b.start_ms, b.end_ms)
    # the first ride's GPS moves 60 m: a walk, not an elevator
    walking = _fixes([(s, 31.25 + (s - 20) * 5e-5, 34.79, 5.0) for s in range(20, 31)])
    line = gtm.dropOutdoorRides(gtm.lineUp({11: _phone(0), 12: _phone(0)}), walking)
    assert len(line.clusters) == 2 and "outdoors and moving" in line.dropped[0]
    # standing still, 1 km from the building
    still = _fixes([(s, 31.26, 34.79, 5.0) for s in range(60, 67)])
    line = gtm.dropOutdoorRides(gtm.lineUp({11: _phone(0), 12: _phone(0)}), still,
                                building=(31.25, 34.79))
    assert [c.direction for c in line.clusters] == ["up", "down"]
    assert "from the building" in line.dropped[0]


def test_saving_a_building_merges_and_passes_its_statuses_on():
    pipeline.runGroup(pd.DataFrame([_row(1, "a", T0, 3, legacy=True, location="בית מנצור 1"),
                                    _row(2, "b", T0 + 30 * MIN, 3)]))
    old, new = (r.id for r in store.allGroups())
    pipeline.saveBuildingJson({"id": "b1", "groups": [old], "lat": 32.19, "lon": 34.88,
                               "sources": [{"url": "u1", "result": "r"}],
                               "status": {"locate": "done"}})
    pipeline.saveBuildingJson({"id": "b1", "groups": [new], "status": {"plan": "manual"},
                               "sources": [{"url": "u1", "result": "r"}, {"url": "u2", "result": "x"}]})
    b = store.loadBuilding("b1")
    assert b.groups == [old, new] and [s["url"] for s in b.sources] == ["u1", "u2"]
    assert b.status == {"locate": "done", "plan": "manual"} and b.lat == 32.19
    assert store.loadGroup(new).status["plan"] == "manual"
    assert store.loadGroup(old).status["locate"] == "done"      # placed at its building


# --------------------------------------------------------------------------
# push (to the web app's tables)
# --------------------------------------------------------------------------

def test_push_sends_the_walks_buildings_plans_and_floors():
    import json

    from pyramidElevatorApp.data.experimentGroups import push
    from pyramidElevatorApp.data.uiData.gramushka import Extraction, saveExtraction

    plan1, plan2 = (f"buildings/bs-test-1/plans/bs-test-1-{k}.pdf" for k in (1, 2))
    inBucket = "web-assets/gramushka/buildings/old-lab.pdf"     # an old experiment's plan
    saveExtraction(Extraction(pdf=plan1, floors=FLOORS))
    group = _group3()
    split = group.members[2].model_copy(update={"id": 14})    # one recording, two rows
    group = group.model_copy(update={"members": [*group.members, split]})
    record = store.GroupRecord(
        group=group, building="bs-test-1", status={"gt": "done"}, flags=["start_floor_best"],
        location=store.Location(position=store.Position(lat=31.25, lon=34.79, source="gps_entry"),
                                started_outdoors=True, site="s1"),
        temperature=store.Temperature(value_c=21.0, source="Open-Meteo"),
        gt=store.GtSummary(plan=plan1, temperature_c=23.0, start_floor="Ground Floor",
                           start_floor_source="given", reference=11,
                           offsets_ms={"11": 0, "12": 2000}))
    building = store.Building(id="bs-test-1", name="Test 1", plans=[plan1, plan2, inBucket],
                              plan=plan1, status={"plan": "done"})
    upserts, uploads, deletes = {}, [], []
    counts = push.pushAll([record], [building],
                          upsert=lambda key, rows, conflict: upserts.__setitem__(key, (rows, conflict)),
                          upload=lambda path, data, kind: uploads.append(path) or "uploaded",
                          delete=lambda key, column, keep: deletes.append((key, column, keep)),
                          readPdf=lambda key: b"%PDF-1.4", log=lambda line: None)
    # rows of an earlier push that are gone now: members first, buildings last
    assert [(k, c) for k, c, _ in deletes] == [("GROUP_MEMBERS_TABLE", "session_id"),
                                                ("GROUPS_TABLE", "id"), ("PLANS_TABLE", "path"),
                                                ("BUILDINGS_TABLE", "id")]
    assert deletes[0][2] == [11, 12, 13, 14] and deletes[1][2] == ["gx"]
    assert uploads == ["web-assets/gramushka/buildings/bs-test-1-1.pdf",
                       "web-assets/gramushka/buildings/bs-test-1-2.pdf"]
    # each table after the one it refers to
    assert list(upserts) == ["BUILDINGS_TABLE", "PLANS_TABLE", "GROUPS_TABLE", "GROUP_MEMBERS_TABLE"]
    assert counts["uploaded"] == 2 and counts["GROUP_MEMBERS_TABLE"] == 4
    plans = upserts["PLANS_TABLE"][0]
    assert [p["used"] for p in plans] == [True, False, False]
    assert plans[2]["path"] == inBucket                    # kept, not uploaded again
    assert plans[0]["floors"][0] == {"name": "Basement", "elevation_m": -3.0, "page": None, "note": ""}
    assert plans[1]["floors"] is None
    walk = upserts["GROUPS_TABLE"][0][0]
    assert walk["plan_path"] == "web-assets/gramushka/buildings/bs-test-1-1.pdf"
    assert (walk["temperature_c"], walk["weather_c"]) == (23.0, 21.0)
    assert (walk["lat"], walk["started_outdoors"], walk["gt_status"]) == (31.25, True, "done")
    assert walk["flags"] == ["start_floor_best"] and walk["data"]["group"]["id"] == "gx"
    assert walk["ride_count"] == 0
    members = {m["session_id"]: m for m in upserts["GROUP_MEMBERS_TABLE"][0]}
    assert members[11]["is_reference"] and not members[12]["is_reference"]
    assert (members[12]["clock_offset_ms"], members[13]["clock_offset_ms"]) == (2000, None)
    assert (members[13]["duplicate_of"], members[14]["duplicate_of"], members[11]["duplicate_of"]) \
        == (14, 13, None)
    json.dumps({k: v[0] for k, v in upserts.items()})          # what goes over the wire


def test_a_split_upload_row_takes_its_twins_clock_and_agree_never_tops_phones():
    group = _group3()
    twin = group.members[1].model_copy(update={"id": 14, "has_barometer": False})   # 12's twin
    group = group.model_copy(update={"members": [*group.members, twin]})
    barometers = {11: _barometer(), 12: _barometer(2000), 13: _barometer(0)}
    line = gtm.lineUp({11: _phone(0), 12: _phone(2000), 13: _phone(0, skip=(0,))})
    summary, frames = gtm.buildGt(group, barometers, floors=None, startFloor=None, line=line)
    assert summary.offsets_ms["14"] == summary.offsets_ms["12"] == 2000
    assert frames[14]["start_ms"].tolist() == frames[12]["start_ms"].tolist()
    assert all(r.agree <= r.phones for r in summary.rides)
    assert summary.rides[0].phones == 3          # 13's barometer gives the first ride's height too
