"""The steps run over the groups: group, locate, weather, gt; and what the
agents read and write (a site's groups, a building's ride heights, a
building, an extraction).

Every step can be run again: a group whose step is done is skipped unless
``redo``. Every outcome goes to the group's log and to the run log
(:func:`.store.logRun`), which the skills learn from.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
import pandas as pd

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import (
    getExperiments, getGps, getGt, getSensors,
)
from pyramidElevatorApp.data.uiData import gt as uiGt
from pyramidElevatorApp.data.uiData.gramushka import Extraction, loadExtraction, saveExtraction

from pyramidElevatorDist.physics import pressure_to_altitude

from . import groundTruth, location, store, weather
from .grouping import TIMEZONE, ExperimentGroup, groupRecordings
from .store import Building, GroupRecord, Location, Temperature

__all__ = [
    "TYPED_KEYS", "runGroup", "runLocate", "runWeather", "runGt", "statusTable",
    "siteInput", "rideHeights", "elevatorLevels", "checkFloors", "addSkipRide", "setStartFloor",
    "saveBuildingJson", "saveExtractionJson",
    "compareWithOld", "select",
]

log = logging.getLogger(__name__)

#: The old experiments' typed fields kept in ``GroupRecord.typed``.
TYPED_KEYS = ("exp_name", "location", "start_floor", "temperature_c",
              "gramushka_path", "experiment_type", "description")


def _local(ms: float) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").tz_convert(TIMEZONE).strftime("%Y-%m-%d %H:%M:%S")


def select(records: list[GroupRecord], *, group: str | None = None,
           site: str | None = None, building: str | None = None) -> list[GroupRecord]:
    """The groups a step runs on: one group, a site's or a building's (all
    when none is given)."""
    if group:
        records = [r for r in records if r.id == group]
    if site:
        records = [r for r in records if r.location and r.location.site == site]
    if building:
        b = store.loadBuilding(building)
        ids = set(b.groups) if b else set()
        records = [r for r in records if r.id in ids or r.building == building]
    return records


# --------------------------------------------------------------------------
# group
# --------------------------------------------------------------------------

def runGroup(experiments: pd.DataFrame | None = None) -> list[GroupRecord]:
    """Group the recordings and store the groups; a group whose recordings
    didn't change keeps what was worked out for it."""
    table = getExperiments() if experiments is None else experiments
    settings = {int(r["id"]): (r.get("recording_settings") or {})
                for r in table.to_dict("records")}
    records = []
    for group in groupRecordings(table):
        old = store.loadGroup(group.id)
        if old is not None and old.group.ids == group.ids:
            old.group = group
            record = old
        else:
            record = GroupRecord(group=group, flags=list(group.flags))
        for flag in group.flags:
            record.flag(flag)
        if group.legacy:
            typed = settings.get(group.members[0].id) or {}
            record.typed = {k: typed.get(k) for k in TYPED_KEYS if typed.get(k) is not None}
        record.status.setdefault("group", "done")
        store.saveGroup(record)
        records.append(record)
    store.saveIndex(records)
    store.logRun("group", "all", "done", f"{len(records)} groups from {len(table)} recordings")
    return records


# --------------------------------------------------------------------------
# locate
# --------------------------------------------------------------------------

def runLocate(records: list[GroupRecord], *, redo: bool = False,
              gps: Callable[[int], pd.DataFrame | None] = getGps,
              workers: int = 8) -> list[GroupRecord]:
    """Each group's position (:mod:`.location`), then positions for the
    groups without GPS from their neighbours, then the sites."""
    todo = [r for r in records if redo or r.status.get("locate") not in ("done", "flagged")]
    ids = [m.id for r in todo for m in r.group.members if m.has_gps]
    fetched: dict[int, pd.DataFrame | None] = {}
    errors: dict[int, str] = {}

    def one(eid: int) -> None:
        try:
            fetched[eid] = gps(eid)
        except Exception as e:  # a missing / unreadable file: logged, the rest go on
            errors[eid] = f"{type(e).__name__}: {e}"
            fetched[eid] = None

    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(one, ids))

    for record in todo:
        group = record.group
        if group.legacy:
            text = str(record.typed.get("location") or "")
            position = location.typedPosition(text)
            record.location = Location(position=position, text=text)
        else:
            fixes = location.groupFixes(group, lambda eid: fetched.get(eid))
            record.location = location.locate(group, fixes)
        for m in group.members:
            if m.id in errors:
                record.note("locate", f"GPS of {m.id}: {errors[m.id]}")
                store.logRun("locate", record.id, "failed", f"GPS of {m.id}: {errors[m.id]}")

    borrowed = set(location.borrowFromNeighbours(records))
    sites = location.assignSites(records, store.loadSites())
    store.saveSites(sites)

    for record in todo + [r for r in records if r.id in borrowed and r not in todo]:
        loc = record.location or Location()
        if loc.position is None:
            status = "pending" if record.group.legacy else "failed"
            why = ("typed location is a name: the locate agent geocodes it"
                   if record.group.legacy else "no accurate GPS fix and no neighbour")
            if not record.group.legacy:
                record.flag("no_location")
        else:
            status = "flagged" if loc.position.source.startswith("neighbour") else "done"
            why = (f"{loc.position.source} {loc.position.lat:.5f}, {loc.position.lon:.5f} "
                   f"site {loc.site} ({loc.fixes} fixes"
                   + (", started outdoors" if loc.started_outdoors else "") + ")")
        record.status["locate"] = status
        record.note("locate", why)
        store.logRun("locate", record.id, status, why)
        store.saveGroup(record)
    return records


def siteInput(siteId: str, records: list[GroupRecord]) -> dict[str, Any]:
    """What the locate agent gets for a site: its position and its groups."""
    sites = store.loadSites()
    site = sites.get(siteId)
    if site is None:
        raise KeyError(f"no site {siteId!r}; known: {sorted(sites)}")
    groups = []
    for r in records:
        if r.location is None or r.location.site != siteId:
            continue
        p = r.location.position
        groups.append({
            "group": r.id, "start": _local(r.group.start_ms), "end": _local(r.group.end_ms),
            "phones": len(r.group.members), "experiments": r.group.ids,
            "position": {"lat": round(p.lat, 6), "lon": round(p.lon, 6),
                         "source": p.source, "fixes": p.fixes, "note": p.note} if p else None,
            "started_outdoors": r.location.started_outdoors,
            "typed": r.typed or None,
        })
    return {"site": siteId, "lat": site["lat"], "lon": site["lon"], "groups": groups}


# --------------------------------------------------------------------------
# weather
# --------------------------------------------------------------------------

def _position(record: GroupRecord) -> tuple[float, float, str] | None:
    if record.location and record.location.position:
        p = record.location.position
        return p.lat, p.lon, p.source
    building = store.buildingOfGroup(record)
    if building and building.lat is not None and building.lon is not None:
        return building.lat, building.lon, "building"
    return None


#: A group with no position takes the temperature of the nearest walk with
#: one on the same day, within this long (ms) of it.
NEAREST_TEMPERATURE_MS = 3 * 3_600_000


def _nearestTemperature(record: GroupRecord, records: list[GroupRecord]):
    """``(group id, Temperature)`` of the walk nearest in time to ``record``
    that day (within :data:`NEAREST_TEMPERATURE_MS`) with a weather
    temperature of its own, else ``None``."""
    mid = (record.group.start_ms + record.group.end_ms) / 2
    best = None
    for other in records:
        t = other.temperature
        if (other.id == record.id or t is None or t.value_c is None
                or t.source != weather.SOURCE):
            continue
        gap = abs((other.group.start_ms + other.group.end_ms) / 2 - mid)
        if gap <= NEAREST_TEMPERATURE_MS and (best is None or gap < best[0]):
            best = (gap, other)
    if best is None:
        return None
    other = best[1]
    return other.id, other.temperature.model_copy(update={"source": f"nearest walk {other.id}"})


def runWeather(records: list[GroupRecord], *, redo: bool = False,
               fetch: Callable[[dict], dict] | None = None,
               all_: list[GroupRecord] | None = None) -> list[GroupRecord]:
    """Each located group's temperature (:mod:`.weather`); a group with no
    position takes the nearest same-day walk's (from ``all_``, default
    ``records``)."""
    for record in records:
        if not redo and record.status.get("weather") == "done":
            continue
        where = _position(record)
        typed = record.typed.get("temperature_c")
        if where is None:
            near = _nearestTemperature(record, all_ if all_ is not None else records)
            if near is not None:
                source, temperature = near
                record.temperature = temperature
                record.status["weather"] = "flagged"
                why = (f"no position: {temperature.value_c} °C, the temperature of {source}, "
                       f"the nearest walk that day")
                record.note("weather", why)
                store.logRun("weather", record.id, "flagged", why)
            else:
                record.status["weather"] = "pending"
                record.note("weather", "no position yet")
                store.logRun("weather", record.id, "skipped", "no position yet")
            store.saveGroup(record)
            continue
        lat, lon, source = where
        # a phone clock that is off (by years, on some old phones): the real time
        clock = (record.location.clock_offset_ms if record.location else None) or 0
        try:
            kwargs = {"fetch": fetch} if fetch is not None else {}
            temperature = weather.temperatureAt(lat, lon, record.group.start_ms + clock,
                                                record.group.end_ms + clock, **kwargs)
        except weather.WeatherError as e:
            record.status["weather"] = "failed"
            record.note("weather", str(e))
            store.logRun("weather", record.id, "failed", str(e))
            store.saveGroup(record)
            continue
        temperature.typed_c = float(typed) if typed is not None else None
        record.temperature = temperature
        record.status["weather"] = "done"
        why = (f"{temperature.value_c} °C ({temperature.min_c}–{temperature.max_c}) at "
               f"{temperature.lat}, {temperature.lon} from the {source} position"
               + (f"; the phones' clock is {clock / 86_400_000:+.1f} days off: the real "
                  f"time used" if clock else "")
               + (f"; typed {typed} °C" if typed is not None else ""))
        record.note("weather", why)
        store.logRun("weather", record.id, "done", why)
        store.saveGroup(record)
    return records


# --------------------------------------------------------------------------
# gt
# --------------------------------------------------------------------------

def _barometers(group: ExperimentGroup,
                sensors: Callable[[int], pd.DataFrame | None]) -> tuple[dict[int, pd.DataFrame | None], list[str]]:
    out, problems = {}, []
    for m in group.members:
        if not m.has_barometer:
            continue
        try:
            frame = sensors(m.id)
        except Exception as e:  # logged; the other phones still count
            problems.append(f"barometer of {m.id}: {type(e).__name__}: {e}")
            continue
        if frame is None or not len(frame):
            problems.append(f"barometer of {m.id} is empty")
            continue
        out[m.id] = frame
    return out, problems


def _barometer(eid: int) -> pd.DataFrame | None:
    return getSensors(eid, sensors=("barometer",))["barometer"]


def _gps(eid: int) -> pd.DataFrame | None:
    return getGps(eid)


def _temperature(record: GroupRecord) -> float | None:
    if record.temperature and record.temperature.value_c is not None:
        return record.temperature.value_c
    typed = record.typed.get("temperature_c")
    return float(typed) if typed is not None else None


def _buildingPoint(record: GroupRecord, building: Building | None) -> tuple[float, float] | None:
    if building is not None and building.lat is not None and building.lon is not None:
        return building.lat, building.lon
    if record.location and record.location.position:
        return record.location.position.lat, record.location.position.lon
    return None


def _lineUp(record: GroupRecord, barometers: dict[int, pd.DataFrame | None],
            building: Building | None,
            gps: Callable[[int], pd.DataFrame | None]) -> groundTruth.LineUp | None:
    """The group's rides lined up, without the outdoor ones. A recording
    whose barometer copies another's isn't a phone of its own: it leaves
    ``barometers`` and takes its original's rides, shifted."""
    copies = groundTruth.duplicateStreams(barometers)
    for copy, (original, shift) in copies.items():
        del barometers[copy]
        record.flag("duplicate_sensor_data")
        record.note("gt", f"recording {copy}'s barometer is a copy of {original}'s "
                          f"(shifted {shift / 1000:+.2f} s): counted as one phone")
    devices = {m.device for m in record.group.members if m.id in barometers}
    line = groundTruth.lineUp({eid: groundTruth.phoneRides(b) for eid, b in barometers.items()},
                              phones=len(devices), barometers=barometers)
    if line is not None:
        for copy, (original, shift) in copies.items():
            line.offsets[copy] = line.offsets.get(original, 0) + shift
    try:
        fixes = location.groupFixes(record.group, gps)
    except Exception as e:  # no GPS check then; noted
        record.note("gt", f"GPS unreadable for the outdoor check: {type(e).__name__}: {e}")
        fixes = None
    line = groundTruth.dropOutdoorRides(line, fixes, _buildingPoint(record, building))
    line = groundTruth.splitListedRides(line, record.split_rides, barometers)
    return groundTruth.dropListedRides(line, record.skip_rides)


def setStartFloor(groupId: str, floor: str | None, reason: str) -> GroupRecord:
    """Give the group's start floor by hand (it beats every inferred one), or
    clear it with ``None`` / ``""``. Raises ``ValueError`` for an unknown
    group or a missing reason."""
    record = store.loadGroup(groupId)
    if record is None:
        raise ValueError(f"there is no group {groupId!r}")
    if not reason.strip():
        raise ValueError("give the reason")
    record.start_floor = floor.strip() if floor and floor.strip() else None
    record.note("gt", (f"start floor set to {record.start_floor}" if record.start_floor
                       else "start floor cleared") + f": {reason.strip()}")
    store.saveGroup(record)
    return record


def addSkipRide(groupId: str, at: str, reason: str) -> GroupRecord:
    """List a ride of the group for the GT to leave out (see
    :class:`store.SkipRide`); listing the same time again replaces its
    reason. Raises ``ValueError`` for an unknown group or a bad time."""
    record = store.loadGroup(groupId)
    if record is None:
        raise ValueError(f"there is no group {groupId!r}")
    if not reason.strip():
        raise ValueError("give the reason")
    skip = store.SkipRide(at=at, reason=reason.strip())
    record.skip_rides = [k for k in record.skip_rides if k.at != skip.at] + [skip]
    record.note("gt", f"ride at {skip.at} to be left out: {skip.reason}")
    store.saveGroup(record)
    return record


def addSplitRide(groupId: str, atMs: int, experiment: int, reason: str,
                 stopS: float = 4.0) -> GroupRecord:
    """List a ride of the group for the GT to cut in two (see
    :class:`store.SplitRide`): ``atMs`` is the middle of the stop on
    recording ``experiment``'s clock. Listing a stop within 2 s of a listed
    one replaces it. Raises ``ValueError`` for an unknown group, a
    recording not in it, or no reason."""
    record = store.loadGroup(groupId)
    if record is None:
        raise ValueError(f"there is no group {groupId!r}")
    if int(experiment) not in {m.id for m in record.group.members}:
        raise ValueError(f"recording {experiment} is not in group {groupId}")
    if not reason.strip():
        raise ValueError("give the reason")
    split = store.SplitRide(at_ms=int(atMs), experiment=int(experiment), stop_s=stopS,
                            reason=reason.strip())
    record.split_rides = [s for s in record.split_rides
                          if not (s.experiment == split.experiment
                                  and abs(s.at_ms - split.at_ms) <= 2000)] + [split]
    record.note("gt", f"ride through {split.at} to be split in two: {split.reason}")
    store.saveGroup(record)
    return record


#: A group starts where the previous walk in its building ended when it
#: began within this long (ms) after it, and the phones' barometers moved
#: in between to within this (m) of a floor.
CHAIN_GAP_MS = 20 * 60_000
CHAIN_SNAP_M = 1.0
#: Back-to-back walks overlap: one phone starts its next recording before
#: another stops the last one. A walk may begin this long (ms) before the
#: previous one ended and still start where it ended.
CHAIN_OVERLAP_MS = 2 * 60_000


def _previousFloor(record: GroupRecord, previous: tuple[GroupRecord, Any] | None,
                   barometers: dict[int, pd.DataFrame | None],
                   floors: list | None, temperature: float | None,
                   sensors: Callable[[int], pd.DataFrame | None]) -> tuple[str, str] | None:
    """The floor this group started on, from where the previous walk in the
    building ended: its last ride's floor plus what the same phones'
    barometers moved from after that ride to this recording's start;
    ``(floor, note)``, or ``None``."""
    if previous is None or not floors:
        return None
    before, summary = previous
    gap = record.group.start_ms - before.group.end_ms
    if (summary is None or not summary.rides or not summary.snapped
            or not -CHAIN_OVERLAP_MS <= gap <= CHAIN_GAP_MS):
        return None
    last = summary.rides[-1]
    start = next((f for f in floors if f.name == last.to_floor), None)
    if start is None:
        return None
    earlier = {m.device: m.id for m in before.group.members}
    moves = []
    for m in record.group.members:
        now_, then = barometers.get(m.id), earlier.get(m.device)
        if now_ is None or not len(now_) or then is None or str(then) not in last.intervals:
            continue
        old = sensors(then)
        if old is None or not len(old):
            continue
        end = last.intervals[str(then)][1]
        tOld = old["timestamp_ms"].to_numpy(dtype=float)
        after = old["pressure"].to_numpy(dtype=float)[(tOld > end + 500) & (tOld <= end + 3000)]
        tNow = now_["timestamp_ms"].to_numpy(dtype=float)
        if tNow[0] < end + 500:            # this recording began before that ride ended
            continue
        first = now_["pressure"].to_numpy(dtype=float)[tNow < tNow[0] + 2500]
        if after.size and first.size:
            moves.append(float(pressure_to_altitude(np.array([np.nanmedian(first)]), temperature_c=temperature)[0]
                               - pressure_to_altitude(np.array([np.nanmedian(after)]), temperature_c=temperature)[0]))
    if not moves:
        return None
    move = float(np.median(moves))
    floor = min(floors, key=lambda f: abs(f.elevation_m - (start.elevation_m + move)))
    snap = abs(floor.elevation_m - (start.elevation_m + move))
    if snap > CHAIN_SNAP_M:
        return None
    return floor.name, (f"started where {before.id} ended ({start.name}), "
                        f"{move:+.1f} m since ({len(moves)} phones; {snap:.2f} m off {floor.name})")


def _groupGt(record: GroupRecord, building: Building | None, extraction: Extraction | None,
             sensors: Callable[[int], pd.DataFrame | None],
             gps: Callable[[int], pd.DataFrame | None],
             previous: tuple[GroupRecord, Any] | None = None):
    """``(summary, frames, start floor, how it was chosen, barometers,
    problems)``. ``previous`` is the walk before it in the building
    (record, GT summary), to start where it ended."""
    barometers, problems = _barometers(record.group, sensors)
    line = _lineUp(record, barometers, building, gps)
    temperature = _temperature(record)
    floors = extraction.floors if extraction else None
    chained = _previousFloor(record, previous, barometers, floors, temperature, sensors)
    startFloor, source = groundTruth.chooseStartFloor(
        floors, given=record.start_floor, typed=record.typed.get("start_floor"),
        startedOutdoors=record.location.started_outdoors if record.location else None,
        previous=chained[0] if chained else None,
        line=line, barometers=barometers, temperatureC=temperature)
    used, why = groundTruth.fitTemperature(line, barometers, floors, startFloor, temperature)
    if groundTruth.dropMinorityRides(line, barometers, floors, startFloor, used):
        if source == "best fit":   # chosen with the dropped rides in: choose again
            startFloor, source = groundTruth.chooseStartFloor(
                floors, given=None, typed=None, startedOutdoors=None, line=line,
                barometers=barometers, temperatureC=temperature)
        used, why = groundTruth.fitTemperature(line, barometers, floors, startFloor, temperature)
    summary, frames = groundTruth.buildGt(
        record.group, barometers, floors=floors, startFloor=startFloor,
        startFloorSource=source, temperatureC=used,
        building=building.id if building else None,
        plan=building.plan if building else None, line=line)
    if used != temperature:
        summary.notes.append(f"temperature {why}")
    if source == "previous walk" and chained:
        summary.notes.append(chained[1])
    return summary, frames, startFloor, source, barometers, problems


def rideHeights(records: list[GroupRecord],
                sensors: Callable[[int], pd.DataFrame | None] = _barometer,
                gps: Callable[[int], pd.DataFrame | None] = _gps) -> list[dict]:
    """Each group's barometer rides (the phones' median Δh, not snapped):
    what the floors agent checks its floor levels against. ``height_m`` is
    at the standard 15 °C; ``height_at_temperature_m`` is scaled to the
    group's temperature, as the GT's walk does. The rides the GT leaves out
    (too few phones, outdoors) are listed under ``dropped``."""
    out = []
    for record in records:
        building = store.buildingOfGroup(record)
        barometers, problems = _barometers(record.group, sensors)
        line = _lineUp(record, barometers, building, gps)
        temperature = _temperature(record)
        scale = (temperature + 273.15) / 288.15 if temperature is not None else 1.0
        rides = []
        for c in (line.clusters if line else []):
            h = float(np.median([r.height_m for r in c.rides.values()]))
            rides.append({"at": _local(c.start)[11:], "direction": c.direction,
                          "height_m": round(h, 2),
                          "height_at_temperature_m": round(h * scale, 2),
                          "phones": len(c.rides)})
        out.append({"group": record.id, "start": _local(record.group.start_ms),
                    "temperature_c": temperature,
                    "started_outdoors": record.location.started_outdoors if record.location else None,
                    "typed_start_floor": record.typed.get("start_floor"),
                    "rides": rides, "dropped": line.dropped if line else [],
                    "problems": problems})
    return out


def elevatorLevels(records: list[GroupRecord],
                   sensors: Callable[[int], pd.DataFrame | None] = _barometer,
                   gps: Callable[[int], pd.DataFrame | None] = _gps) -> list[dict]:
    """Each group's floor levels as each phone's barometer saw them: the
    absolute ISA altitude (15 °C, m) just before and just after every ride
    (medians of 2.5 s, as the GT's heights), and over the recording's first
    and last 10 s. The same phone's levels in back-to-back groups tell
    whether they rode the same elevator, where positions can't tell the
    buildings apart (a campus): its offsets hold to about 0.3 m over a day,
    while the weather moves them by metres from day to day. A recording
    whose barometer copies another's is left out."""
    from pyramidElevatorApp.data.uiData.gramushka import LEVEL_GUARD_MS, LEVEL_MS
    out = []
    for record in records:
        building = store.buildingOfGroup(record)
        barometers, problems = _barometers(record.group, sensors)
        line = _lineUp(record, barometers, building, gps)    # drops the copies
        members = {m.id: m for m in record.group.members}
        phones = []
        for eid, frame in barometers.items():
            t = frame["timestamp_ms"].to_numpy(dtype=float)
            p = frame["pressure"].to_numpy(dtype=float)
            ok = np.isfinite(p) & np.isfinite(t)

            def level(a: float, b: float) -> float | None:
                chosen = p[(t >= a) & (t < b) & ok]
                return round(float(np.median(pressure_to_altitude(chosen))), 2) if chosen.size else None

            g, w = LEVEL_GUARD_MS, LEVEL_MS
            rides = []
            for c in (line.clusters if line else []):
                s, e = line.interval(c, eid)
                rides.append({"at": _local(c.start)[11:], "direction": c.direction,
                              "before_m": level(s - g - w, s - g),
                              "after_m": level(e + g, e + g + w)})
            m = members[eid]
            phones.append({"experiment": eid, "device": m.device, "model": m.device_model,
                           "first_m": level(t[ok].min(), t[ok].min() + 10_000) if ok.any() else None,
                           "last_m": level(t[ok].max() - 10_000, t[ok].max() + 1) if ok.any() else None,
                           "rides": rides})
        out.append({"group": record.id, "start": _local(record.group.start_ms),
                     "phones": phones, "problems": problems})
    return out


def checkFloors(records: list[GroupRecord], extraction: Extraction,
                sensors: Callable[[int], pd.DataFrame | None] = _barometer,
                gps: Callable[[int], pd.DataFrame | None] = _gps,
                withinM: float = 0.7) -> dict[str, Any]:
    """How well the floors fit the groups' rides, the way the GT will use
    them (a dry run of :func:`runGt`: nothing is saved): per group, the
    walk from its start floor, and the share of rides that land within
    ``withinM`` of a floor."""
    groups, total, fit = [], 0, 0
    previous: dict[str, tuple[GroupRecord, Any]] = {}
    for record in sorted(records, key=lambda r: r.group.start_ms):
        building = store.buildingOfGroup(record)
        key = building.id if building else ""
        summary, _, startFloor, source, _, problems = _groupGt(
            record, building, extraction, sensors, gps, previous.get(key))
        previous[key] = (record, summary)
        rides = [{"at": _local(r.start_ms)[11:], "from": r.from_floor, "to": r.to_floor,
                  "height_m": r.height_m, "snap_m": r.snap_m, "agree": f"{r.agree}/{r.phones}"}
                 for r in summary.rides]
        ok = sum(1 for r in summary.rides if r.snap_m is not None and r.snap_m <= withinM)
        total += len(summary.rides)
        fit += ok
        groups.append({"group": record.id, "start_floor": startFloor, "start_floor_source": source,
                       "rides": rides, "fit": ok, "dropped": summary.dropped,
                       "notes": summary.notes + problems})
    return {"within_m": withinM, "rides": total, "fit": fit,
            "share": round(fit / total, 3) if total else None, "groups": groups}


def runGt(records: list[GroupRecord], *, redo: bool = False, relative: bool = False,
          sensors: Callable[[int], pd.DataFrame | None] = _barometer,
          gps: Callable[[int], pd.DataFrame | None] = _gps) -> list[GroupRecord]:
    """Each group's GT (:mod:`.groundTruth`), saved as every recording's
    local GT edit (``uiData.gt.saveLocal``: the UI shows it; only its Push
    button sends it to Supabase). A group without floors waits, unless
    ``relative`` (heights not snapped)."""
    previous: dict[str, tuple[GroupRecord, Any]] = {}
    for record in sorted(records, key=lambda r: r.group.start_ms):
        building = store.buildingOfGroup(record)
        key = building.id if building else ""
        if not redo and record.status.get("gt") in ("done", "flagged"):
            previous[key] = (record, record.gt)
            continue
        extraction = loadExtraction(building.plan) if building and building.plan else None
        if extraction is None and not relative:
            why = ("no building yet" if building is None else
                   "the building has no plan yet" if not building.plan else
                   "the plan's floors aren't extracted yet")
            record.status["gt"] = "pending"
            record.note("gt", why)
            store.logRun("gt", record.id, "skipped", why)
            store.saveGroup(record)
            continue
        summary, frames, startFloor, source, barometers, problems = _groupGt(
            record, building, extraction, sensors, gps, previous.get(key))
        previous[key] = (record, summary)
        for p in problems:
            record.note("gt", p)
            store.logRun("gt", record.id, "warning", p)
        record.gt = summary
        if not summary.rides:
            record.status["gt"] = "failed"
            why = "; ".join(summary.notes) or "no rides"
            record.note("gt", why)
            store.logRun("gt", record.id, "failed", why)
            store.saveGroup(record)
            continue
        for eid, frame in frames.items():
            if len(frame):
                uiGt.saveLocal(eid, frame)
        flagged = [r for r in summary.rides if r.flagged]
        reasons = []
        if not summary.snapped:
            reasons.append("heights not snapped")
            record.flag("gt_not_snapped")
        if source in ("best fit", "entrance (assumed)", "unknown"):
            reasons.append(f"start floor: {source}")
            record.flag("start_floor_" + source.split()[0].replace("(", ""))
        if flagged:
            reasons.append(f"{len(flagged)} rides to check")
        status = "flagged" if reasons else "done"
        why = (f"{len(summary.rides)} rides from {startFloor or 'an unknown floor'} ({source}), "
               f"{len(summary.dropped)} dropped, {len(barometers)} barometers"
               + (f"; {', '.join(reasons)}" if reasons else ""))
        if record.group.legacy:
            why += "; " + compareWithOld(record, frames)
        record.status["gt"] = status
        record.note("gt", why)
        store.logRun("gt", record.id, status, why)
        store.saveGroup(record)
    return records


def compareWithOld(record: GroupRecord, frames: dict[int, pd.DataFrame]) -> str:
    """The new GT against the old one (Supabase) of an old experiment's
    recordings: rides matched (overlap ≥ 50 %) and how far their Δh are."""
    parts = []
    for eid, new in frames.items():
        try:
            old = getGt(eid)
        except Exception as e:  # no old GT to compare with
            parts.append(f"{eid}: old GT unreadable ({type(e).__name__})")
            continue
        old = old[old["type"].isin(("up", "down"))]
        matched, diffs = 0, []
        for _, o in old.iterrows():
            if not len(new):
                break
            overlap = (np.minimum(new["end_ms"].astype(float), o.end_ms)
                       - np.maximum(new["start_ms"].astype(float), o.start_ms))
            shorter = np.minimum(new["end_ms"].astype(float) - new["start_ms"].astype(float),
                                 o.end_ms - o.start_ms)
            share = overlap / shorter
            k = int(np.argmax(share))
            if share.iloc[k] >= 0.5:
                matched += 1
                diffs.append(abs(float(new["height_diff_m"].iloc[k]) - float(o.height_diff_m)))
        within = sum(d <= 0.5 for d in diffs)
        parts.append(f"{eid}: {len(new)} new / {len(old)} old, {matched} matched, "
                     f"{within} within 0.5 m"
                     + (f", median |Δ| {np.median(diffs):.2f} m" if diffs else ""))
    return "vs old GT: " + "; ".join(parts)


# --------------------------------------------------------------------------
# What the agents write
# --------------------------------------------------------------------------

def _merged(old: Building, new: dict[str, Any]) -> dict[str, Any]:
    """``new`` over ``old``: lists of groups and plans are joined, sources
    added, statuses updated; other fields are replaced when given."""
    out = old.model_dump()
    for key, value in new.items():
        if key in ("groups", "plans"):
            out[key] = list(dict.fromkeys([*out.get(key, []), *value]))
        elif key == "sources":
            seen = {(s.get("url"), s.get("result")) for s in out.get("sources", [])}
            out["sources"] = [*out.get("sources", []),
                              *(s for s in value if (s.get("url"), s.get("result")) not in seen)]
        elif key == "status":
            out["status"] = {**out.get("status", {}), **value}
        elif value is not None and value != "":
            out[key] = value
    return out


def saveBuildingJson(data: dict[str, Any]) -> Building:
    """Validate and store a building (the locate / plan agents' output),
    merged into the stored one with the same id (several agents may write
    it); the groups it lists are pointed at it and take its statuses."""
    old = store.loadBuilding(str(data.get("id", "")))
    building = Building.model_validate(_merged(old, data) if old is not None else data)
    store.saveBuilding(building)
    for gid in building.groups:
        record = store.loadGroup(gid)
        if record is None:
            continue
        record.building = building.id
        record.status["building"] = building.status.get("locate", "done")
        for step in ("plan", "floors"):
            if building.status.get(step):
                record.status[step] = building.status[step]
        if ((record.location is None or record.location.position is None)
                and building.lat is not None and building.lon is not None
                and record.status.get("locate") != "done"):
            record.status["locate"] = "done"
            record.note("locate", f"placed at its building {building.id} "
                                  f"({building.lat:.5f}, {building.lon:.5f})")
        store.saveGroup(record)
    return building


def saveExtractionJson(data: dict[str, Any], buildingId: str | None = None) -> Extraction:
    """Validate and store a plan's floors (the floors agent's output); the
    building, when given, takes the plan as its own."""
    extraction = Extraction.model_validate(data)
    saveExtraction(extraction)
    if buildingId:
        building = store.loadBuilding(buildingId)
        if building is None:
            raise KeyError(f"no building {buildingId!r}")
        building.plan = extraction.pdf
        building.status["floors"] = "done"
        store.saveBuilding(building)
        for gid in building.groups:
            record = store.loadGroup(gid)
            if record is not None:
                record.status["floors"] = "done"
                store.saveGroup(record)
    return extraction


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------

def statusTable(records: list[GroupRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append({
            "group": r.id, "phones": len(r.group.members), "legacy": r.group.legacy,
            "site": r.location.site if r.location else None,
            "building": r.building,
            **{step: r.status.get(step, "") for step in store.STEPS[1:]},
            "°C": r.temperature.value_c if r.temperature else None,
            "rides": len(r.gt.rides) if r.gt else None,
            "flags": ",".join(r.flags),
        })
    return pd.DataFrame(rows)
