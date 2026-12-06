"""The walks (experiment groups, :mod:`pyramidElevatorApp.data.experimentGroups`)
as the UI shows them: the list of every walk, and one walk's view (its
recordings, where and when, the building and its floors, the GT, and every
phone's barometer on one clock)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from pyramidElevatorDist.physics import pressure_to_altitude

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import getSensors
from pyramidElevatorApp.data.experimentGroups import store
from pyramidElevatorApp.data.experimentGroups.groundTruth import duplicateStreams
from pyramidElevatorApp.data.experimentGroups.grouping import TIMEZONE
from pyramidElevatorApp.data.experimentGroups.store import Building, GroupRecord
from pyramidElevatorApp.data.uiData import gt as uiGt
from pyramidElevatorApp.data.uiData.gramushka import Floor, loadExtraction

__all__ = ["STEPS", "SNAP_OK_M", "PhoneTrace", "WalkView", "listWalks", "walkView",
           "walkOfExperiment"]

log = logging.getLogger(__name__)

#: The pipeline's steps, in order, as the walk's status shows them.
STEPS = ("locate", "weather", "building", "plan", "floors", "gt")
#: A GT ride "fits" its floors when it snaps within this (m).
SNAP_OK_M = 0.7
#: A phone's barometer trace has one point per this many ms (a median).
TRACE_MS = 1000
#: A trace is anchored on its median over this long (ms) before the first ride.
ANCHOR_MS = 2500


def _local(ms: float | None) -> str:
    if ms is None:
        return ""
    return pd.Timestamp(ms, unit="ms", tz="UTC").tz_convert(TIMEZONE).strftime("%Y-%m-%d %H:%M")


def _phone(member) -> str:
    return " · ".join(x for x in (member.device_model, member.username) if x) or member.device


def _fit(record: GroupRecord) -> tuple[int, int]:
    rides = record.gt.rides if record.gt else []
    ok = sum(1 for r in rides if r.snap_m is not None and r.snap_m <= SNAP_OK_M)
    return ok, len(rides)


def listWalks() -> list[dict[str, Any]]:
    """One row per walk, earliest first: when, how many phones, the
    recordings, the building, the temperature, each step's status, the GT's
    rides and how many fit the floors, and the flags."""
    buildings = {b.id: b for b in store.allBuildings()}
    rows = []
    for r in store.allGroups():
        g, b = r.group, buildings.get(r.building or "")
        ok, n = _fit(r)
        temperature = r.temperature.value_c if r.temperature else None
        rows.append({
            "id": r.id,
            "start": _local(g.start_ms),
            "minutes": round((g.end_ms - g.start_ms) / 60000.0, 1),
            "phones": len({m.device for m in g.members}),
            "recordings": ", ".join(str(i) for i in g.ids),
            "users": ", ".join(sorted({m.username for m in g.members if m.username})),
            "old": g.legacy,
            "building": (b.name or b.address or b.id) if b else "",
            "city": b.city if b else "",
            "site": r.location.site if r.location and r.location.site else "",
            "temperature_c": round(temperature, 1) if temperature is not None else None,
            **{f"step_{s}": r.status.get(s, "") for s in STEPS},
            "rides": n if r.gt else None,
            "fit": f"{ok}/{n}" if r.gt and n else "",
            "start_floor": r.gt.start_floor if r.gt else "",
            "flags": ", ".join(r.flags),
        })
    return rows


@dataclass
class PhoneTrace:
    """One recording's barometer on the walk's clock (the GT's reference
    phone), in metres from the plan's ±0.00 when the GT is snapped (else
    from where the walk started)."""

    experiment_id: int
    phone: str
    t_ms: np.ndarray
    height_m: np.ndarray
    copy_of: int | None = None


@dataclass
class WalkView:
    record: GroupRecord
    building: Building | None
    floors: list[Floor]
    members: list[dict[str, Any]]
    traces: list[PhoneTrace]
    walk: list[tuple[float, float]]                # the GT walk: (ms, m) points
    fit: tuple[int, int]
    temperature_c: float | None                    # what the heights are worked out at
    plan_experiment: int | None                    # a member whose plan the PDF route serves
    problems: list[str] = field(default_factory=list)


def _barometer(eid: int) -> pd.DataFrame | None:
    return getSensors(eid, sensors=("barometer",))["barometer"]


def walkOfExperiment(experimentId: int,
                     sensors: Callable[[int], pd.DataFrame | None] | None = None) -> WalkView | None:
    """The walk an experiment was recorded in; ``None`` when it isn't grouped."""
    record = store.groupOf(int(experimentId))
    if record is None:
        return None
    return walkView(record.id) if sensors is None else walkView(record.id, sensors=sensors)


def walkView(groupId: str,
             sensors: Callable[[int], pd.DataFrame | None] = _barometer) -> WalkView:
    """What the walk section of its experiments' screens shows. Raises
    ``ValueError`` for an unknown walk."""
    record = store.loadGroup(groupId)
    if record is None:
        raise ValueError(f"there is no walk {groupId!r}")
    building = store.buildingOfGroup(record)
    extraction = loadExtraction(building.plan) if building and building.plan else None
    floors = list(extraction.floors) if extraction else []
    gt = record.gt
    temperature = (gt.temperature_c if gt and gt.temperature_c is not None
                   else record.temperature.value_c if record.temperature else None)

    problems: list[str] = []
    barometers: dict[int, pd.DataFrame | None] = {}
    for m in record.group.members:
        if not m.has_barometer:
            continue
        try:
            barometers[m.id] = sensors(m.id)
        except Exception as e:  # shown on the page; the rest still works
            problems.append(f"recording {m.id}'s barometer couldn't be read: {e}")
    copies = duplicateStreams(barometers)

    members = []
    for m in record.group.members:
        gtRides = sum(1 for ride in (gt.rides if gt else []) if str(m.id) in ride.intervals)
        members.append({
            "id": m.id, "phone": m.device_model or m.device, "user": m.username,
            "start": _local(m.start_ms),
            "minutes": round((m.end_ms - m.start_ms) / 60000.0, 1),
            "barometer": ("—" if not m.has_barometer else
                          f"copy of {copies[m.id][0]}" if m.id in copies else "yes"),
            "gps": "yes" if m.has_gps else "—",
            "offset_s": (round(gt.offsets_ms[str(m.id)] / 1000.0, 2)
                         if gt and str(m.id) in gt.offsets_ms else None),
            "gt_rides": gtRides if gt else None,
            "local_gt": "edited" if uiGt.isEdited(m.id) else "",
        })

    byName = {f.name: f.elevation_m for f in floors}
    walk: list[tuple[float, float]] = []
    level = 0.0
    if gt and gt.rides:
        level = byName.get(gt.rides[0].from_floor, 0.0) if gt.snapped else 0.0
        h = level
        for ride in gt.rides:
            start = byName.get(ride.from_floor, h) if gt.snapped else h
            end = byName.get(ride.to_floor, start + ride.height_m) if gt.snapped \
                else start + ride.height_m
            walk += [(float(ride.start_ms), start), (float(ride.end_ms), end)]
            h = end

    traces = []
    offsets = gt.offsets_ms if gt else {}
    firstStart = float(gt.rides[0].start_ms) if gt and gt.rides else None
    for eid, b in barometers.items():
        if b is None or not len(b):
            continue
        t = b["timestamp_ms"].to_numpy(dtype=float) - offsets.get(str(eid), 0)
        p = b["pressure"].to_numpy(dtype=float)
        keep = np.isfinite(p) & np.isfinite(t)
        frame = pd.DataFrame({"bin": (t[keep] // TRACE_MS).astype("int64"), "p": p[keep]})
        binned = frame.groupby("bin")["p"].median()
        tb = binned.index.to_numpy(dtype=float) * TRACE_MS + TRACE_MS / 2
        alt = pressure_to_altitude(binned.to_numpy(dtype=float), temperature_c=temperature)
        if firstStart is not None:
            before = (tb >= firstStart - ANCHOR_MS) & (tb < firstStart)
            anchor = float(np.median(alt[before])) if before.any() else float(alt[0])
        else:
            anchor = float(alt[0])
        member = next(m for m in record.group.members if m.id == eid)
        traces.append(PhoneTrace(experiment_id=eid, phone=_phone(member), t_ms=tb,
                                 height_m=alt - anchor + level,
                                 copy_of=copies[eid][0] if eid in copies else None))

    return WalkView(record=record, building=building, floors=floors, members=members,
                    traces=traces, walk=walk, fit=_fit(record), temperature_c=temperature,
                    plan_experiment=record.group.ids[0] if building and building.plan else None,
                    problems=problems)
