"""Rows for the UI's tables (plain dicts, as AG Grid takes them) and back.

Times in the rows are local wall-clock strings (:mod:`.times`); the GT
table is edited in place, so :func:`gtFrame` parses its rows back into a
GT frame and skips the ones that don't parse yet.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import pandas as pd

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import isStoredLocally
from pyramidElevatorApp.data.experimentGroups.store import experimentFacts
from pyramidElevatorApp.data.uiData.gramushka import (
    Extraction, FloorWalk, experimentTemperature,
)
from pyramidElevatorApp.data.uiData.gt import isEdited, overlappingGt
from pyramidElevatorApp.data.uiData.production.runs import (
    DATA_STREAMS, Entrance, Run, hasNoSensorData,
)
from pyramidElevatorApp.data.uiData.rides import Ride

from .times import formatClock, formatLocal, parseLocal

__all__ = [
    "experimentRows", "runRows", "runsCount", "entranceRows", "eventName", "dataTags",
    "rideRows",
    "gtRows", "gtFrame", "gtRow", "suggestionRows", "rowTime",
    "floorRows", "walkRows",
]

_SENSOR_LETTERS = (("accel", "acc"), ("gyro", "gyro"), ("magnetic", "mag"),
                   ("barometer", "baro"), ("loc", "gps"), ("nmea", "nmea"))


def _round(value: Any, digits: int = 2) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _number(value: Any) -> float | None:
    """A float as is (GT heights are kept exactly), ``None`` when missing."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------
# Lists
# --------------------------------------------------------------------------

def experimentRows(experiments: pd.DataFrame) -> list[dict]:
    facts = experimentFacts()   # the experiment groups: one read for all rows
    rows = []
    for exp in experiments.to_dict("records"):
        files = exp.get("files") if isinstance(exp.get("files"), dict) else {}
        start = pd.to_datetime(exp.get("start_time"), utc=True, errors="coerce")
        group = facts.get(int(exp["id"]), {})
        weather = group.get("temperature_c")
        rows.append({
            "id": int(exp["id"]),
            "user": exp.get("username") or "",
            "start": formatLocal(start.value / 1e6) if pd.notna(start) else "",
            "minutes": _round((exp.get("duration_sec") or float("nan")) / 60.0, 1),
            "device": " ".join(str(exp.get(c)) for c in ("device_manufacturer", "device_model")
                               if isinstance(exp.get(c), str)),
            "sensors": " ".join(label for key, label in _SENSOR_LETTERS if files.get(key)),
            "approved": "✓" if isinstance(exp.get("approved_at"), str) else "",
            # the barometer's altitude depends on it: the group's weather
            # temperature, else the one typed in (the old lab experiments)
            "temperature_c": _round(weather if weather is not None
                                    else experimentTemperature(exp), 1),
            "temperature_source": ("weather" if weather is not None else
                                   "typed" if experimentTemperature(exp) is not None else ""),
            "gt_temperature_c": _round(group.get("gt_temperature_c"), 1),
            "group": group.get("group") or "",
            "local": "✓" if isStoredLocally(int(exp["id"])) else "",
            "gt": "edited locally" if isEdited(int(exp["id"])) else "",
        })
    return rows


def experimentTree(experiments: list[dict], walks: list[dict],
                   expanded: Iterable[str] = ()) -> list[dict]:
    """The experiments list by walk: a row per walk (``kind`` ``walk``, id
    ``walk:<walk>``, from :func:`pyramidElevatorApp.data.uiData.groups.listWalks`),
    followed by its recordings when it is ``expanded``. Experiments in no
    walk (not grouped yet) come last, each on its own row."""
    expanded = set(expanded)
    byWalk: dict[str, list[dict]] = {}
    for e in experiments:
        byWalk.setdefault(e.get("group") or "", []).append(e)
    rows = []
    for w in walks:
        members = sorted(byWalk.pop(w["id"], []), key=lambda e: (e["start"], e["id"]))
        if not members:
            continue
        isOpen = w["id"] in expanded
        gt = " · ".join(x for x in (w.get("step_gt"), f"{w['fit']} fit" if w.get("fit") else "")
                        if x)
        rows.append({
            "id": f"walk:{w['id']}", "kind": "walk", "walk": w["id"],
            "name": f"{'▾' if isOpen else '▸'} {w['id']}",
            "start": w["start"], "minutes": w["minutes"],
            "device": f"{len(members)} recording{'s' if len(members) != 1 else ''}, "
                      f"{w['phones']} phone{'s' if w['phones'] != 1 else ''}",
            "user": w["users"], "building": " · ".join(x for x in (w["building"], w["city"]) if x),
            "temperature_c": w["temperature_c"], "gt": gt, "flags": w["flags"],
        })
        if isOpen:
            rows += [{**e, "kind": "experiment", "walk": w["id"], "name": f"#{e['id']}"}
                     for e in members]
    for e in [e for rest in byWalk.values() for e in rest]:
        rows.append({**e, "kind": "experiment", "walk": None,
                     "name": f"#{e['id']} (not in a walk yet)"})
    return rows


def runRows(runs: Iterable[Run]) -> list[dict]:
    rows = []
    for run in runs:
        rides = sum(e.rides for e in run.entrances)
        rows.append({
            "id": run.run_id,
            "user": run.user_id,
            "start": formatLocal(run.start_ms),
            "end": formatLocal(run.end_ms),
            "center": ("" if run.center_lat is None
                       else f"{run.center_lat:.5f}, {run.center_lon:.5f}"),
            "entrances": len(run.entrances),
            "rides": rides,
            "created": formatLocal(run.created_ms),
            "note": run.error,
            **_runData(run),
        })
    return rows


def _runData(run: Run) -> dict:
    """The runs table's data column: whether the GPS or any entrance came
    back without data, and how bad that is (``data_level``)."""
    if not run.gps_fixes and not run.entrances:
        return {"data": "no GPS", "data_level": "bad"}
    none = sum(1 for e in run.entrances if hasNoSensorData(e))
    partial = sum(1 for e in run.entrances if not hasNoSensorData(e) and e.missing)
    tags = [f"{none} without data"] if none else []
    tags += [f"{partial} partial"] if partial else []
    return {"data": " · ".join(tags),
            "data_level": "bad" if none else ("warn" if partial else "ok")}


def runsCount(shown: int, total: int, users: int, *, searching: bool = False) -> str:
    """``12 runs of 3 users · `` / ``2 of 12 runs · `` while searching (the
    production page's count, before its note)."""
    if not searching:
        return f"{total} run{'s' * (total != 1)} of {users} user{'s' * (users != 1)} · "
    return f"{shown} of {total} runs · "


def eventName(entrance: Entrance) -> str:
    """``arrival`` (moving -> staying) or ``departure`` (staying -> moving)."""
    return "arrival" if entrance.direction == "move_to_stay" else "departure"


#: How an entrance's missing stream is said.
_STREAM_NAMES = {"accelerometer": "accelerometer", "gyroscope": "gyroscope",
                 "magnetometer": "magnetometer", "barometer": "barometer", "gps": "GPS"}


def dataTags(entrance: Entrance) -> list[tuple[str, str]]:
    """What the entrance's window came back without, as ``(text, level)``
    tags: ``"bad"`` when no ride can be found (no data at all, no
    accelerometer, the fetch failed), ``"warn"`` for a missing stream the
    analysis can do without. Empty when everything came."""
    if entrance.fetch_failed:
        return [("fetch failed", "bad")]
    missing = [name for name in DATA_STREAMS if name in (entrance.missing or ())]
    if hasNoSensorData(entrance):
        tags = [("no sensor data", "bad")]
        missing = [name for name in missing if name == "gps"]
    else:
        tags = []
    return tags + [(f"no {_STREAM_NAMES[name]}",
                    "bad" if name == "accelerometer" else "warn") for name in missing]


def _worst(tags: list[tuple[str, str]]) -> str:
    levels = {level for _, level in tags}
    return "bad" if "bad" in levels else ("warn" if levels else "ok")


def entranceRows(entrances: Iterable[Entrance]) -> list[dict]:
    rows = []
    for e in entrances:
        tags = dataTags(e)
        rows.append({
            "id": str(e.index),
            "index": e.index,
            "time": formatLocal(e.timestamp_ms),
            "event": eventName(e),
            "data": " · ".join(text for text, _ in tags),
            "data_level": _worst(tags),
            "rides": e.rides,
            "accepted": e.accepted,
            "net_m": _round(e.net_height_m),
            "note": e.error,
        })
    return rows


# --------------------------------------------------------------------------
# Rides
# --------------------------------------------------------------------------

def rideRows(rides: Iterable[Ride], gt: pd.DataFrame | None = None) -> list[dict]:
    rows = []
    for ride in sorted(rides, key=lambda r: r.start_ms):
        match = overlappingGt(ride, gt)
        rows.append({
            "id": ride.id,
            "source": ride.source,
            "start": formatLocal(ride.start_ms),
            "time": formatLocal(ride.start_ms)[11:],
            "start_ms": ride.start_ms,
            "end_ms": ride.end_ms,
            "duration_s": _round((ride.end_ms - ride.start_ms) / 1000.0, 1),
            "direction": ride.direction,
            "height_m": _round(ride.height_m),
            "ci_m": _round(ride.ci_m),
            "accepted": "✓" if ride.accepted else "✗",
            "reason": ride.reject_reason or directionNote(ride),
            "gt_m": None if match is None else _round(match.get("height_diff_m")),
        })
    return rows


def directionNote(ride: Ride) -> str:
    """How a manual ride's direction was told, in words."""
    return {"barometer": "direction from the barometer",
            "interval_fit": "direction from the template-match fit"}.get(
                ride.direction_source, "")


def suggestionRows(rides: Iterable[Ride]) -> list[dict]:
    return [{
        "id": r.id,
        "time": formatLocal(r.start_ms)[11:],
        "start": formatLocal(r.start_ms, millis=True),
        "end": formatLocal(r.end_ms, millis=True),
        "start_ms": r.start_ms,
        "end_ms": r.end_ms,
        "duration_s": _round((r.end_ms - r.start_ms) / 1000.0, 1),
        "direction": r.direction,
        "height_m": _round(r.height_m),
    } for r in rides]


# --------------------------------------------------------------------------
# GT
# --------------------------------------------------------------------------

def gtRow(startMs: float, endMs: float, direction: str,
          height: float | None = None, description: str | None = None,
          rowId: str | None = None) -> dict:
    """One editable GT row."""
    return {
        "id": rowId or f"gt-{int(startMs)}",
        "start": formatLocal(startMs, millis=True),
        "end": formatLocal(endMs, millis=True),
        # The exact times, used while the text above is left as shown (a
        # local time is ambiguous in the hour the clocks go back).
        "start_ms": float(startMs),
        "end_ms": float(endMs),
        "type": direction,
        "height_diff_m": _number(height),
        "description": description or "",
    }


def gtRows(gt: pd.DataFrame, walk: FloorWalk | None = None) -> list[dict]:
    """The GT table's rows. With the experiment's ``walk`` (its GT walked
    over the plan's floors, :mod:`pyramidElevatorApp.data.uiData.gramushka`),
    each ride also gets the barometer's height change over it and the
    floors it goes between, with how far it landed from the floor."""
    steps = {(int(s.start_ms), int(s.end_ms)): s for s in (walk.steps if walk else [])}
    rows, seen = [], set()
    for g in gt.to_dict("records"):
        row = gtRow(g["start_ms"], g["end_ms"], g["type"], g.get("height_diff_m"),
                    g.get("description") if isinstance(g.get("description"), str) else None)
        step = steps.get((int(g["start_ms"]), int(g["end_ms"])))
        if step is not None:
            row.update({
                "baro_m": _round(step.barometer_m),
                "floors": f"{step.from_floor} → {step.to_floor}" if walk.snapped else "",
                "snap_m": _round(step.snap_m) if walk.snapped else None,
                "flagged": bool(step.flagged),
            })
        while row["id"] in seen:
            row["id"] += "+"
        seen.add(row["id"])
        rows.append(row)
    return rows


def gtFrame(rows: Iterable[Mapping[str, Any]] | None, *,
            strict: bool = False) -> pd.DataFrame:
    """The GT table's rows as a GT frame. Rows that don't parse (a time
    half typed, end before start, no type) are skipped, or raise
    :class:`ValueError` naming the row with ``strict``."""
    out = []
    for i, row in enumerate(rows or []):
        try:
            start, end = rowTime(row, "start"), rowTime(row, "end")
            if end <= start:
                raise ValueError("the end must be after the start")
            if row.get("type") not in ("up", "down"):
                raise ValueError("the type must be up or down")
        except ValueError as e:
            if strict:
                raise ValueError(f"GT row {i + 1}: {e}") from None
            continue
        out.append({"start_ms": start, "end_ms": end, "type": row["type"],
                    "height_diff_m": _number(row.get("height_diff_m")),
                    "description": (row.get("description") or None)})
    frame = pd.DataFrame(out, columns=["start_ms", "end_ms", "type",
                                       "height_diff_m", "description"])
    return frame.sort_values("start_ms", kind="stable").reset_index(drop=True)


def rowTime(row: Mapping[str, Any], name: str) -> float:
    """The row's ``start`` / ``end``: its exact ``*_ms`` while the shown text
    is untouched, else the text as typed."""
    exact = row.get(f"{name}_ms")
    if exact is not None and formatLocal(exact, millis=True) == row.get(name):
        return float(exact)
    return float(parseLocal(row.get(name)))


# --------------------------------------------------------------------------
# The gramushka page
# --------------------------------------------------------------------------

def floorRows(extraction: Extraction | list | None) -> list[dict]:
    """The plan's floors (an extraction, or its floors), highest first (as
    drawn on a section), with the height up from the floor below."""
    if not extraction:
        return []
    floors = extraction if isinstance(extraction, list) else extraction.floors  # lowest first
    rows = []
    for i, floor in enumerate(floors):
        rows.append({
            "id": f"floor-{i}", "floor": floor.name,
            "elevation_m": _round(floor.elevation_m),
            "step_m": _round(floor.elevation_m - floors[i - 1].elevation_m) if i else None,
            "page": floor.page, "note": floor.note,
        })
    return rows[::-1]


def walkRows(walk: FloorWalk) -> list[dict]:
    """One row per GT ride of the walk; ``walked`` marks a ride that starts
    on another floor than the previous one ended at (stairs between them)."""
    before = [walk.start_floor] + [s.to_floor for s in walk.steps[:-1]]
    return [{
        "id": f"step-{s.index}",
        "ride": s.index + 1,
        "time": formatClock(s.start_ms)[:8],
        "start": formatLocal(s.start_ms, millis=True),
        "start_ms": s.start_ms,
        "end_ms": s.end_ms,
        "direction": s.direction,
        "gap_m": _round(s.gap_m),
        "walked": walk.snapped and s.from_floor != previous,
        "gt_m": _round(s.gt_m),
        "barometer_m": _round(s.barometer_m),
        "floors": f"{s.from_floor} → {s.to_floor}" if walk.snapped else "",
        "to_m": _round(s.to_m),
        "height_m": _round(s.height_m),
        "snap_m": _round(s.snap_m),
        "flagged": s.flagged,
    } for s, previous in zip(walk.steps, before)]


def walkGtRows(rides: Iterable[Any]) -> list[dict]:
    """A walk's GT rides (:class:`~pyramidElevatorApp.data.experimentGroups.store.GtRide`),
    on the walk's clock."""
    return [{
        "id": f"ride-{i}", "ride": i + 1, "time": formatClock(r.start_ms)[:8],
        "seconds": _round((r.end_ms - r.start_ms) / 1000.0, 1),
        "direction": r.direction,
        "floors": f"{r.from_floor} → {r.to_floor}" if r.to_floor else "",
        "height_m": _round(r.height_m), "snap_m": _round(r.snap_m),
        # the height is the floors' or, with no floor near (or no floors), the barometer's
        "source": "floors" if getattr(r, "floor_match", True) and r.to_floor else "barometer",
        "phones": f"{r.agree}/{r.phones}", "flagged": r.flagged,
    } for i, r in enumerate(rides)]
