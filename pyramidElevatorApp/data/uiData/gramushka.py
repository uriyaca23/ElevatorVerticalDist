"""An experiment's gramushka (its building's plan, a PDF) and the heights
read off it.

An *extraction* is what was read off the plan: every floor's name and
elevation (m, from the plan's ±0.00) and the page it was read from. It
belongs to the PDF, so a building's experiments share it. It is stored in
the workspace at ``gramushka/<the PDF's name in the bucket, no .pdf>.json``
(:func:`extractionKey`); :func:`saveExtraction` stores one. None is stored
yet: the floors are to be read off the plans again.

:func:`floorWalk` is how the GT heights were worked out from the floors:
start at the experiment's start floor (``recording_settings.start_floor``)
at the recording's start and go through it in time order, adding the
barometer's height change (temperature-aware, with
``recording_settings.temperature_c``) and snapping to the nearest floor —
over each GT ride, and over the time between rides too (stairs; mostly it
snaps back to the same floor). A ride's Δh is the floor it ends at minus
the floor it starts at; a ride end more than :data:`SNAP_FLAG_M` from
every floor is flagged. Without an extraction there are no floors to snap
to: the walk adds up the GT's Δh from 0 m.

:func:`experimentGramushka` puts it together for an experiment's screen
(its gramushka section, under the graphs).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorDist.physics import pressure_to_altitude
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import (
    Gramushka, getGramushka, getMetadata,
)
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment.remote import gramushkaName
from pyramidElevatorApp.data.experimentGroups import store as groups
from pyramidElevatorApp.data.uiData import workspace
from pyramidElevatorApp.data.uiData.gt import loadGt

__all__ = [
    "Floor", "Extraction", "FloorStep", "FloorWalk", "GramushkaView",
    "SNAP_FLAG_M", "extractionKey", "loadExtraction", "saveExtraction",
    "findFloor", "floorWalk", "experimentTemperature", "experimentPlan",
    "experimentGramushka",
]

#: A ride whose barometer estimate lands further than this from every floor
#: is flagged: drift, a wrong start floor or a wrong GT interval.
SNAP_FLAG_M = 1.5


# --------------------------------------------------------------------------
# The extraction
# --------------------------------------------------------------------------

class Floor(BaseModel):
    """One floor of the plan."""

    name: str                        #: as written on the plan
    elevation_m: float               #: from the plan's ±0.00
    page: int | None = None          #: the PDF page it was read from (1-based)
    note: str = ""


class Extraction(BaseModel):
    """The floors read off one gramushka PDF, lowest first."""

    pdf: str                         #: the PDF's path in the bucket
    floors: list[Floor]
    method: str = ""                 #: how they were read
    extracted_by: str = ""
    extracted_at: str = ""           #: ISO time

    @field_validator("floors")
    @classmethod
    def _lowestFirst(cls, floors: list[Floor]) -> list[Floor]:
        if not floors:
            raise ValueError("an extraction needs at least one floor")
        names = [f.name.strip().casefold() for f in floors]
        twice = sorted({f.name for f, n in zip(floors, names) if names.count(n) > 1})
        if twice:
            raise ValueError(f"floor names must be unique: {twice}")
        if not all(math.isfinite(f.elevation_m) for f in floors):
            raise ValueError("every floor needs a finite elevation")
        return sorted(floors, key=lambda f: f.elevation_m)


def extractionKey(pdfPath: str) -> str:
    """Where the extraction of the PDF at ``pdfPath`` (its path in the
    bucket) is stored in the workspace."""
    name = gramushkaName(pdfPath)
    return f"gramushka/{name[:-4] if name.lower().endswith('.pdf') else name}.json"


def loadExtraction(pdfPath: str) -> Extraction | None:
    """The PDF's extraction; ``None`` when none is stored (or it no longer
    reads as one)."""
    try:
        return Extraction.model_validate(workspace.readJson(extractionKey(pdfPath)))
    except (DataNotFoundError, ValidationError):
        return None


def saveExtraction(extraction: Extraction) -> None:
    workspace.writeJson(extractionKey(extraction.pdf), extraction.model_dump())


# --------------------------------------------------------------------------
# The walk: the GT rides on the floors
# --------------------------------------------------------------------------

class FloorStep(BaseModel):
    """One GT ride on the walk."""

    index: int                       #: the ride's place in the GT, from 0
    start_ms: float
    end_ms: float
    direction: str                   #: up / down
    #: the barometer's height change since the previous ride (since the
    #: recording's start for the first)
    gap_m: float | None = None
    gt_m: float | None = None        #: the GT's Δh
    barometer_m: float | None = None  #: the barometer's Δh over the ride
    from_m: float                    #: the height the ride starts at
    #: where the ride would end by the barometer (by the GT's Δh without one),
    #: before snapping
    estimate_m: float | None = None
    to_m: float                      #: where it ends: the floor snapped to, else from + GT Δh
    from_floor: str = ""
    to_floor: str = ""
    snap_m: float | None = None      #: how far the estimate was from that floor
    flagged: bool = False            #: snap_m > SNAP_FLAG_M

    @property
    def height_m(self) -> float:
        """The ride's Δh by the walk."""
        return self.to_m - self.from_m


class FloorWalk(BaseModel):
    """The GT rides one after another, from the start floor."""

    snapped: bool = False            #: the rides' ends were snapped to floors
    start_floor: str = ""            #: the floor it starts at (snapped only)
    start_m: float = 0.0
    steps: list[FloorStep] = []
    notes: list[str] = []


def findFloor(floors: list[Floor], name: str | None) -> Floor | None:
    """The floor called ``name``: the same name (any case), else one name
    inside the other as whole words (``Ground`` / ``Street Level / Ground``;
    not ``Floor 1`` / ``Floor 10``), else for a ground floor the floor at
    0 m (within 1 m)."""
    target = (name or "").strip().casefold()
    if not target or not floors:
        return None
    names = [f.name.strip().casefold() for f in floors]
    for floor, n in zip(floors, names):
        if n == target:
            return floor
    for floor, n in zip(floors, names):
        if n and (_within(target, n) or _within(n, target)):
            return floor
    if "ground" in target or "קרקע" in target:
        nearest = min(floors, key=lambda f: abs(f.elevation_m))
        if abs(nearest.elevation_m) <= 1.0:
            return nearest
    return None


def _within(part: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(part)}(?!\w)", text) is not None


def floorWalk(gt: pd.DataFrame | None, barometer: pd.DataFrame | None = None, *,
              floors: list[Floor] | None = None, startFloor: str | None = None,
              temperatureC: float | None = None, gaps: bool = True) -> FloorWalk:
    """The GT's up / down rides in time order on the floors (see the module
    doc). ``barometer`` is ``timestamp_ms`` / ``pressure`` (hPa); without
    one the estimates use the GT's Δh. ``gaps=False`` doesn't walk the time
    between rides: each ride starts where the last one ended (for buildings
    where going in and out shifts the pressure by metres)."""
    notes: list[str] = []
    start = findFloor(floors or [], startFloor) if floors else None
    if floors and start is None:
        notes.append(f"the start floor {startFloor!r} isn't one of the plan's floors, "
                     f"so nothing is snapped" if startFloor
                     else "the experiment has no start floor, so nothing is snapped")
    snapped = start is not None
    if barometer is None or not len(barometer) or "pressure" not in barometer:
        barometer = None
        notes.append("no barometer: the estimates use the GT's Δh")

    level = start.elevation_m if snapped else 0.0
    floorName = start.name if snapped else ""
    steps = []
    since = float(barometer["timestamp_ms"].min()) if barometer is not None else None
    for index, ride in enumerate(_rides(gt)):
        gap = (barometerDh(barometer, since, ride["start_ms"], temperatureC, ride=False)
               if barometer is not None else None)
        if snapped and gaps and gap is not None:   # walked between rides (stairs)?
            floor = min(floors, key=lambda f: abs(f.elevation_m - (level + gap)))
            level, floorName = floor.elevation_m, floor.name
        since = float(ride["end_ms"])
        gtDh = _finite(ride.get("height_diff_m"))
        baroDh = (barometerDh(barometer, ride["start_ms"], ride["end_ms"], temperatureC)
                  if barometer is not None else None)
        change = baroDh if baroDh is not None else gtDh
        estimate = None if change is None else level + change
        step: dict[str, Any] = {
            "index": index, "start_ms": float(ride["start_ms"]),
            "end_ms": float(ride["end_ms"]), "direction": str(ride["type"]),
            "gap_m": gap, "gt_m": gtDh, "barometer_m": baroDh, "from_m": level,
            "estimate_m": estimate, "from_floor": floorName}
        if snapped and estimate is not None:
            floor = min(floors, key=lambda f: abs(f.elevation_m - estimate))
            snap = abs(floor.elevation_m - estimate)
            step.update(to_m=floor.elevation_m, to_floor=floor.name, snap_m=snap,
                        flagged=snap > SNAP_FLAG_M)
            floorName = floor.name
        else:
            step.update(to_m=level + (gtDh if gtDh is not None else (baroDh or 0.0)),
                        to_floor=floorName if snapped else "")
        steps.append(FloorStep(**step))
        level = step["to_m"]
    return FloorWalk(snapped=snapped, start_floor=start.name if snapped else "",
                     start_m=start.elevation_m if snapped else 0.0,
                     steps=steps, notes=notes)


def _rides(gt: pd.DataFrame | None) -> list[dict]:
    if gt is None or not len(gt):
        return []
    rides = gt[gt["type"].isin(("up", "down"))].sort_values("start_ms", kind="stable")
    return rides.to_dict("records")


#: A level is the barometer's median over this long (ms), this far
#: (ms) from the moment it stands for.
LEVEL_MS = 2500
LEVEL_GUARD_MS = 500


def barometerDh(barometer: pd.DataFrame, startMs: float, endMs: float,
                 temperatureC: float | None, *, ride: bool = True) -> float | None:
    """The altitude change from ``startMs`` to ``endMs``, level to level: a
    level is the median of :data:`LEVEL_MS` of samples (one sample is up to
    a few metres of noise on some phones). A ride's levels are just outside
    it (before it starts, after it stops); a gap's (``ride=False``) are just
    inside it, so ride and gap heights add up. Falls back to the first and
    last sample when a level has no samples."""
    t = barometer["timestamp_ms"].to_numpy(dtype=float)
    pressure = barometer["pressure"].to_numpy(dtype=float)
    finite = np.isfinite(pressure)

    def level(a: float, b: float) -> float | None:
        p = pressure[(t >= a) & (t < b) & finite]
        return float(np.median(pressure_to_altitude(p, temperature_c=temperatureC))) if p.size else None

    g, w = LEVEL_GUARD_MS, LEVEL_MS
    if ride:
        before, after = level(startMs - g - w, startMs - g), level(endMs + g, endMs + g + w)
    else:
        before = level(startMs + g, min(startMs + g + w, endMs))
        after = level(max(endMs - g - w, startMs), endMs - g)
    if before is not None and after is not None:
        return after - before
    inside = (t >= startMs) & (t < endMs) & finite
    if inside.sum() < 2:
        return None
    altitude = pressure_to_altitude(pressure[inside], temperature_c=temperatureC)
    return float(altitude[-1] - altitude[0])


def _finite(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------
# An experiment's gramushka
# --------------------------------------------------------------------------

class GramushkaView(BaseModel):
    """Everything an experiment's gramushka section shows."""

    experiment_id: int
    pdf: str | None = None           #: the PDF's path in the bucket; None: no gramushka
    name: str = ""                   #: the PDF's name (``haari3``)
    start_floor: str | None = None   #: from the experiment's metadata
    temperature_c: float | None = None
    extraction: Extraction | None = None
    walk: FloorWalk = Field(default_factory=FloorWalk)


def experimentTemperature(metadata: dict) -> float | None:
    """The temperature (°C) recorded with the experiment
    (``recording_settings.temperature_c``); ``None`` when there is none."""
    settings = metadata.get("recording_settings")
    return _finite(settings.get("temperature_c")) if isinstance(settings, dict) else None


def experimentPlan(experimentId: int, forceUpdate: bool = False) -> Gramushka | None:
    """The plan the experiment's screen shows: its experiment group's
    building's plan when one was found (:mod:`pyramidElevatorApp.data.experimentGroups`;
    a PDF in the workspace), else its own (``getGramushka``)."""
    eid = int(experimentId)
    record = groups.groupOf(eid)
    building = groups.buildingOfGroup(record) if record is not None else None
    if building is not None and building.plan and not building.plan.startswith("web-assets/"):
        try:
            path = workspace.root() / building.plan
            return Gramushka(building.plan, path.read_bytes())
        except OSError:
            pass
    return getGramushka(eid, forceUpdate=forceUpdate)


def experimentGramushka(experimentId: int, barometer: pd.DataFrame | None,
                        forceUpdate: bool = False) -> GramushkaView:
    """The experiment's gramushka (downloaded once), its extraction and the
    experiment's GT rides (as saved) walked over it with ``barometer`` (the
    experiment's; ``None`` when it has none). When the experiment is in an
    experiment group, the group's plan, weather temperature and start floor
    are used."""
    eid = int(experimentId)
    meta = getMetadata(eid)
    settings = meta.get("recording_settings") or {}
    record = groups.groupOf(eid)
    plan = experimentPlan(eid, forceUpdate=forceUpdate)
    gt = record.gt if record is not None else None
    # the walk's GT: its temperature (maybe fitted to the floors) and its way of walking
    temperature = (gt.temperature_c if gt is not None and gt.temperature_c is not None
                   else record.temperature.value_c if record is not None and record.temperature
                   and record.temperature.value_c is not None else experimentTemperature(meta))
    gaps = gt.gaps_walked if gt is not None else True
    startFloor = (record.gt.start_floor if record is not None and record.gt
                  and record.gt.start_floor else settings.get("start_floor") or None)
    view = GramushkaView(experiment_id=eid, start_floor=startFloor,
                         temperature_c=temperature)
    if plan is None:   # no floors: the barometer's estimate of each GT ride still
        return view.model_copy(update={"walk": floorWalk(
            loadGt(eid), barometer, temperatureC=view.temperature_c, gaps=gaps)})
    extraction = loadExtraction(plan.path)
    walk = floorWalk(loadGt(eid), barometer,
                     floors=extraction.floors if extraction else None,
                     startFloor=view.start_floor, temperatureC=view.temperature_c, gaps=gaps)
    return view.model_copy(update={"pdf": plan.path, "name": plan.name,
                                   "extraction": extraction, "walk": walk})
