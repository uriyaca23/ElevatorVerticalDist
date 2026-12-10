"""Where the experiment groups and their buildings are kept: the workspace.

::

    groups/index.json              every group id and its recordings
    groups/<group id>.json         a GroupRecord: the group, its location,
                                   temperature, building, GT summary, step
                                   status, flags and log
    groups/sites.json              the sites (positions 80 m apart) and their groups
    groups/runlog.jsonl            one JSON line per step outcome (what the
                                   skills learn from)
    buildings/<building id>/building.json   a Building (written by the agents)
    buildings/<building id>/plans/*.pdf     its plans
    buildings/manual.md            what has to be downloaded by hand
    weather/<lat>_<lon>/<day>.json the hourly temperatures fetched

The GT itself goes where the UI's GT edits go (``uiData.gt.saveLocal``).
This module imports nothing but the workspace, so the UI's data can read it.
"""
from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.uiData import workspace

from .grouping import ExperimentGroup

__all__ = [
    "STEPS", "Position", "Location", "Temperature", "GtRide", "GtSummary",
    "SkipRide", "SplitRide", "GroupRecord", "Building",
    "groupKey", "loadGroup", "saveGroup", "allGroups", "saveIndex", "groupOf",
    "experimentFacts",
    "loadSites", "saveSites",
    "buildingKey", "planKey", "loadBuilding", "saveBuilding", "allBuildings",
    "buildingOfGroup", "logRun", "readRunLog", "now",
]

#: The steps a group goes through, in order. Each has a status in
#: ``GroupRecord.status``: pending / done / flagged / failed / skipped.
STEPS = ("group", "locate", "weather", "building", "plan", "floors", "gt")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Position(BaseModel):
    lat: float
    lon: float
    #: gps_entry (the last fixes before the phones went indoors), gps_median,
    #: neighbour / neighbours (borrowed from the groups just before / after),
    #: metadata (the old experiments' typed coordinates), building
    source: str
    fixes: int = 0
    note: str = ""


class Location(BaseModel):
    position: Position | None = None
    #: accurate fixes within the first STARTED_OUTDOORS_S of the walk; None:
    #: no phone recorded GPS
    started_outdoors: bool | None = None
    first_fix_s: float | None = None     #: from the walk's start to its first accurate fix
    fixes: int = 0                       #: accurate fixes, all phones
    site: str | None = None
    text: str = ""                       #: the old experiments' typed location
    #: satellite time minus the phones' clock (ms), when the clock is off by
    #: over an hour (the weather needs the real date); None: the clock is right
    clock_offset_ms: int | None = None


class Temperature(BaseModel):
    value_c: float | None = None         #: at the walk's middle
    min_c: float | None = None
    max_c: float | None = None
    source: str = ""
    lat: float | None = None             #: the (rounded) point asked for
    lon: float | None = None
    typed_c: float | None = None         #: what the old experiments had typed in


class GtRide(BaseModel):
    """One ride of the group's GT."""

    start_ms: int                        #: on the reference phone's clock
    end_ms: int
    direction: str
    height_m: float
    from_floor: str = ""
    to_floor: str = ""
    phones: int                          #: phones whose barometer found it
    agree: int                           #: phones whose walk gave this height
    snap_m: float | None = None          #: median distance snapped
    #: the height is the floors' (False: the barometer's at the temperature:
    #: no floors, or no floor within 1.5 m of where the ride ended)
    floor_match: bool = True
    flagged: bool = False
    #: each recording's own interval: experiment id -> [start_ms, end_ms]
    intervals: dict[str, list[int]] = {}


class GtSummary(BaseModel):
    made_at: str = ""
    building: str | None = None
    plan: str | None = None
    snapped: bool = False
    start_floor: str = ""
    start_floor_source: str = ""         #: given / metadata / entrance / best fit
    temperature_c: float | None = None   #: what the heights were worked out at
    gaps_walked: bool = True             #: the time between rides walked (stairs) or not
    reference: int | None = None         #: the phone whose clock the times are on
    offsets_ms: dict[str, int] = {}      #: experiment id -> its clock minus the reference's
    rides: list[GtRide] = []
    dropped: list[str] = []              #: rides left out, and why
    notes: list[str] = []


class SkipRide(BaseModel):
    """A ride the GT leaves out, listed by hand (a locate agent, the user):
    stairs, a ramp, or a ride in another building. ``at`` is a local time
    (Asia/Jerusalem, ``HH:MM:SS``) in the ride or within 20 s of it."""

    at: str
    reason: str

    @field_validator("at")
    @classmethod
    def _clockTime(cls, value: str) -> str:
        parts = value.strip().split(":")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"not a HH:MM:SS time: {value!r}")
        h, m, s = (int(p) for p in parts)
        if not (h < 24 and m < 60 and s < 60):
            raise ValueError(f"not a HH:MM:SS time: {value!r}")
        return f"{h:02d}:{m:02d}:{s:02d}"


class SplitRide(BaseModel):
    """A ride the GT cuts in two, listed by hand (the GT-review agents, the
    user): two rides with a short stop between them that every phone's
    barometer segmentor merged into one. ``at_ms`` is the middle of the stop
    (Unix-epoch ms) on recording ``experiment``'s clock; the first ride ends
    ``stop_s / 2`` before it and the second starts ``stop_s / 2`` after it."""

    at_ms: int
    experiment: int
    stop_s: float = 4.0
    reason: str

    @field_validator("stop_s")
    @classmethod
    def _stopLength(cls, value: float) -> float:
        if not 0.0 < value <= 120.0:
            raise ValueError(f"the stop must last 0–120 s, not {value}")
        return float(value)

    @property
    def at(self) -> str:
        """The stop's middle as a local ``HH:MM:SS``."""
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return (datetime.fromtimestamp(self.at_ms / 1000.0, ZoneInfo("Asia/Jerusalem"))
                .strftime("%H:%M:%S"))


class GroupRecord(BaseModel):
    group: ExperimentGroup
    location: Location | None = None
    temperature: Temperature | None = None
    building: str | None = None          #: a Building id
    start_floor: str | None = None       #: set by hand: overrides the inferred one
    skip_rides: list[SkipRide] = []      #: rides the GT leaves out (listed by hand)
    split_rides: list[SplitRide] = []    #: merged rides the GT cuts in two (listed by hand)
    #: what the old experiments had typed in (their first recording's
    #: ``recording_settings``): exp_name, location, start_floor,
    #: temperature_c, gramushka_path, experiment_type
    typed: dict[str, Any] = {}
    gt: GtSummary | None = None
    status: dict[str, str] = {}
    flags: list[str] = []
    log: list[str] = []

    @property
    def id(self) -> str:
        return self.group.id

    def note(self, step: str, text: str) -> None:
        self.log.append(f"{now()} {step}: {text}")

    def flag(self, name: str) -> None:
        if name not in self.flags:
            self.flags.append(name)


class Building(BaseModel):
    """A building the experiments were done in (written by the agents)."""

    model_config = ConfigDict(extra="allow")

    id: str
    name: str = ""
    address: str = ""
    city: str = ""
    block: str | None = None             #: gush
    parcel: str | None = None            #: helka
    lat: float | None = None
    lon: float | None = None
    groups: list[str] = []
    confidence: str = ""                 #: high / medium / low
    plans: list[str] = []                #: workspace keys of its plan PDFs
    plan: str | None = None              #: the one its floors are read from
    status: dict[str, str] = {}          #: locate / plan / floors
    sources: list[dict[str, Any]] = []   #: what was looked at: url, what, result
    notes: str = ""


# --------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------

def groupKey(groupId: str) -> str:
    if not groupId or "/" in groupId or groupId in (".", ".."):
        raise ValueError(f"not a group id: {groupId!r}")
    return f"groups/{groupId}.json"


def loadGroup(groupId: str) -> GroupRecord | None:
    try:
        return GroupRecord.model_validate(workspace.readJson(groupKey(groupId)))
    except (DataNotFoundError, ValidationError):
        return None


def saveGroup(record: GroupRecord) -> None:
    workspace.writeJson(groupKey(record.id), record.model_dump())


def saveIndex(records: list[GroupRecord]) -> None:
    workspace.writeJson("groups/index.json", {
        "made_at": now(),
        "groups": [{"id": r.id, "experiments": r.group.ids} for r in records]})


def _index() -> list[dict]:
    try:
        return workspace.readJson("groups/index.json")["groups"]
    except (DataNotFoundError, KeyError, TypeError):
        return []


def allGroups() -> list[GroupRecord]:
    """Every group of the index, earliest first."""
    records = (loadGroup(g["id"]) for g in _index())
    return [r for r in records if r is not None]


def groupOf(experimentId: int) -> GroupRecord | None:
    """The group the experiment is in; ``None`` before grouping."""
    eid = int(experimentId)
    for entry in _index():
        if eid in entry.get("experiments", []):
            return loadGroup(entry["id"])
    return None


def experimentFacts() -> dict[int, dict[str, Any]]:
    """For every grouped experiment: its ``group`` id, the group's weather
    ``temperature_c``, the one its GT's heights were worked out at
    (``gt_temperature_c``: maybe fitted to the floors) and its ``building``
    (one read of all the groups; the experiments list calls it once)."""
    facts = {}
    for record in allGroups():
        temperature = record.temperature.value_c if record.temperature else None
        used = record.gt.temperature_c if record.gt else None
        for eid in record.group.ids:
            facts[eid] = {"group": record.id, "temperature_c": temperature,
                          "gt_temperature_c": used, "building": record.building}
    return facts


def loadSites() -> dict[str, dict]:
    try:
        return workspace.readJson("groups/sites.json")
    except DataNotFoundError:
        return {}


def saveSites(sites: dict[str, dict]) -> None:
    workspace.writeJson("groups/sites.json", sites)


# --------------------------------------------------------------------------
# Buildings
# --------------------------------------------------------------------------

def buildingKey(buildingId: str) -> str:
    if not buildingId or "/" in buildingId or buildingId in (".", ".."):
        raise ValueError(f"not a building id: {buildingId!r}")
    return f"buildings/{buildingId}/building.json"


def planKey(buildingId: str, name: str) -> str:
    """Where a plan PDF of the building is kept."""
    buildingKey(buildingId)
    return f"buildings/{buildingId}/plans/{name}"


def loadBuilding(buildingId: str) -> Building | None:
    try:
        return Building.model_validate(workspace.readJson(buildingKey(buildingId)))
    except (DataNotFoundError, ValidationError):
        return None


def saveBuilding(building: Building) -> None:
    workspace.writeJson(buildingKey(building.id), building.model_dump())


def allBuildings() -> list[Building]:
    found = (loadBuilding(b) for b in workspace.children("buildings"))
    return [b for b in found if b is not None]


def buildingOfGroup(record: GroupRecord) -> Building | None:
    """The group's building: the one it names, else the first that lists it."""
    if record.building:
        return loadBuilding(record.building)
    for building in allBuildings():
        if record.id in building.groups:
            return building
    return None


# --------------------------------------------------------------------------
# The run log
# --------------------------------------------------------------------------

def logRun(step: str, subject: str, outcome: str, message: str = "",
           **extra: Any) -> None:
    """One line of ``groups/runlog.jsonl``: a step's outcome for a group,
    site or building (done / flagged / failed / skipped) and why."""
    path = workspace.root() / "groups" / "runlog.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"at": now(), "step": step, "subject": subject, "outcome": outcome,
            "message": message, **extra}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def readRunLog() -> list[dict]:
    path = workspace.root() / "groups" / "runlog.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
