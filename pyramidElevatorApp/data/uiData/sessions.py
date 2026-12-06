"""A session to analyse, by *target*: its data, loaded once and cached.

A target is a plain dict (the UI passes it through the browser):

* ``{"kind": "experiment", "id": 8}`` — a Supabase experiment, via dbFetchingExperiment.
* ``{"kind": "production", "run": "<run id>", "entrance": 0}`` — one house
  entrance of a production run (:mod:`pyramidElevatorApp.data.uiData.production.runs`).

Sensor data, reconstructed signals and the GT suggestions stay in this
process (a few sessions at a time); analyses, manual rides and the edits to
the found rides are stored in the target's workspace folder
(:mod:`pyramidElevatorApp.data.uiData.workspace`).

A target's *segments* (:func:`segments`) are its analysis's found rides as
edited — some deleted, some moved to a new interval and predicted again
(:func:`deleteSegments`, :func:`editSegment`; :func:`restoreFound` undoes
both) — and its manual rides.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

import pandas as pd

from pydantic import BaseModel, Field, ValidationError

from pyramidElevatorDist.exceptions import DataNotFoundError, PyramidElevatorDistError
from pyramidElevatorDist.signal import reconstructedSignal
from pyramidElevatorApp.data.uiData import gramushka, rides, workspace
from pyramidElevatorApp.data.dbFetching import SensorData
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import getSensorData
from pyramidElevatorApp.data.uiData.gt import notInGt
from pyramidElevatorApp.data.uiData.production import runs
from pyramidElevatorApp.data.uiData.rides import Analysis, Ride

__all__ = [
    "experimentTarget", "entranceTarget", "checkTarget", "prefix",
    "loadSession", "getAnalysis", "manualRides", "saveManualRides", "addManualSegment",
    "predictManual", "gtRide", "gtSuggestions", "rideDetail", "reconstructed",
    "clearCache", "SegmentEdits", "loadEdits", "segments", "segmentsOf", "storedSegments",
    "deleteSegments", "editSegment", "restoreFound", "currentRun", "gramushkaView",
]

#: Sessions and reconstructed signals kept in memory.
_CACHED_ITEMS = 8
_SESSION_SENSORS = ("accelerometer", "gyroscope", "magnetometer", "barometer", "gps")


def experimentTarget(experimentId: int) -> dict:
    return {"kind": "experiment", "id": int(experimentId)}


def entranceTarget(runId: str, index: int) -> dict:
    return {"kind": "production", "run": str(runId), "entrance": int(index)}


def checkTarget(target: Any) -> dict:
    """``target`` as a well-formed target dict, or :class:`ValueError`."""
    if isinstance(target, dict):
        if target.get("kind") == "experiment":
            return experimentTarget(target["id"])
        if target.get("kind") == "production":
            return entranceTarget(target["run"], target["entrance"])
    raise ValueError(f"not an analysis target: {target!r}")


def prefix(target: dict) -> str:
    """The target's folder in the workspace."""
    target = checkTarget(target)
    if target["kind"] == "experiment":
        return workspace.experimentPrefix(target["id"])
    return workspace.entrancePrefix(target["run"], target["entrance"])


def _key(target: dict) -> tuple:
    target = checkTarget(target)
    return tuple(sorted(target.items()))


# --------------------------------------------------------------------------
# Sensor data
# --------------------------------------------------------------------------

def loadSession(target: dict) -> SensorData:
    """The target's sensors and GPS (``None`` where there are none)."""
    return _cached(("session", _key(target)), lambda: _load(_key(target)))


def _load(key: tuple) -> SensorData:
    target = dict(key)
    if target["kind"] == "experiment":
        return getSensorData(target["id"], sensors=_SESSION_SENSORS)
    return runs.loadEntranceSession(target["run"], target["entrance"])


def reconstructed(target: dict, method: str) -> pd.DataFrame | None:
    """The whole-trace vertical acceleration the accelerometer graph shows
    (:func:`pyramidElevatorDist.reconstructedSignal`); ``None`` without an
    accelerometer."""
    return _cached(("reconstructed", _key(target), method),
                   lambda: _reconstruct(loadSession(target), method))


def gtSuggestions(target: dict, gt: pd.DataFrame | None) -> list[Ride]:
    """The rides the barometer finds in the target that overlap no ride of
    ``gt``, each with the barometric height difference."""
    found = _cached(("barometerRides", _key(target)),
                    lambda: rides.barometerRides(loadSession(target)))
    return notInGt(found, gt)


def rideDetail(target: dict, startMs: float, endMs: float,
               direction: str) -> rides.RideDetail:
    """One ride of the target in detail (:func:`pyramidElevatorApp.data.uiData.rides.rideDetail`),
    computed once per ride (a fit takes a second or two)."""
    key = ("detail", _key(target), round(float(startMs)), round(float(endMs)), direction)
    return _cached(key, lambda: rides.rideDetail(loadSession(target), startMs,
                                                 endMs, direction),
                   _DETAILS, _CACHED_DETAILS)


def gramushkaView(target: dict) -> gramushka.GramushkaView:
    """The experiment's gramushka, its floors and its GT rides (as saved)
    walked over them, with the session's barometer
    (:func:`pyramidElevatorApp.data.uiData.gramushka.experimentGramushka`)."""
    target = checkTarget(target)
    if target["kind"] != "experiment":
        raise ValueError("only experiments have a gramushka")
    return gramushka.experimentGramushka(target["id"], loadSession(target).barometer)


def _reconstruct(session: SensorData, method: str) -> pd.DataFrame | None:
    if session.accelerometer is None or not len(session.accelerometer):
        return None
    gyro = (session.gyroscope if session.gyroscope is not None
            and len(session.gyroscope) else None)
    try:
        return reconstructedSignal(session.accelerometer, gyro,
                                   method if gyro is not None else "none")
    except PyramidElevatorDistError:
        return None


# The Dash server answers callbacks on several threads, and a screen's
# callbacks all ask for the same session at once: one lock makes the first
# load it and the rest wait for it.
_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_DETAILS: OrderedDict[tuple, Any] = OrderedDict()
_CACHED_DETAILS = 32
_LOCK = threading.RLock()


def _cached(key: tuple, load, cache: OrderedDict = _CACHE, size: int = _CACHED_ITEMS):
    with _LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = load()
        cache[key] = value
        while len(cache) > size:
            cache.popitem(last=False)
        return value


def clearCache() -> None:
    with _LOCK:
        _CACHE.clear()
        _DETAILS.clear()


# --------------------------------------------------------------------------
# Analyses and manual rides
# --------------------------------------------------------------------------

def getAnalysis(target: dict, segmentor: str, predictor: str,
                forceUpdate: bool = False) -> Analysis:
    """The stored analysis of the target with these algorithms; computed
    (and stored) when there is none, it is from an older format, or
    ``forceUpdate``."""
    key = workspace.analysisKey(prefix(target), segmentor, predictor)
    if not forceUpdate and workspace.exists(key):
        try:
            return Analysis.model_validate(workspace.readJson(key))
        except ValidationError:
            pass   # stored by an older version: analyse again
    result = rides.analyze(loadSession(target), segmentor, predictor)
    workspace.writeJson(key, result.model_dump())
    return result


def predictManual(target: dict, startMs: float, endMs: float,
                  direction: str = "auto", predictor: str = rides.DEFAULT_PREDICTOR,
                  rideId: str | None = None) -> Ride:
    """The Δh of a hand-marked interval of the target
    (:func:`pyramidElevatorApp.data.uiData.rides.predictManual`)."""
    return rides.predictManual(loadSession(target), startMs, endMs, direction,
                               predictor, rideId)


def gtRide(target: dict, startMs: float, endMs: float, direction: str = "auto",
           predictor: str = rides.DEFAULT_PREDICTOR) -> Ride:
    """A marked interval of the target as a GT ride (:func:`pyramidElevatorApp.data.uiData.rides.gtRide`)."""
    return rides.gtRide(loadSession(target), startMs, endMs, direction, predictor)


def manualRides(target: dict) -> list[Ride]:
    key = f"{prefix(target)}/manualRides.json"
    try:
        return [Ride.model_validate(r) for r in workspace.readJson(key)]
    except (DataNotFoundError, ValidationError):
        return []


def saveManualRides(target: dict, manual: list[Ride]) -> None:
    workspace.writeJson(f"{prefix(target)}/manualRides.json",
                        [r.model_dump() for r in manual])


def addManualSegment(target: dict, startMs: float, endMs: float,
                     direction: str = "auto",
                     predictor: str = rides.DEFAULT_PREDICTOR) -> Ride:
    """Add ``[startMs, endMs]`` to the target as a manual segment, with its
    Δh from ``predictor`` (``direction`` "auto" works it out), and store
    it. Raises :class:`ValueError` with a message for the user."""
    existing = {r.id for r in manualRides(target)}
    rideId = f"manual-{int(time.time() * 1000)}"
    while rideId in existing:
        rideId += "b"
    ride = predictManual(target, startMs, endMs, direction, predictor, rideId)
    saveManualRides(target, manualRides(target) + [ride])
    return ride


# --------------------------------------------------------------------------
# Segments: the found rides as edited, and the manual rides
# --------------------------------------------------------------------------

class SegmentEdits(BaseModel):
    """What was changed in one analysis's found rides, by ride id: the ones
    deleted, and the ones moved to a new interval (with their new Δh)."""

    deleted: list[str] = Field(default_factory=list)
    edited: dict[str, Ride] = Field(default_factory=dict)


def _editsKey(target: dict, segmentor: str, predictor: str) -> str:
    key = workspace.analysisKey(prefix(target), segmentor, predictor)
    return key[:-len(".json")] + ".edits.json"


def loadEdits(target: dict, segmentor: str, predictor: str) -> SegmentEdits:
    key = _editsKey(target, segmentor, predictor)
    try:
        return SegmentEdits.model_validate(workspace.readJson(key))
    except (DataNotFoundError, ValidationError):
        return SegmentEdits()


def _saveEdits(target: dict, segmentor: str, predictor: str, edits: SegmentEdits) -> None:
    key = _editsKey(target, segmentor, predictor)
    if edits.deleted or edits.edited:
        workspace.writeJson(key, edits.model_dump())
    else:
        workspace.delete(key)


def _applied(found: list[Ride], edits: SegmentEdits) -> list[Ride]:
    return [edits.edited.get(r.id, r) for r in found if r.id not in edits.deleted]


def segments(target: dict, segmentor: str, predictor: str) -> list[Ride]:
    """The target's segments in time order: the found rides of its analysis
    with these algorithms (:func:`getAnalysis`), as edited, and its manual
    rides."""
    return segmentsOf(target, getAnalysis(target, segmentor, predictor))


def segmentsOf(target: dict, analysis: Analysis) -> list[Ride]:
    """:func:`segments` of an analysis already at hand."""
    edits = loadEdits(target, analysis.segmentor, analysis.predictor)
    out = _applied(analysis.rides, edits) + manualRides(target)
    return sorted(out, key=lambda r: r.start_ms)


def storedSegments(target: dict, segmentor: str, predictor: str) -> list[Ride] | None:
    """:func:`segments` when the analysis is stored; ``None`` when it isn't
    (nothing is computed)."""
    key = workspace.analysisKey(prefix(target), segmentor, predictor)
    if not workspace.exists(key):
        return None
    try:
        return segmentsOf(target, Analysis.model_validate(workspace.readJson(key)))
    except ValidationError:
        return None


def deleteSegments(target: dict, segmentor: str, predictor: str,
                   ids: Any) -> int:
    """Delete the segments with these ids: a manual ride is removed, a found
    ride is marked deleted (:func:`restoreFound` brings it back). Returns
    how many were deleted."""
    ids = {str(i) for i in ids or ()}
    manual = manualRides(target)
    kept = [r for r in manual if r.id not in ids]
    if len(kept) != len(manual):
        saveManualRides(target, kept)
    foundIds = {r.id for r in getAnalysis(target, segmentor, predictor).rides}
    edits = loadEdits(target, segmentor, predictor)
    gone = (ids & foundIds) - set(edits.deleted)
    if gone:
        edits.deleted = sorted(set(edits.deleted) | gone)
        for rideId in gone:
            edits.edited.pop(rideId, None)
        _saveEdits(target, segmentor, predictor, edits)
    return len(manual) - len(kept) + len(gone)


def editSegment(target: dict, segmentor: str, predictor: str, rideId: str,
                startMs: float, endMs: float, direction: str = "auto") -> Ride:
    """Move segment ``rideId`` to ``[startMs, endMs]`` and predict its Δh
    again with ``predictor`` (``direction`` "auto" works it out again). A
    manual ride stays manual; a found ride becomes ``edited``. Raises
    :class:`ValueError` with a message for the user."""
    ride = rides.predictManual(loadSession(target), startMs, endMs, direction,
                               predictor, rideId)
    manual = manualRides(target)
    if any(r.id == rideId for r in manual):
        saveManualRides(target, [ride if r.id == rideId else r for r in manual])
        return ride
    edits = loadEdits(target, segmentor, predictor)
    foundIds = {r.id for r in getAnalysis(target, segmentor, predictor).rides}
    if rideId not in foundIds or rideId in edits.deleted:
        raise ValueError(f"there is no segment {rideId!r} to edit")
    edited = ride.model_copy(update={"source": "edited"})
    edits.edited[rideId] = edited
    _saveEdits(target, segmentor, predictor, edits)
    return edited


def restoreFound(target: dict, segmentor: str, predictor: str) -> None:
    """Undo every delete and edit of the found rides (manual rides stay)."""
    workspace.delete(_editsKey(target, segmentor, predictor))


def currentRun(run: runs.Run) -> runs.Run:
    """``run`` with each entrance's counts (rides, accepted, net Δh,
    floors) from its segments as they are now: deleted rides gone, edited
    and manual ones counted. An entrance whose analysis isn't stored keeps
    the counts the run found."""
    entrances = []
    for entrance in run.entrances:
        found = storedSegments(entranceTarget(run.run_id, entrance.index),
                               run.segmentor, run.predictor)
        if found is None:
            entrances.append(entrance)
            continue
        totals = rides.summary(found)
        entrances.append(entrance.model_copy(update={
            "rides": totals.rides, "accepted": totals.accepted,
            "net_height_m": totals.net_height_m, "floors": totals.floors}))
    return run.model_copy(update={"entrances": entrances})
