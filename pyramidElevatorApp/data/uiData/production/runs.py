"""Production runs: a user's GPS -> house entrances -> one analysis each.

:func:`createRun` fetches the user's GPS (production data:
:mod:`pyramidElevatorApp.data.dbFetching.dbFetchProd`), finds where they
switched between staying and moving with the ``gps_stay`` detector and
:func:`~pyramidElevatorDist.utils.findPossibleHouseEntrance.findPossibleHouseEntrance`,
then for every such entrance fetches the sensors :data:`ENTRANCE_WINDOW_MIN`
minutes on each side and analyses them with the library
(:func:`pyramidElevatorApp.data.uiData.rides.analyze`: segment, predict every ride, net Δh).
Everything is stored under ``workspace/production/<run id>/``
(:mod:`pyramidElevatorApp.data.uiData.workspace`), which is where :func:`listRuns` finds the
recent runs; that includes what the run page's map draws around each
entrance (:func:`entranceContexts`, built by :mod:`.entranceMap`).
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import pandas as pd
from pydantic import BaseModel

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorDist.utils.findPossibleHouseEntrance import findPossibleHouseEntrance
from pyramidElevatorApp.data.uiData import rides, workspace
from pyramidElevatorApp.data.dbFetching import SensorData, dbFetchProd
from pyramidElevatorApp.data.uiData.production import entranceMap
from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext
from pyramidElevatorApp.data.uiData.rides import DEFAULT_PREDICTOR, DEFAULT_SEGMENTOR, STREAMS

__all__ = ["Run", "Entrance", "ENTRANCE_WINDOW_MIN", "DATA_STREAMS", "createRun",
           "listRuns", "loadRun", "runGps", "loadEntranceSession", "stayTrack",
           "entranceContexts", "hasNoSensorData"]

log = logging.getLogger(__name__)

#: Where the GPS stay detector comes from (not on PyPI, and not in the
#: ``[all]`` extra: the repo is private).
GPS_STAY_GIT = "https://github.com/eyalyakir159/gps_stay.git"

#: A run analyses this many minutes of sensor data on each side of every
#: house entrance it finds.
ENTRANCE_WINDOW_MIN = 20

#: What an entrance's window can come back without: the four sensor streams
#: (:data:`~pyramidElevatorApp.data.uiData.rides.STREAMS`) and the GPS.
DATA_STREAMS = (*STREAMS, "gps")


class Entrance(BaseModel):
    """One house entrance of a run and the summary of its analysis."""

    index: int
    timestamp_ms: int
    direction: str                     #: move_to_stay (arrived) / stay_to_move (left)
    lat: float
    lon: float
    stay_duration_s: float
    distance_from_center_m: float | None = None
    crossed_unknown: bool = False
    window_start_ms: int
    window_end_ms: int
    rides: int = 0
    accepted: int = 0
    net_height_m: float | None = None
    floors: int | None = None
    error: str = ""
    #: the streams of :data:`DATA_STREAMS` the fetch brought no samples of in
    #: the window (``None``: not worked out yet, an older run; :func:`loadRun`
    #: fills it in)
    missing: list[str] | None = None
    #: the sensor fetch itself failed (``error`` says how)
    fetch_failed: bool = False


class Run(BaseModel):
    """What the user asked for and what was found."""

    run_id: str
    user_id: str
    start_ms: int
    end_ms: int
    center_lat: float | None = None
    center_lon: float | None = None
    created_ms: int
    segmentor: str
    predictor: str
    source_note: str = ""
    gps_fixes: int = 0
    entrances: list[Entrance] = []
    error: str = ""


# --------------------------------------------------------------------------
# Creating a run
# --------------------------------------------------------------------------

def createRun(userId: str, startMs: int, endMs: int,
              center: tuple[float, float] | None = None, *,
              segmentor: str = DEFAULT_SEGMENTOR,
              predictor: str = DEFAULT_PREDICTOR) -> Run:
    """Run the production pipeline for ``userId`` over ``[startMs, endMs]``
    (Unix-epoch ms) and store it. ``center`` (lat, lon) keeps only the
    entrances within 1 km of it. Raises :class:`ValueError` for bad input;
    problems with the data end up in the run's ``error`` instead."""
    userId = str(userId or "").strip()
    if not userId:
        raise ValueError("enter a user id")
    startMs, endMs = int(startMs), int(endMs)
    if endMs <= startMs:
        raise ValueError("the end time must be after the start time")
    if center is not None:
        center = (float(center[0]), float(center[1]))
        if not (-90 <= center[0] <= 90 and -180 <= center[1] <= 180):
            raise ValueError("lat must be in [-90, 90] and long in [-180, 180]")

    run = Run(run_id=_newRunId(userId), user_id=userId, start_ms=startMs,
              end_ms=endMs, center_lat=center[0] if center else None,
              center_lon=center[1] if center else None,
              created_ms=int(time.time() * 1000), segmentor=segmentor,
              predictor=predictor, source_note=dbFetchProd.sourceNote())
    prefix = workspace.runPrefix(run.run_id)

    gps = dbFetchProd.fetchGps(userId, startMs, endMs)
    workspace.writeFrame(f"{prefix}/gps.csv", gps)
    run.gps_fixes = len(gps)
    if not len(gps):
        run.error = "no GPS fixes in that time"
        _save(run)
        return run

    try:
        track, segments, transitions = _detect(gps, center)
    except ImportError as e:
        run.error = (f"the gps_stay detector isn't installed ({e}): pip install "
                     f"\"gps-stay @ git+{GPS_STAY_GIT}\" (a private repo)")
        _save(run)
        return run
    if not transitions:
        run.error = "no house entrance found in the GPS"
    _saveContexts(run.run_id, entranceMap.entranceContexts(track, segments, transitions))

    window_ms = ENTRANCE_WINDOW_MIN * 60_000
    for index, t in enumerate(transitions):
        entrance = Entrance(
            index=index, timestamp_ms=t.timestamp_ms, direction=t.direction,
            lat=t.lat, lon=t.lon, stay_duration_s=t.stay_duration_s,
            distance_from_center_m=(None if pd.isna(t.distance_from_center_m)
                                    else float(t.distance_from_center_m)),
            crossed_unknown=t.crossed_unknown,
            window_start_ms=t.timestamp_ms - window_ms,
            window_end_ms=t.timestamp_ms + window_ms)
        run.entrances.append(_analyseEntrance(run, entrance, gps))
        _save(run)  # a run that dies half-way still lists what it found
    _save(run)
    return run


def _analyseEntrance(run: Run, entrance: Entrance, gps: pd.DataFrame) -> Entrance:
    prefix = workspace.entrancePrefix(run.run_id, entrance.index)
    noGps = [] if _fixesIn(gps, entrance) else ["gps"]
    try:
        sensors = rides.streams(dbFetchProd.fetchSensorData(
            run.user_id, entrance.window_start_ms, entrance.window_end_ms))
    except Exception as e:  # the real fetch will fail in its own ways
        log.exception("fetching the sensors of entrance %d", entrance.index)
        return entrance.model_copy(update={
            "error": f"fetching sensors: {e}", "fetch_failed": True,
            "missing": [*STREAMS, *noGps]})
    for name, frame in sensors.items():
        if frame is not None:
            workspace.writeFrame(f"{prefix}/sensors/{name}.csv", frame)
    missing = [name for name in STREAMS if sensors.get(name) is None] + noGps
    result = rides.analyze(sensors, run.segmentor, run.predictor)
    workspace.writeJson(workspace.analysisKey(prefix, run.segmentor, run.predictor),
                        result.model_dump())
    totals = rides.summary(result.rides)
    return entrance.model_copy(update={
        "rides": totals.rides, "accepted": totals.accepted,
        "net_height_m": totals.net_height_m, "floors": totals.floors,
        "error": result.error, "missing": missing})


def _fixesIn(gps: pd.DataFrame | None, entrance: Entrance) -> int:
    """How many GPS fixes lie in the entrance's window."""
    if gps is None or not len(gps):
        return 0
    t = gps["timestamp_ms"]
    return int(((t >= entrance.window_start_ms) & (t <= entrance.window_end_ms)).sum())


def hasNoSensorData(entrance: Entrance) -> bool:
    """Whether the entrance's window came back with no sensor samples at
    all (or its fetch failed), so nothing could be analysed."""
    return entrance.fetch_failed or all(name in (entrance.missing or ()) for name in STREAMS)


def _detect(gps: pd.DataFrame, center: tuple[float, float] | None
            ) -> tuple[pd.DataFrame, list, list]:
    """The detector's input track, its stay / movement segments and the
    house entrances found in them."""
    from gps_stay import ProbabilisticStayDetector

    track = stayTrack(gps)
    if len(track) < 2:
        return track, [], []
    segments = ProbabilisticStayDetector().detect(track)
    return track, segments, findPossibleHouseEntrance(segments, center=center).transitions


def stayTrack(gps: pd.DataFrame) -> pd.DataFrame:
    """The detector's input: one fix per second (the most accurate one; the
    providers overlap), as UTC ``timestamp`` / ``lat`` / ``lon``, sorted
    (the detector doesn't sort)."""
    g = gps.dropna(subset=["latitude", "longitude"]).copy()
    g["second"] = g["timestamp_ms"] // 1000
    order = ["second", "accuracy"] if "accuracy" in g.columns else ["second"]
    g = g.sort_values(order, na_position="last").drop_duplicates("second")
    return pd.DataFrame({
        "timestamp": pd.to_datetime(g["timestamp_ms"].astype("int64"), unit="ms", utc=True),
        "lat": g["latitude"].astype(float),
        "lon": g["longitude"].astype(float),
    }).sort_values("timestamp", ignore_index=True)


def _newRunId(userId: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", userId).strip("-")[:40] or "user"
    stamp = time.strftime("%Y%m%d-%H%M%S")   # this computer's local time
    runId, n = f"{stamp}-{slug}", 2
    while workspace.exists(workspace.runPrefix(runId)):
        runId, n = f"{stamp}-{slug}-{n}", n + 1
    return runId


def _save(run: Run) -> None:
    workspace.writeJson(f"{workspace.runPrefix(run.run_id)}/run.json", run.model_dump())


def _contextsKey(runId: str) -> str:
    return f"{workspace.runPrefix(runId)}/entranceMap.json"


def _saveContexts(runId: str, contexts: list[EntranceContext]) -> None:
    workspace.writeJson(_contextsKey(runId), [c.model_dump() for c in contexts])


# --------------------------------------------------------------------------
# Reading runs back
# --------------------------------------------------------------------------

def listRuns() -> list[Run]:
    """Every stored run, newest first."""
    out = []
    for runId in workspace.children("production"):
        try:
            out.append(loadRun(runId))
        except (DataNotFoundError, ValueError) as e:
            log.warning("skipping run %s: %s", runId, e)
    return sorted(out, key=lambda r: r.created_ms, reverse=True)


def loadRun(runId: str) -> Run:
    run = Run.model_validate(workspace.readJson(f"{workspace.runPrefix(runId)}/run.json"))
    if any(e.missing is None for e in run.entrances):
        run = _withMissing(run)       # a run stored before ``missing`` was kept
        _save(run)
    return run


def _withMissing(run: Run) -> Run:
    """``run`` with each entrance's ``missing`` / ``fetch_failed`` worked out
    from what it stored: the sensor files a fetch wrote, the run's GPS."""
    gps = runGps(run.run_id)
    entrances = []
    for e in run.entrances:
        if e.missing is not None:
            entrances.append(e)
            continue
        prefix = workspace.entrancePrefix(run.run_id, e.index)
        missing = [name for name in STREAMS
                   if not workspace.exists(f"{prefix}/sensors/{name}.csv")]
        missing += [] if _fixesIn(gps, e) else ["gps"]
        entrances.append(e.model_copy(update={
            "missing": missing,
            "fetch_failed": e.fetch_failed or e.error.startswith("fetching sensors:")}))
    return run.model_copy(update={"entrances": entrances})


def runGps(runId: str) -> pd.DataFrame | None:
    key = f"{workspace.runPrefix(runId)}/gps.csv"
    if not workspace.exists(key):
        return None
    gps = workspace.readFrame(key)
    return gps if len(gps) else None


def loadEntranceSession(runId: str, index: int) -> SensorData:
    """An entrance's stored sensors, with the run's GPS over its window."""
    run = loadRun(runId)
    entrance = _entrance(run, index)
    prefix = workspace.entrancePrefix(runId, index)
    data: dict[str, Any] = {}
    for name in STREAMS:
        key = f"{prefix}/sensors/{name}.csv"
        data[name] = workspace.readFrame(key) if workspace.exists(key) else None
    gps = runGps(runId)
    if gps is not None:
        t = gps["timestamp_ms"]
        gps = gps[(t >= entrance.window_start_ms)
                  & (t <= entrance.window_end_ms)].reset_index(drop=True)
    return SensorData(**data, gps=gps if gps is not None and len(gps) else None)


def entranceContexts(runId: str) -> dict[int, EntranceContext]:
    """What the map draws around each entrance of the run, by entrance
    index. A run stored before these were kept gets them worked out again
    from its GPS (and stored); without the gps_stay detector there are none."""
    key = _contextsKey(runId)
    if workspace.exists(key):
        stored = [EntranceContext.model_validate(c) for c in workspace.readJson(key)]
        return {c.index: c for c in stored}
    run = loadRun(runId)
    gps = runGps(runId)
    if gps is None or not run.entrances:
        return {}
    center = None if run.center_lat is None else (run.center_lat, run.center_lon)
    try:
        track, segments, transitions = _detect(gps, center)
    except ImportError:
        return {}
    # The entrances are the transitions the detector finds again, in order;
    # match them on their time and direction all the same.
    contexts = entranceMap.entranceContexts(track, segments, transitions)
    byKey = {(t.timestamp_ms, t.direction): c for t, c in zip(transitions, contexts)}
    matched = []
    for entrance in run.entrances:
        context = byKey.get((entrance.timestamp_ms, entrance.direction))
        if context is not None:
            matched.append(context.model_copy(update={"index": entrance.index}))
    _saveContexts(runId, matched)
    return {c.index: c for c in matched}


def _entrance(run: Run, index: int) -> Entrance:
    for entrance in run.entrances:
        if entrance.index == int(index):
            return entrance
    raise DataNotFoundError(f"run {run.run_id} has no entrance {index}.")
