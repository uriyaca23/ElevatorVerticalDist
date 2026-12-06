"""Fetching a production user's data — DUMMY FOR NOW.

:func:`fetchGps` and :func:`fetchSensorData` are the only place production
runs get data from. Their signatures and return values are the contract;
to connect the real production source, replace their bodies, set
:data:`IS_DUMMY` to ``False`` and delete the dummy section at the bottom.
Nothing else in the app changes. Keys go in a git-ignored ``config.py``
next to this file (``pyramidElevatorApp/data/dbFetching/*/config.py`` is
ignored, and never built into the wheel).

Until then they return the data of one experiment,
:data:`DUMMY_EXPERIMENT_ID`, read through
:mod:`..dbFetchingExperiment`: ``userId`` is ignored, and a window that
doesn't overlap the experiment gets the whole experiment (so any times
typed into the UI produce a run).
"""
from __future__ import annotations

import logging

import pandas as pd

from pyramidElevatorDist import SegmentorInput

__all__ = ["fetchGps", "fetchSensorData", "sourceNote", "IS_DUMMY",
           "DUMMY_EXPERIMENT_ID", "GPS_COLUMNS", "STREAMS"]

log = logging.getLogger(__name__)

#: True while the functions below return dummy data.
IS_DUMMY = True
#: The columns of :func:`fetchGps` (``accuracy`` may be missing / NaN).
GPS_COLUMNS = ("timestamp_ms", "latitude", "longitude", "accuracy")
#: The streams of :func:`fetchSensorData`.
STREAMS = ("accelerometer", "gyroscope", "magnetometer", "barometer")


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------

def fetchGps(userId: str, startMs: int, endMs: int) -> pd.DataFrame:
    """The user's GPS fixes in ``[startMs, endMs]`` (Unix-epoch ms):
    ``timestamp_ms``, ``latitude``, ``longitude`` and, when known,
    ``accuracy`` (m), sorted by time. Empty when there are none."""
    return _dummyGps(startMs, endMs)                      # DUMMY: replace


def fetchSensorData(userId: str, startMs: int, endMs: int) -> SegmentorInput:
    """The user's accelerometer, gyroscope, magnetometer (``timestamp_ms, x,
    y, z``) and barometer (``timestamp_ms, pressure``) in ``[startMs,
    endMs]`` (Unix-epoch ms); a stream with no samples there is ``None``."""
    return _dummySensorData(startMs, endMs)               # DUMMY: replace


def sourceNote() -> str:
    """Where the data comes from, for the UI to show ("" for the real
    source)."""
    return (f"dummy data: experiment {DUMMY_EXPERIMENT_ID} stands in for every "
            f"user (pyramidElevatorApp/data/dbFetching/dbFetchProd/api.py)"
            ) if IS_DUMMY else ""


def _window(frame: pd.DataFrame, startMs: float, endMs: float) -> pd.DataFrame:
    """The rows in ``[startMs, endMs]``."""
    t = frame["timestamp_ms"]
    return frame[(t >= startMs) & (t <= endMs)].reset_index(drop=True)


# --------------------------------------------------------------------------
# DUMMY — delete once the real source is in
# --------------------------------------------------------------------------

#: The experiment the dummy data comes from: GPS with a house entrance
#: (stay -> movement) and all four phone sensors (shaft-4, 2026-11-26).
DUMMY_EXPERIMENT_ID = 529


def _dummyGps(startMs: int, endMs: int) -> pd.DataFrame:
    from ..dbFetchingExperiment import getGps

    gps = getGps(DUMMY_EXPERIMENT_ID)
    if gps is None:
        return pd.DataFrame(columns=list(GPS_COLUMNS))
    clipped = _window(gps, startMs, endMs)
    if not len(clipped):
        log.warning("dummy GPS: [%s, %s] misses experiment %d; returning all "
                    "of it", startMs, endMs, DUMMY_EXPERIMENT_ID)
        return gps.reset_index(drop=True)
    return clipped


def _dummySensorData(startMs: int, endMs: int) -> SegmentorInput:
    from ..dbFetchingExperiment import getSensors

    sensors = getSensors(DUMMY_EXPERIMENT_ID, sensors=STREAMS)
    clipped = {name: _window(frame, startMs, endMs) if frame is not None else None
               for name, frame in sensors.items()}
    if all(f is None or not len(f) for f in clipped.values()):
        log.warning("dummy sensors: [%s, %s] misses experiment %d; returning "
                    "all of it", startMs, endMs, DUMMY_EXPERIMENT_ID)
        clipped = sensors
    return SegmentorInput(**{name: f if f is not None and len(f) else None
                             for name, f in clipped.items()})
