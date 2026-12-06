"""Cache-or-fetch access to the experiments.

Every getter first looks in the storage (:func:`.storage.getStorage`, the
local CSV folder by default). When the data is there it is read from it;
otherwise it is fetched from Supabase / Firebase (:mod:`.remote`), stored,
and read back, so a result is identical whether or not it came from the
cache. ``forceUpdate=True`` always refetches and overwrites the local copy.

Experiment ids are the ids of the Supabase sessions table.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, fields
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from pyramidElevatorDist.exceptions import DataNotFoundError, InputTypeError

from ..sensorData import SensorData
from . import remote
from .storage import experimentsKey, getStorage, gramushkaKey, gtKey, sensorKey

__all__ = [
    "SensorData", "SENSORS", "ALL_SENSORS",
    "getExperiments", "getMetadata", "getGt", "pushGt",
    "getSensors", "getGps", "getNmea", "getSensorData", "isStoredLocally",
    "Gramushka", "getGramushka",
    "GT_TYPES", "DEFAULT_LABELED_BY",
]

log = logging.getLogger(__name__)

Metadata = Mapping[str, Any]

#: The ride types a GT row may have.
GT_TYPES = ("up", "down")
#: ``labeled_by`` of rides pushed from this repo (the web app writes the user).
DEFAULT_LABELED_BY = "research-ui"


#: The sensors :func:`getSensors` returns.
SENSORS: tuple[str, ...] = remote.SENSORS
#: Everything :func:`getSensorData` can load: :data:`SENSORS`, GPS and NMEA.
ALL_SENSORS: tuple[str, ...] = tuple(f.name for f in fields(SensorData))


# --------------------------------------------------------------------------
# Experiments and their metadata
# --------------------------------------------------------------------------

def getExperiments(forceUpdate: bool = False,
                   includeDeleted: bool = False) -> pd.DataFrame:
    """The experiments table: one row per experiment (``id``, ``username``,
    ``start_time``, ``device_model``, ``files``, ``recording_settings``,
    review state, …). Experiments deleted in the web app are left out unless
    ``includeDeleted``."""
    storage, key = getStorage(), experimentsKey()
    if forceUpdate or not storage.exists(key):
        log.info("fetching the experiments table from Supabase")
        storage.write(key, remote.fetchExperiments())
    table = storage.read(key, jsonColumns=remote.JSON_COLUMNS)
    if not includeDeleted and "deleted_at" in table.columns:
        table = table[table["deleted_at"].isna()].reset_index(drop=True)
    return table


def getMetadata(experimentId: int, forceUpdate: bool = False) -> dict[str, Any]:
    """One experiment's row of the experiments table, as a dict. An id the
    local table doesn't know triggers one refresh from Supabase (the
    experiment may be newer than the local copy)."""
    eid = _experimentId(experimentId)
    table = getExperiments(forceUpdate=forceUpdate, includeDeleted=True)
    rows = table[table["id"] == eid]
    if rows.empty and not forceUpdate:
        table = getExperiments(forceUpdate=True, includeDeleted=True)
        rows = table[table["id"] == eid]
    if rows.empty:
        raise DataNotFoundError(f"no experiment with id {eid}.")
    return {col: _plain(value) for col, value in rows.iloc[0].items()}


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

def getGt(experimentId: int, forceUpdate: bool = False) -> pd.DataFrame:
    """The labelled rides of an experiment: ``start_ms``, ``end_ms``
    (Unix-epoch ms), ``type`` (``up`` / ``down``), ``height_diff_m``,
    ``description``, ``labeled_by``, ``updated_at``. Empty when nobody
    labelled it. Labels edited later in the web app need ``forceUpdate``."""
    eid = _experimentId(experimentId)
    storage, key = getStorage(), gtKey(eid)
    if forceUpdate or not storage.exists(key):
        getMetadata(eid)  # unknown ids raise instead of an empty GT
        log.info("fetching the GT of experiment %d from Supabase", eid)
        storage.write(key, remote.fetchGt(eid))
    return storage.read(key)


def pushGt(experimentId: int, gt: pd.DataFrame,
           labeledBy: str = DEFAULT_LABELED_BY) -> pd.DataFrame:
    """Replace the experiment's GT in Supabase with ``gt`` and refresh the
    local copy; returns the new GT as :func:`getGt` reads it.

    ``gt`` needs ``start_ms`` < ``end_ms`` (Unix-epoch ms), ``type``
    (``up`` / ``down``) and ``height_diff_m`` (may be empty);
    ``description`` is optional. Like the Shaft Lab web app, an experiment
    approved there is refused (:class:`PermissionError`): reopen it first.
    """
    eid = _experimentId(experimentId)
    rows = _validGt(gt)
    if getMetadata(eid, forceUpdate=True).get("approved_at"):
        raise PermissionError(
            f"experiment {eid} is approved in the web app; reopen it there "
            f"before changing its GT.")
    log.info("pushing %d GT rides of experiment %d to Supabase", len(rows), eid)
    remote.pushGt(eid, rows, labeledBy)
    return getGt(eid, forceUpdate=True)


def _validGt(gt: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(gt, pd.DataFrame):
        raise InputTypeError(f"gt must be a DataFrame, got {type(gt).__name__}.")
    missing = [c for c in ("start_ms", "end_ms", "type") if c not in gt.columns]
    if missing:
        raise InputTypeError(f"gt is missing the columns {missing}.")
    rows = gt.copy()
    if "height_diff_m" not in rows.columns:
        rows["height_diff_m"] = np.nan
    if "description" not in rows.columns:
        rows["description"] = None
    start = pd.to_numeric(rows["start_ms"], errors="coerce")
    end = pd.to_numeric(rows["end_ms"], errors="coerce")
    bad = ~(np.isfinite(start) & np.isfinite(end) & (end > start))
    if bad.any():
        raise ValueError(f"GT rows {list(np.flatnonzero(bad.to_numpy()))} need "
                         f"start_ms < end_ms.")
    badType = ~rows["type"].isin(GT_TYPES)
    if badType.any():
        raise ValueError(f"GT rows {list(np.flatnonzero(badType.to_numpy()))} "
                         f"need type in {GT_TYPES}.")
    rows["start_ms"], rows["end_ms"] = start, end
    rows["height_diff_m"] = pd.to_numeric(rows["height_diff_m"], errors="coerce")
    return rows.sort_values("start_ms", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Sensor data
# --------------------------------------------------------------------------

def getSensors(experimentId: int, forceUpdate: bool = False,
               sensors: Iterable[str] = SENSORS) -> dict[str, pd.DataFrame | None]:
    """The accelerometer, gyroscope and magnetometer (``timestamp_ms, x, y,
    z``: m/s², rad/s, µT) and the barometer (``timestamp_ms, pressure`` in
    hPa, plus the phone's ``altitude``), keyed by name; or only those in
    ``sensors``. A sensor the experiment has no file for is ``None``."""
    eid = _experimentId(experimentId)
    return _sensors(eid, _checked(sensors, SENSORS), forceUpdate,
                    _lazyMetadata(eid))


def getGps(experimentId: int, forceUpdate: bool = False) -> pd.DataFrame | None:
    """The location fixes: ``timestamp_ms``, ``timeUTC``, ``provider``,
    ``latitude``, ``longitude``, ``altitude``, ``speed``, ``bearing``,
    ``accuracy``; ``None`` if the experiment has none."""
    eid = _experimentId(experimentId)
    return _single(eid, "gps", remote.fetchGps, forceUpdate, _lazyMetadata(eid))


def getNmea(experimentId: int, forceUpdate: bool = False) -> pd.DataFrame | None:
    """The NMEA log: ``timestamp_ms``, ``type``, ``sentence``; ``None`` if the
    experiment has none."""
    eid = _experimentId(experimentId)
    return _single(eid, "nmea", remote.fetchNmea, forceUpdate, _lazyMetadata(eid))


def getSensorData(experimentId: int, forceUpdate: bool = False,
                  sensors: Iterable[str] = ALL_SENSORS) -> SensorData:
    """:func:`getSensors`, :func:`getGps` and :func:`getNmea` in one
    :class:`SensorData`; ``sensors`` limits what is loaded (default:
    :data:`ALL_SENSORS`)."""
    eid = _experimentId(experimentId)
    return _sensorData(eid, _checked(sensors, ALL_SENSORS), forceUpdate,
                       _lazyMetadata(eid))


def isStoredLocally(experimentId: int) -> bool:
    """Whether the experiment's sensor data is in the local storage (its
    accelerometer was fetched before), so opening it needs no download."""
    return getStorage().exists(sensorKey(_experimentId(experimentId), "accelerometer"))


def _sensorData(eid: int, sensors: tuple[str, ...], forceUpdate: bool,
                metadata: Callable[[], Metadata]) -> SensorData:
    data = _sensors(eid, tuple(s for s in sensors if s in SENSORS),
                    forceUpdate, metadata)
    if "gps" in sensors:
        data["gps"] = _single(eid, "gps", remote.fetchGps, forceUpdate, metadata)
    if "nmea" in sensors:
        data["nmea"] = _single(eid, "nmea", remote.fetchNmea, forceUpdate, metadata)
    return SensorData(**data)


def _sensors(eid: int, sensors: tuple[str, ...], forceUpdate: bool,
             metadata: Callable[[], Metadata]) -> dict[str, pd.DataFrame | None]:
    """Each sensor is stored on its own; the ones not stored yet come from
    one :func:`.remote.fetchSensors` call."""
    storage = getStorage()
    out: dict[str, pd.DataFrame | None] = {}
    missing = []
    for sensor in sensors:
        key = sensorKey(eid, sensor)
        if not forceUpdate and storage.exists(key):
            out[sensor] = storage.read(key)
        else:
            missing.append(sensor)
    if missing:
        meta = metadata()
        present = [s for s in missing if _hasFile(meta, s)]
        fetched = remote.fetchSensors(meta, present) if present else {}
        for sensor in missing:
            out[sensor] = _store(sensorKey(eid, sensor), fetched.get(sensor))
    return {s: out[s] for s in sensors}


def _single(eid: int, sensor: str,
            fetch: Callable[[Metadata], pd.DataFrame | None],
            forceUpdate: bool,
            metadata: Callable[[], Metadata]) -> pd.DataFrame | None:
    storage, key = getStorage(), sensorKey(eid, sensor)
    if not forceUpdate and storage.exists(key):
        return storage.read(key)
    meta = metadata()
    return _store(key, fetch(meta) if _hasFile(meta, sensor) else None)


def _store(key: str, frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Write ``frame`` and return it as read back from the storage."""
    if frame is None:
        return None
    storage = getStorage()
    storage.write(key, frame)
    return storage.read(key)


def _hasFile(metadata: Metadata, sensor: str) -> bool:
    return bool((metadata.get("files") or {}).get(remote.SENSOR_FILES[sensor]))


# --------------------------------------------------------------------------
# The gramushka (the building's plan, a PDF)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Gramushka:
    """An experiment's gramushka PDF."""

    path: str                                #: where it is in the bucket
    data: bytes = field(repr=False)          #: the PDF

    @property
    def name(self) -> str:
        """``haari3`` for ``web-assets/gramushka/buildings/haari3.pdf``."""
        return PurePosixPath(self.path).stem


def getGramushka(experimentId: int, forceUpdate: bool = False) -> Gramushka | None:
    """The experiment's gramushka: a PDF uploaded for it in the web app, else
    its building's plan (see :func:`.remote.gramushkaPaths`); ``None`` when
    it has neither. A building's plan is stored once for all its
    experiments. A PDF uploaded after the building's plan was stored needs
    ``forceUpdate``."""
    eid = _experimentId(experimentId)
    meta = getMetadata(eid)
    storage = getStorage()
    if not forceUpdate:
        for path in remote.gramushkaPaths(meta):
            key = gramushkaKey(remote.gramushkaName(path))
            if storage.exists(key):
                return Gramushka(path, storage.readBytes(key))
    found = remote.fetchGramushka(meta)
    if found is None:
        return None
    path, data = found
    key = gramushkaKey(remote.gramushkaName(path))
    storage.writeBytes(key, data)
    return Gramushka(path, storage.readBytes(key))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _checked(sensors: Iterable[str], known: tuple[str, ...]) -> tuple[str, ...]:
    sensors = (sensors,) if isinstance(sensors, str) else tuple(sensors)
    unknown = sorted(set(sensors) - set(known))
    if unknown:
        raise InputTypeError(f"unknown sensors {unknown}; known: {list(known)}")
    return tuple(dict.fromkeys(sensors))  # drop duplicates, keep the order


def _lazyMetadata(eid: int,
                  metadata: Metadata | None = None) -> Callable[[], Metadata]:
    """The experiment's metadata, looked up only if a fetch needs it."""
    cache = {} if metadata is None else {"m": metadata}

    def get() -> Metadata:
        if "m" not in cache:
            cache["m"] = getMetadata(eid)
        return cache["m"]
    return get


def _experimentId(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    raise InputTypeError(
        f"an experiment id is an int (the Supabase session id), got {value!r}.")


def _plain(value: Any) -> Any:
    """A table cell as a plain Python value; missing -> ``None``."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
