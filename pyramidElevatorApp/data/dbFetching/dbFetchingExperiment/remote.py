"""Fetch from the remote sources, with no caching: the experiments table and
the GT from Supabase, the sensor files and the gramushka PDFs (building
plans) from the Firebase Storage bucket.
Everything comes back as a DataFrame; :mod:`.api` decides when to call
these and stores what they return.

Sensor frames are ``timestamp_ms`` (Unix-epoch ms) plus the file's value
columns, sorted by time.

The keys are secrets and the repository is public, so they are never in the
code: in a repo checkout they are in the git-ignored ``config.py`` next to
this file (never put into the wheel either); without it (an installed
package) they come from the environment variables in :data:`KEY_ENV`. Only
fetching and pushing need them.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import warnings
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

try:
    from . import config  # git-ignored: the keys (a repo checkout only)
except ImportError:
    config = None

__all__ = [
    "RemoteFetchError",
    "fetchExperiments", "fetchGt", "fetchSensors", "fetchGps", "fetchNmea",
    "fetchGramushka", "gramushkaPaths", "gramushkaName", "GRAMUSHKA_PREFIX",
    "pushGt", "upsertRows", "deleteRowsNotIn", "uploadFile",
    "parseSensorCsv", "parseGpsCsv", "parseNmea",
    "SENSORS", "SENSOR_FILES", "JSON_COLUMNS", "GT_COLUMNS",
]

log = logging.getLogger(__name__)

#: The sensors :func:`fetchSensors` returns.
SENSORS = ("accelerometer", "gyroscope", "magnetometer", "barometer")
#: Sensor name -> its key in the experiment's ``files`` column.
SENSOR_FILES: dict[str, str] = {
    "accelerometer": "accel",
    "gyroscope": "gyro",
    "magnetometer": "magnetic",
    "barometer": "barometer",
    "gps": "loc",
    "nmea": "nmea",
}
#: Value columns each of :data:`SENSORS` must have.
_REQUIRED = {"accelerometer": ("x", "y", "z"), "gyroscope": ("x", "y", "z"),
             "magnetometer": ("x", "y", "z"), "barometer": ("pressure",)}
#: Experiment-table columns holding JSON objects.
JSON_COLUMNS = ("files", "recording_settings", "device_details", "sensor_hardware")
#: Review-table columns merged into the experiments table.
REVIEW_COLUMNS = ("approved_at", "approved_by", "deleted_at", "deleted_by")
#: The GT frame: one row per labelled ride.
GT_COLUMNS = ("start_ms", "end_ms", "type", "height_diff_m", "description",
              "labeled_by", "updated_at")
DEFAULT_TIMEZONE = "Asia/Jerusalem"

_PAGE_SIZE = 1000
_TIMEOUT_S = 60
_EPOCH = pd.Timestamp(0, tz="UTC")


class RemoteFetchError(RuntimeError):
    """Supabase or Firebase failed to answer, or answered with an error."""


#: Key -> the environment variable that gives it.
KEY_ENV = {
    "SUPABASE_URL": "ELEVATOR_SUPABASE_URL",
    "SUPABASE_KEY": "ELEVATOR_SUPABASE_KEY",                     # the service-role key
    "FIREBASE_BUCKET": "ELEVATOR_FIREBASE_BUCKET",
    "FIREBASE_SERVICE_ACCOUNT": "ELEVATOR_FIREBASE_SERVICE_ACCOUNT",  # JSON, or a path to it
}
#: The Supabase tables (``config.py`` may name others).
TABLES = {"SESSIONS_TABLE": "shaft_sessions", "LABELS_TABLE": "shaft_labels",
          "REVIEW_TABLE": "shaft_session_review",
          # the experiment groups (web_data_collection/supabase/migrations/*_shaft_groups.sql)
          "GROUPS_TABLE": "shaft_groups", "GROUP_MEMBERS_TABLE": "shaft_group_members",
          "BUILDINGS_TABLE": "shaft_buildings", "PLANS_TABLE": "shaft_plans"}


def _key(name: str) -> Any:
    """A Supabase / Firebase setting: from ``config.py`` when there is one,
    else its environment variable (an installed package)."""
    if config is not None and getattr(config, name, None) is not None:
        return getattr(config, name)
    value = os.environ.get(KEY_ENV[name]) if name in KEY_ENV else None
    if value is None and name in TABLES:
        return TABLES[name]
    if value is None:
        raise RemoteFetchError(
            f"no {name}: set ${KEY_ENV[name]} (or, in a repo checkout, put it in "
            f"pyramidElevatorApp/data/dbFetching/dbFetchingExperiment/config.py).")
    if name == "FIREBASE_SERVICE_ACCOUNT" and isinstance(value, str):
        text = value.strip()
        if not text.startswith("{"):
            try:
                text = open(os.path.expanduser(text), encoding="utf-8").read()
            except OSError as e:
                raise RemoteFetchError(f"${KEY_ENV[name]}: {e}") from None
        try:
            value = json.loads(text)
        except ValueError as e:
            raise RemoteFetchError(f"${KEY_ENV[name]} is not the service-account "
                                   f"JSON: {e}") from None
    return value


# --------------------------------------------------------------------------
# Supabase
# --------------------------------------------------------------------------

def fetchExperiments() -> pd.DataFrame:
    """Every experiment: the Supabase sessions table (``id``, ``username``,
    ``start_time``, ``files``, ``device_model``, ``recording_settings``, …)
    with the web app's review state (``approved_at``, ``deleted_at``, …)
    merged in. Sorted by ``id``."""
    rows = _select(_key("SESSIONS_TABLE"), {"select": "*", "order": "id"})
    if rows is None:
        raise RemoteFetchError(
            f"Supabase table {_key('SESSIONS_TABLE')!r} does not exist.")
    frame = (pd.DataFrame(rows) if rows
             else pd.DataFrame({"id": pd.Series(dtype="int64")}))
    frame = frame.merge(_review(), how="left", left_on="id",
                        right_on="session_id").drop(columns="session_id")
    return frame.sort_values("id", kind="stable").reset_index(drop=True)


def fetchGt(experimentId: int) -> pd.DataFrame:
    """The labelled rides of one experiment (``start_ms``, ``end_ms``,
    ``type`` up/down, ``height_diff_m``, …), sorted by start. Time no ride
    covers is outside. Empty when nobody labelled the experiment."""
    rows = _select(_key("LABELS_TABLE"), {"select": ",".join(GT_COLUMNS),
                                         "session_id": f"eq.{int(experimentId)}",
                                         "order": "start_ms"})
    if rows is None:
        raise RemoteFetchError(
            f"Supabase table {_key('LABELS_TABLE')!r} does not exist.")
    frame = pd.DataFrame(rows, columns=list(GT_COLUMNS))
    frame = frame.astype({"start_ms": "int64", "end_ms": "int64",
                          "height_diff_m": "float64"})
    return frame.sort_values("start_ms", kind="stable").reset_index(drop=True)


def pushGt(experimentId: int, gt: pd.DataFrame, labeledBy: str) -> None:
    """Replace the experiment's labelled rides in Supabase with ``gt``, the
    way the Shaft Lab web app saves them: delete the session's rows, then
    insert ``gt``. ``gt`` needs ``start_ms``, ``end_ms``, ``type`` and
    ``height_diff_m`` (``description`` is optional); validate it first
    (:func:`.api.pushGt` does)."""
    eid = int(experimentId)
    _request("DELETE", _key("LABELS_TABLE"), params={"session_id": f"eq.{eid}"})
    if not len(gt):
        return
    now = pd.Timestamp.now(tz="UTC").isoformat()
    rows = [{
        "session_id": eid,
        "start_ms": int(round(float(row["start_ms"]))),
        "end_ms": int(round(float(row["end_ms"]))),
        "type": str(row["type"]),
        "height_diff_m": _jsonNumber(row.get("height_diff_m")),
        "description": _jsonText(row.get("description")),
        "labeled_by": labeledBy,
        "updated_at": now,
    } for row in gt.to_dict("records")]
    _request("POST", _key("LABELS_TABLE"), json=rows)


def _jsonNumber(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if pd.notna(out) else None


def _jsonText(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def upsertRows(tableKey: str, rows: Sequence[Mapping[str, Any]], onConflict: str,
               chunk: int = 500) -> None:
    """Insert ``rows`` into the table :data:`TABLES` names ``tableKey``, or
    update the row with the same ``onConflict`` column(s): every row needs
    the same keys."""
    for i in range(0, len(rows), chunk):
        _request("POST", _key(tableKey), params={"on_conflict": onConflict},
                 json=list(rows[i:i + chunk]),
                 prefer="resolution=merge-duplicates,return=minimal")


def deleteRowsNotIn(tableKey: str, column: str, keep: Sequence[Any]) -> None:
    """Delete the rows of the table :data:`TABLES` names ``tableKey`` whose
    ``column`` is not one of ``keep`` (rows left from an earlier push).
    Refuses an empty ``keep``: that would empty the table."""
    if not keep:
        raise ValueError(f"deleteRowsNotIn({tableKey!r}): nothing to keep; refusing to empty it")
    quoted = ",".join('"' + str(v).replace('\\', '\\\\').replace('"', '\\"') + '"' for v in keep)
    _request("DELETE", _key(tableKey), params={column: f"not.in.({quoted})"})


def _request(method: str, table: str, *, params: Mapping[str, Any] | None = None,
             json: Any = None, prefer: str = "return=minimal") -> None:
    """One PostgREST write (``DELETE`` / ``POST``) that returns nothing."""
    import requests

    headers = {"apikey": _key("SUPABASE_KEY"),
               "Authorization": f"Bearer {_key('SUPABASE_KEY')}",
               "Prefer": prefer}
    try:
        r = requests.request(method, f"{_key('SUPABASE_URL')}/rest/v1/{table}",
                             headers=headers, params=params or {}, json=json,
                             timeout=_TIMEOUT_S)
    except requests.RequestException as e:
        raise RemoteFetchError(
            f"Supabase {method} {table}: {type(e).__name__}: {e}") from None
    if not r.ok:
        raise RemoteFetchError(
            f"Supabase {method} {table}: HTTP {r.status_code}: {r.text[:300]}")


def _review() -> pd.DataFrame:
    rows = _select(_key("REVIEW_TABLE"), {"select": "*"})
    if not rows:  # no table, or nothing reviewed yet
        return pd.DataFrame({"session_id": pd.Series(dtype="int64"),
                             **{c: pd.Series(dtype=object) for c in REVIEW_COLUMNS}})
    return pd.DataFrame(rows).reindex(columns=["session_id", *REVIEW_COLUMNS])


def _select(table: str, params: Mapping[str, Any]) -> list[dict] | None:
    """All rows of a PostgREST query, page by page; ``None`` when the table
    doesn't exist."""
    import requests

    headers = {"apikey": _key("SUPABASE_KEY"),
               "Authorization": f"Bearer {_key('SUPABASE_KEY')}"}
    rows: list[dict] = []
    while True:
        try:
            r = requests.get(
                f"{_key('SUPABASE_URL')}/rest/v1/{table}", headers=headers,
                params={**params, "limit": _PAGE_SIZE, "offset": len(rows)},
                timeout=_TIMEOUT_S)
        except requests.RequestException as e:
            raise RemoteFetchError(
                f"Supabase {table}: {type(e).__name__}: {e}") from None
        if r.status_code == 404:
            return None
        if not r.ok:
            raise RemoteFetchError(
                f"Supabase {table}: HTTP {r.status_code}: {r.text[:300]}")
        page = r.json()
        rows.extend(page)
        if len(page) < _PAGE_SIZE:
            return rows


# --------------------------------------------------------------------------
# Firebase Storage
# --------------------------------------------------------------------------
# Each function takes the experiment's metadata: its ``files`` say where
# each sensor's file is. A sensor the experiment has no file for is ``None``.

def fetchSensors(metadata: Mapping[str, Any],
                 sensors: Iterable[str] = SENSORS) -> dict[str, pd.DataFrame | None]:
    """The accelerometer, gyroscope and magnetometer (``timestamp_ms, x, y,
    z``: m/s², rad/s, µT) and the barometer (``timestamp_ms, pressure`` in
    hPa, plus the phone's own ``altitude``), or the subset in ``sensors``."""
    out: dict[str, pd.DataFrame | None] = {}
    for sensor in sensors:
        if sensor not in _REQUIRED:
            raise ValueError(f"unknown sensor {sensor!r}; known: {list(SENSORS)}")
        text = _sensorText(metadata, sensor)
        out[sensor] = None if text is None else parseSensorCsv(text, _REQUIRED[sensor])
    return out


def fetchGps(metadata: Mapping[str, Any]) -> pd.DataFrame | None:
    """The location fixes (the ``loc`` file): ``timestamp_ms``, ``timeUTC``,
    ``provider``, ``latitude``, ``longitude``, ``altitude``, ``speed``,
    ``bearing``, ``accuracy``."""
    text = _sensorText(metadata, "gps")
    return None if text is None else parseGpsCsv(text)


def fetchNmea(metadata: Mapping[str, Any]) -> pd.DataFrame | None:
    """The raw NMEA log: ``timestamp_ms``, ``type`` (``GPGGA``, ``GPGSV``,
    …) and the whole ``sentence``."""
    text = _sensorText(metadata, "nmea")
    if text is None:
        return None
    settings = metadata.get("recording_settings") or {}
    return parseNmea(text, settings.get("timezone") or DEFAULT_TIMEZONE)


#: The bucket folder of the gramushka PDFs (the Shaft Lab web app's layout).
GRAMUSHKA_PREFIX = "web-assets/gramushka/"


def gramushkaPaths(metadata: Mapping[str, Any]) -> list[str]:
    """Where an experiment's gramushka may be, in the order the web app
    looks: a PDF uploaded for this experiment
    (``web-assets/gramushka/<id>.pdf``), then its building's plan
    (``recording_settings.gramushka_path``, shared by the building's
    experiments)."""
    paths = [f"{GRAMUSHKA_PREFIX}{int(metadata['id'])}.pdf"]
    shared = (metadata.get("recording_settings") or {}).get("gramushka_path")
    if shared and shared not in paths:
        paths.append(str(shared))
    return paths


def gramushkaName(path: str) -> str:
    """A gramushka PDF's name in the bucket's gramushka folder
    (``buildings/haari3.pdf``)."""
    return path[len(GRAMUSHKA_PREFIX):] if path.startswith(GRAMUSHKA_PREFIX) else path.rsplit("/", 1)[-1]


def fetchGramushka(metadata: Mapping[str, Any]) -> tuple[str, bytes] | None:
    """The experiment's gramushka PDF: ``(its path in the bucket, its
    bytes)`` from the first of :func:`gramushkaPaths` that exists; ``None``
    when there is none."""
    try:
        bucket = _storageClient().bucket(_key("FIREBASE_BUCKET"))
        for path in gramushkaPaths(metadata):
            blob = bucket.blob(path)
            if blob.exists():
                log.info("downloading gs://%s/%s", _key("FIREBASE_BUCKET"), path)
                return path, blob.download_as_bytes()
    except RemoteFetchError:
        raise
    except Exception as e:  # google.api_core errors, network errors
        raise RemoteFetchError(f"Firebase gramushka of experiment {metadata.get('id')}: "
                               f"{type(e).__name__}: {e}") from None
    return None


def _sensorText(metadata: Mapping[str, Any], sensor: str) -> str | None:
    path = (metadata.get("files") or {}).get(SENSOR_FILES[sensor])
    if not path:
        return None
    log.info("downloading gs://%s/%s", _key("FIREBASE_BUCKET"), path)
    try:
        blob = _storageClient().bucket(_key("FIREBASE_BUCKET")).blob(path)
        data = blob.download_as_bytes()
    except Exception as e:  # google.api_core errors, network errors
        raise RemoteFetchError(f"Firebase gs://{_key('FIREBASE_BUCKET')}/{path}: "
                               f"{type(e).__name__}: {e}") from None
    return data.decode("utf-8-sig")


def uploadFile(path: str, data: bytes, contentType: str) -> str:
    """Put ``data`` at ``path`` in the bucket: ``"uploaded"``, or
    ``"exists"`` when the same bytes are already there. A different file at
    ``path`` is never overwritten (:class:`RemoteFetchError`)."""
    import hashlib
    import base64

    try:
        blob = _storageClient().bucket(_key("FIREBASE_BUCKET")).blob(path)
        if blob.exists():
            blob.reload()
            md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
            if blob.md5_hash == md5:
                return "exists"
            raise RemoteFetchError(f"Firebase gs://{_key('FIREBASE_BUCKET')}/{path}: "
                                   f"a different file is already there; not overwritten")
        blob.chunk_size = 8 * 1024 * 1024        # a resumable upload, 8 MB at a time
        blob.upload_from_string(data, content_type=contentType, timeout=600)
    except RemoteFetchError:
        raise
    except Exception as e:  # google.api_core errors, network errors
        raise RemoteFetchError(f"Firebase gs://{_key('FIREBASE_BUCKET')}/{path}: "
                               f"{type(e).__name__}: {e}") from None
    return "uploaded"


@lru_cache(maxsize=1)
def _storageClient():
    with warnings.catch_warnings():
        # google-api-core warns at import that it will drop Python 3.10.
        warnings.filterwarnings("ignore", message=".*non-supported Python version.*")
        from google.cloud import storage
        from google.oauth2 import service_account
    info = _key("FIREBASE_SERVICE_ACCOUNT")
    credentials = service_account.Credentials.from_service_account_info(info)
    return storage.Client(project=info.get("project_id"), credentials=credentials)


# --------------------------------------------------------------------------
# Parsers (pure: text in, DataFrame out)
# --------------------------------------------------------------------------

def parseSensorCsv(text: str, required: Sequence[str]) -> pd.DataFrame:
    """A Skydex sensor CSV (``"timestamp","x","y","z"``; the time is ISO with
    a ``+HHMM`` offset) as ``timestamp_ms`` plus its numeric columns. Rows
    whose time or ``required`` value doesn't parse are dropped."""
    raw = _readCsv(text)
    _requireColumns(raw, ("timestamp", *required))
    frame = pd.DataFrame({"timestamp_ms": _epochMs(raw["timestamp"])})
    for col in raw.columns.drop("timestamp"):
        frame[col] = pd.to_numeric(raw[col], errors="coerce")
    return _finish(frame, required)


#: Text columns of the ``loc`` file; every other column is numeric.
_GPS_TEXT_COLUMNS = ("provider",)


def parseGpsCsv(text: str) -> pd.DataFrame:
    """The Skydex ``loc`` CSV as ``timestamp_ms`` plus its columns. Rows with
    no position (``Location services were off`` placeholders) are dropped."""
    raw = _readCsv(text)
    _requireColumns(raw, ("timestamp", "latitude", "longitude"))
    frame = pd.DataFrame({"timestamp_ms": _epochMs(raw["timestamp"])})
    for col in raw.columns.drop("timestamp"):
        frame[col] = (raw[col] if col in _GPS_TEXT_COLUMNS
                      else pd.to_numeric(raw[col], errors="coerce"))
    return _finish(frame, ("latitude", "longitude"))


# ``YYYYMMDDHHMMSSmmm|$SENTENCE*CS``; other lines (the user-info header) are skipped.
_NMEA_LINE = re.compile(r"^(\d{17})\|(\$.*?)\s*$")


def parseNmea(text: str, timezone: str = DEFAULT_TIMEZONE) -> pd.DataFrame:
    """The Skydex NMEA log as ``timestamp_ms``, ``type``, ``sentence``. Each
    line's prefix is the phone's wall clock with no zone; ``timezone`` (the
    experiment's) turns it into epoch ms."""
    stamps, sentences = [], []
    for line in text.splitlines():
        m = _NMEA_LINE.match(line)
        if m:
            stamps.append(m[1])
            sentences.append(m[2])
    local = pd.to_datetime(pd.Series(stamps, dtype=str),
                           format="%Y%m%d%H%M%S%f", errors="coerce")
    try:
        aware = local.dt.tz_localize(timezone, ambiguous="infer",
                                     nonexistent="shift_forward")
    except Exception:  # an ambiguous DST hour that can't be inferred
        aware = local.dt.tz_localize(timezone, ambiguous="NaT",
                                     nonexistent="shift_forward")
    frame = pd.DataFrame({
        "timestamp_ms": (aware - _EPOCH) / pd.Timedelta(milliseconds=1),
        "type": [s[1:].split(",", 1)[0].split("*", 1)[0] for s in sentences],
        "sentence": sentences,
    })
    return _finish(frame, ())


def _readCsv(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(_dropCutLastLine(text)), dtype=str,
                      skipinitialspace=True)
    raw.columns = [str(c).strip() for c in raw.columns]
    return raw


def _dropCutLastLine(text: str) -> str:
    """``text`` without its last line when an upload cut it off midway (no
    final newline, and an open quote or fewer fields than the header): such
    a line makes the whole file unreadable (experiment 477)."""
    if not text or text.endswith("\n"):
        return text
    cut = text.rfind("\n")
    if cut < 0:
        return text
    last, header = text[cut + 1:], text[:text.find("\n")]
    if last.count('"') % 2 or last.count(",") < header.count(","):
        return text[:cut + 1]
    return text


def _requireColumns(raw: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in raw.columns]
    if missing:
        raise ValueError(f"expected columns {list(columns)}, missing {missing}; "
                         f"the file has {list(raw.columns)}")


def _epochMs(values: pd.Series) -> pd.Series:
    stamps = pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce")
    return (stamps - _EPOCH) / pd.Timedelta(milliseconds=1)


def _finish(frame: pd.DataFrame, required: Sequence[str]) -> pd.DataFrame:
    frame = frame.dropna(subset=["timestamp_ms", *required])
    frame = frame.assign(timestamp_ms=frame["timestamp_ms"].round().astype("int64"))
    return frame.sort_values("timestamp_ms", kind="stable").reset_index(drop=True)
