"""The workspace: what you make locally, stored next to the dbFetchingExperiment cache.

Production runs, local GT edits, manual rides and the stored analyses live
under ``<local data folder>/workspace/`` (dbFetchingExperiment's ``DEFAULT_ROOT`` unless
``$ELEVATOR_LOCAL_DATA_DIR`` moves it). Tables are CSV, through dbFetchingExperiment's
:class:`LocalStorage`; everything else is JSON. Only this module knows where
the files are, so moving them (S3, a database) means rewriting this file
alone.

Keys are ``/``-separated paths under the workspace folder; the ``*Key`` /
``*Prefix`` functions below build them.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment.storage import (
    DATA_DIR_ENV, DEFAULT_ROOT, LocalStorage,
)

__all__ = [
    "root", "exists", "modified", "readJson", "writeJson", "readFrame", "writeFrame",
    "delete", "children",
    "experimentPrefix", "runPrefix", "entrancePrefix", "analysisKey",
]


def root() -> Path:
    """The workspace folder (read each call, so ``$ELEVATOR_LOCAL_DATA_DIR``
    set later still counts)."""
    return Path(os.environ.get(DATA_DIR_ENV) or DEFAULT_ROOT) / "workspace"


# --------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------

def experimentPrefix(experimentId: int) -> str:
    return f"experiments/{int(experimentId)}"


def runPrefix(runId: str) -> str:
    if not runId or "/" in runId or runId in (".", ".."):
        raise ValueError(f"not a run id: {runId!r}")
    return f"production/{runId}"


def entrancePrefix(runId: str, index: int) -> str:
    return f"{runPrefix(runId)}/entrances/{int(index)}"


def analysisKey(prefix: str, segmentor: str, predictor: str) -> str:
    """Where the analysis of the session at ``prefix`` with these
    algorithms is stored."""
    return f"{prefix}/analysis/{segmentor}__{predictor}.json"


# --------------------------------------------------------------------------
# Reading and writing
# --------------------------------------------------------------------------

def _frames() -> LocalStorage:
    return LocalStorage(root())


def _path(key: str) -> Path:
    return _frames().path(key)   # rejects absolute and ".." keys


def exists(key: str) -> bool:
    return _path(key).exists()


def modified(key: str) -> tuple[int, int, int] | None:
    """What changes whenever ``key`` is written (its time, size and file:
    every write replaces the file), for a reader that keeps what it read;
    ``None`` when nothing is stored there."""
    try:
        stat = _path(key).stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def readJson(key: str) -> Any:
    path = _path(key)
    if not path.is_file():
        raise DataNotFoundError(f"nothing stored at {key!r} (looked for {path}).")
    return json.loads(path.read_text(encoding="utf-8"))


def writeJson(key: str, value: Any) -> None:
    path = _path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=True),
                   encoding="utf-8")
    os.replace(tmp, path)


def readFrame(key: str) -> pd.DataFrame:
    return _frames().read(key)


def writeFrame(key: str, frame: pd.DataFrame) -> None:
    _frames().write(key, frame)


def delete(key: str) -> None:
    """Remove a file or a whole folder; nothing happens when it is absent."""
    path = _path(key)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def children(key: str) -> list[str]:
    """The names of the folders directly under ``key``, sorted."""
    path = _path(key)
    if not path.is_dir():
        return []
    return sorted(p.name for p in path.iterdir() if p.is_dir())
