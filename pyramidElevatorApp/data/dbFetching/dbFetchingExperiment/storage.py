"""Local storage of everything fetched: the paths, writing and reading.

The rest of the package only talks to a :class:`Storage` through string
keys such as ``experiments.csv`` or ``experiments/8/accelerometer.csv``
(built by the ``*Key`` functions below), plus a few files kept as they
are (the gramushka PDFs). :class:`LocalStorage` keeps them as files under a
root folder. To keep the data somewhere else (S3, a
database), subclass :class:`Storage` and install it with
:func:`setStorage`; nothing else changes.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import Iterable

import pandas as pd

from pyramidElevatorDist.exceptions import DataNotFoundError

__all__ = [
    "Storage", "LocalStorage", "getStorage", "setStorage",
    "experimentsKey", "gtKey", "sensorKey", "gramushkaKey",
    "DATA_DIR_ENV", "DEFAULT_ROOT",
]

#: Environment variable that moves the local data folder.
DATA_DIR_ENV = "ELEVATOR_LOCAL_DATA_DIR"
_HERE = Path(__file__).resolve()
#: ``pyramidElevatorApp/data/localData`` in a repo checkout (git-ignored);
#: ``~/.pyramidElevatorApp/localData`` when the package is installed, so
#: nothing is written into site-packages.
DEFAULT_ROOT = (Path.home() / ".pyramidElevatorApp" / "localData"
                if {"site-packages", "dist-packages"} & set(_HERE.parts)
                else _HERE.parents[2] / "localData")


# --------------------------------------------------------------------------
# Paths (storage keys)
# --------------------------------------------------------------------------

def experimentsKey() -> str:
    return "experiments.csv"


def gtKey(experimentId: int) -> str:
    return f"experiments/{int(experimentId)}/gt.csv"


def sensorKey(experimentId: int, sensor: str) -> str:
    return f"experiments/{int(experimentId)}/{sensor}.csv"


def gramushkaKey(name: str) -> str:
    """A gramushka PDF, by its name in the bucket's gramushka folder
    (``buildings/haari3.pdf``). Several experiments share a building's
    plan, so it is stored once."""
    return f"gramushka/{name}"


# --------------------------------------------------------------------------
# Storage backends
# --------------------------------------------------------------------------

class Storage(ABC):
    """Tables stored under string keys."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Whether ``key`` holds a table."""

    @abstractmethod
    def read(self, key: str, jsonColumns: Iterable[str] = ()) -> pd.DataFrame:
        """The table at ``key``; ``jsonColumns`` come back as dicts / lists.
        Raises :class:`DataNotFoundError` when there is none."""

    @abstractmethod
    def write(self, key: str, frame: pd.DataFrame) -> None:
        """Store ``frame`` at ``key``, replacing what was there. Cells holding
        dicts or lists are stored as JSON."""

    @abstractmethod
    def readBytes(self, key: str) -> bytes:
        """The file at ``key`` as it was stored (a PDF). Raises
        :class:`DataNotFoundError` when there is none."""

    @abstractmethod
    def writeBytes(self, key: str, data: bytes) -> None:
        """Store ``data`` at ``key`` as it is, replacing what was there."""


class LocalStorage(Storage):
    """CSV files under ``root`` (default ``$ELEVATOR_LOCAL_DATA_DIR``, else
    :data:`DEFAULT_ROOT`)."""

    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root or os.environ.get(DATA_DIR_ENV) or DEFAULT_ROOT)

    def __repr__(self) -> str:
        return f"LocalStorage({str(self.root)!r})"

    def path(self, key: str) -> Path:
        """The file that holds ``key``."""
        parts = PurePosixPath(key).parts
        if not parts or PurePosixPath(key).is_absolute() or ".." in parts:
            raise ValueError(f"not a storage key: {key!r}")
        return self.root.joinpath(*parts)

    def exists(self, key: str) -> bool:
        return self.path(key).is_file()

    def read(self, key: str, jsonColumns: Iterable[str] = ()) -> pd.DataFrame:
        path = self.path(key)
        if not path.is_file():
            raise DataNotFoundError(f"no local copy of {key!r} (looked for {path}).")
        frame = pd.read_csv(path)
        for col in jsonColumns:
            if col in frame.columns:
                frame[col] = frame[col].map(
                    lambda v: json.loads(v) if isinstance(v, str) else None)
        return frame

    def write(self, key: str, frame: pd.DataFrame) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write next to the target and rename, so an interrupted write never
        # leaves a half-written file that looks like a complete copy.
        tmp = path.with_name(path.name + ".tmp")
        _jsonEncoded(frame).to_csv(tmp, index=False)
        os.replace(tmp, path)

    def readBytes(self, key: str) -> bytes:
        path = self.path(key)
        if not path.is_file():
            raise DataNotFoundError(f"no local copy of {key!r} (looked for {path}).")
        return path.read_bytes()

    def writeBytes(self, key: str, data: bytes) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)


def _jsonEncoded(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame
    for col in frame.columns:
        if frame[col].dtype != object:
            continue
        nested = frame[col].map(lambda v: isinstance(v, (dict, list)))
        if nested.any():
            if out is frame:
                out = frame.copy()
            out[col] = frame[col].map(
                lambda v: json.dumps(v, ensure_ascii=False)
                if isinstance(v, (dict, list)) else v)
    return out


# --------------------------------------------------------------------------
# The storage in use
# --------------------------------------------------------------------------

_storage: Storage | None = None


def getStorage() -> Storage:
    """The storage the API reads and writes (a :class:`LocalStorage` unless
    :func:`setStorage` installed another)."""
    global _storage
    if _storage is None:
        _storage = LocalStorage()
    return _storage


def setStorage(storage: Storage | None) -> None:
    """Install ``storage`` for every later call; ``None`` restores the
    default :class:`LocalStorage`."""
    global _storage
    if storage is not None and not isinstance(storage, Storage):
        raise TypeError(f"expected a Storage, got {type(storage).__name__}")
    _storage = storage
