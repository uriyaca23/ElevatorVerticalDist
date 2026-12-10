"""The experiments the evaluation harnesses run on, from ``dbFetchingExperiment``.

The harnesses were written against the old ``src.data.loader`` (deleted with
the local ``structuredData/`` layout). This module gives them the same five
functions on top of the Shaft Lab experiments (Supabase + Firebase, cached in
``pyramidElevatorApp/data/localData/``):

* experiment names are the experiment ids, as strings (``"8"``);
* sensors are keyed the old way: ``ACC`` / ``GYR`` / ``MAG`` / ``PRS``
  (``PRS`` with ``GT_height_m``, the ISA altitude, for the pressure filter);
* the GT is ``shaft_labels`` (only ``up`` / ``down`` rides, no ``outside``
  rows; ``signalClearRecording`` is True: the labels have no noise marker);
* ``experiment_type`` is the legacy import's ``train`` / ``test`` where it has
  one, else ``""`` (the new recordings have no split), and ``source`` is
  ``experiment`` for all.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from typing import Any

import pandas as pd

from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment as db
from pyramidElevatorDist.physics.barometric import pressure_to_altitude

__all__ = [
    "EXPERIMENT_TYPES",
    "VALID_SOURCES",
    "add_selection_args",
    "getExperimentData",
    "list_structured_experiments",
    "load_experiment_index",
    "resolve_experiments",
]

EXPERIMENT_TYPES = ("test", "train")
VALID_SOURCES = ("experiment",)
GT_COLUMNS = ["start_ms", "end_ms", "type", "description",
              "signalClearRecording", "height_diff_m"]
_SENSOR_KEYS = {"accelerometer": "ACC", "gyroscope": "GYR",
                "magnetometer": "MAG", "barometer": "PRS"}


def _settings(row: Any) -> dict[str, Any]:
    s = row.get("recording_settings") if hasattr(row, "get") else None
    if isinstance(s, str):
        try:
            s = json.loads(s)
        except ValueError:
            s = None
    return s if isinstance(s, dict) else {}


@lru_cache(maxsize=1)
def load_experiment_index() -> dict[str, dict[str, str]]:
    """Every listed (not deleted) experiment: ``id -> {exp_name,
    experiment_type, source, experimenter, phone, location}``."""
    out: dict[str, dict[str, str]] = {}
    for _, row in db.getExperiments().iterrows():
        s = _settings(row)
        phone = " ".join(str(v) for v in (row.get("device_manufacturer"),
                                         row.get("device_model")) if v)
        out[str(int(row["id"]))] = {
            "exp_name": str(s.get("exp_name") or row["id"]),
            "experiment_type": str(s.get("experiment_type") or ""),
            "source": "experiment",
            "experimenter": str(s.get("experimenter") or row.get("username") or ""),
            "phone": phone,
            "location": str(s.get("location") or ""),
        }
    return out


def list_structured_experiments() -> list[str]:
    """Every listed experiment id, as strings, in id order."""
    return sorted(load_experiment_index(), key=int)


def add_selection_args(parser: argparse.ArgumentParser) -> None:
    """The ``--kind`` / ``--source`` / ``--include`` / ``--exclude`` flags
    :func:`resolve_experiments` takes."""
    parser.add_argument(
        "--kind", default="all", choices=("all", *EXPERIMENT_TYPES),
        help="train / test (legacy imports only: the new recordings have no "
             "split) or all (default).")
    parser.add_argument(
        "--source", action="append", default=None,
        choices=[*VALID_SOURCES, "all"],
        help="Kept for the old command lines: every experiment is 'experiment'.")
    parser.add_argument("--include", nargs="*", default=None,
                        help="Only these experiment ids.")
    parser.add_argument("--exclude", nargs="*", default=None,
                        help="Leave out these experiment ids.")


def resolve_experiments(
    kind: str = "all",
    sources: list[str] | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[str]:
    """The experiment ids surviving every filter, in id order."""
    if sources and "all" in sources:
        sources = None
    index = load_experiment_index()
    candidates = [str(i) for i in include] if include else list(index)
    excluded = {str(i) for i in exclude or []}
    out = []
    for name in candidates:
        row = index.get(name, {})
        if name in excluded:
            continue
        if kind != "all" and row.get("experiment_type") != kind:
            continue
        if sources and row.get("source") not in sources:
            continue
        out.append(name)
    return sorted(out, key=int)


def getExperimentData(
    exp: str | int,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, str]]:
    """``(sensors, gt, metadata)`` of one experiment, the way the harnesses
    read it: ``sensors`` keyed ``ACC`` / ``GYR`` / ``MAG`` / ``PRS`` (a sensor
    the phone did not record is left out), ``gt`` with the old GT columns,
    ``metadata`` with ``experimenter`` / ``phone`` / ``location``."""
    eid = int(exp)
    sensors: dict[str, pd.DataFrame] = {}
    for name, frame in db.getSensors(eid).items():
        if frame is None or frame.empty:
            continue
        frame = frame.sort_values("timestamp_ms").reset_index(drop=True)
        if name == "barometer":
            frame = frame.assign(GT_height_m=pressure_to_altitude(
                frame["pressure"].to_numpy(dtype=float)))
        sensors[_SENSOR_KEYS[name]] = frame

    gt = db.getGt(eid)
    gt = gt[gt["type"].isin(("up", "down"))].sort_values("start_ms")
    gt = gt.assign(signalClearRecording=True).reindex(columns=GT_COLUMNS)
    gt = gt.reset_index(drop=True)

    meta = dict(load_experiment_index().get(str(eid), {}))
    return sensors, gt, meta
