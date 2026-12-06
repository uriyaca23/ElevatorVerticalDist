"""An experiment's GT: local edits, pushing them, and matching rides to it.

Edits are saved to the workspace (``workspace/experiments/<id>/gtEdit.csv``),
separate from the dbFetchingExperiment cache, so refreshing that cache never loses
them. While an edit exists, it *is* the experiment's GT. Only :func:`push`
writes it to Supabase (``shaft_labels``), after which the edit is dropped.

GT frames have ``start_ms`` / ``end_ms`` (Unix-epoch ms), ``type`` (up /
down), ``height_diff_m`` and ``description``.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from pyramidElevatorApp.data.uiData import workspace
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import getGt, pushGt

__all__ = [
    "GT_COLUMNS", "loadGt", "isEdited", "saveLocal", "discardLocal", "push",
    "notInGt", "overlappingGt",
]

#: The columns of an edited GT.
GT_COLUMNS = ("start_ms", "end_ms", "type", "height_diff_m", "description")


def _key(experimentId: int) -> str:
    return f"{workspace.experimentPrefix(experimentId)}/gtEdit.csv"


def isEdited(experimentId: int) -> bool:
    return workspace.exists(_key(experimentId))


def loadGt(experimentId: int, forceUpdate: bool = False) -> pd.DataFrame:
    """The local edit when there is one, else the GT from dbFetchingExperiment
    (``forceUpdate`` refetches it from Supabase)."""
    if isEdited(experimentId):
        gt = workspace.readFrame(_key(experimentId))
    else:
        gt = getGt(experimentId, forceUpdate=forceUpdate)
    return _tidy(gt)


def saveLocal(experimentId: int, gt: pd.DataFrame) -> pd.DataFrame:
    """Store ``gt`` as the experiment's local edit; returns it tidied."""
    gt = _tidy(gt)
    workspace.writeFrame(_key(experimentId), gt)
    return gt


def discardLocal(experimentId: int) -> None:
    workspace.delete(_key(experimentId))


def push(experimentId: int, gt: pd.DataFrame) -> pd.DataFrame:
    """Write ``gt`` to Supabase (see :func:`pyramidElevatorApp.data.dbFetching.dbFetchingExperiment.pushGt`)
    and drop the local edit; returns the GT as Supabase now has it."""
    pushed = pushGt(experimentId, _tidy(gt))
    discardLocal(experimentId)
    return _tidy(pushed)


def _tidy(gt: pd.DataFrame) -> pd.DataFrame:
    gt = gt.reindex(columns=list(GT_COLUMNS)).copy()
    gt["start_ms"] = pd.to_numeric(gt["start_ms"], errors="coerce").round().astype("Int64")
    gt["end_ms"] = pd.to_numeric(gt["end_ms"], errors="coerce").round().astype("Int64")
    gt["height_diff_m"] = pd.to_numeric(gt["height_diff_m"], errors="coerce")
    gt["description"] = gt["description"].where(gt["description"].notna(), None)
    return gt.sort_values("start_ms", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Matching rides to the GT (anything with start_ms / end_ms)
# --------------------------------------------------------------------------

def notInGt(rides: Iterable[Any], gt: pd.DataFrame | None) -> list:
    """The rides that overlap no GT ride."""
    return [r for r in rides if not _overlaps(r.start_ms, r.end_ms, gt)]


def overlappingGt(ride: Any, gt: pd.DataFrame | None) -> dict | None:
    """The GT row that overlaps ``ride`` the most, or ``None``."""
    if gt is None or not len(gt):
        return None
    overlap = (np.minimum(gt["end_ms"].to_numpy(float), ride.end_ms)
               - np.maximum(gt["start_ms"].to_numpy(float), ride.start_ms))
    best = int(np.argmax(overlap))
    return gt.iloc[best].to_dict() if overlap[best] > 0 else None


def _overlaps(start: float, end: float, gt: pd.DataFrame | None) -> bool:
    if gt is None or not len(gt):
        return False
    return bool(((gt["start_ms"] < end) & (gt["end_ms"] > start)).any())
