"""Iterate experiments as ``(metaData, gt, sensorData)``::

    from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import ExperimentLoader

    for metaData, gt, sensorData in ExperimentLoader(onlyWithGt=True):
        acc = sensorData.accelerometer
        ...

Each experiment is fetched only when the loop reaches it, through the same
cache as the getters in :mod:`.api`.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator

import pandas as pd

from .api import (
    ALL_SENSORS,
    SensorData,
    _checked,
    _experimentId,
    _lazyMetadata,
    _sensorData,
    getExperiments,
    getGt,
    getMetadata,
)

__all__ = ["ExperimentLoader"]


class ExperimentLoader:
    """Loops over experiments, yielding ``(metaData, gt, sensorData)``.

    Parameters
    ----------
    experimentIds:
        The experiments to visit, in order. Default: every experiment that
        wasn't deleted in the web app (``includeDeleted`` keeps those too).
    sensors:
        Which streams to load into each :class:`SensorData` (default: all).
    onlyWithGt:
        Skip experiments nobody labelled; their sensors are never downloaded.
    forceUpdate:
        Refetch everything (experiments table, GT, sensors) instead of using
        the local copies.
    """

    def __init__(self, experimentIds: Iterable[int] | None = None, *,
                 sensors: Iterable[str] = ALL_SENSORS,
                 onlyWithGt: bool = False,
                 forceUpdate: bool = False,
                 includeDeleted: bool = False):
        self.sensors = _checked(sensors, ALL_SENSORS)
        self.onlyWithGt = onlyWithGt
        self.forceUpdate = forceUpdate
        # Refresh the experiments table once here, not once per experiment.
        table = getExperiments(forceUpdate=forceUpdate,
                               includeDeleted=includeDeleted)
        if experimentIds is None:
            self.experimentIds = [int(i) for i in table["id"]]
        else:
            self.experimentIds = [_experimentId(i) for i in experimentIds]

    def __iter__(self) -> Iterator[tuple[dict[str, Any], pd.DataFrame, SensorData]]:
        for eid in self.experimentIds:
            metaData = getMetadata(eid)
            gt = getGt(eid, forceUpdate=self.forceUpdate)
            if self.onlyWithGt and gt.empty:
                continue
            sensorData = _sensorData(eid, self.sensors, self.forceUpdate,
                                     _lazyMetadata(eid, metaData))
            yield metaData, gt, sensorData

    def __len__(self) -> int:
        return len(self.experimentIds)

    def __repr__(self) -> str:
        return (f"ExperimentLoader({len(self.experimentIds)} experiments, "
                f"sensors={list(self.sensors)}, onlyWithGt={self.onlyWithGt})")
