"""The production data source — what production runs read: a real user's
GPS and phone sensors over a time window. DUMMY for now (see :mod:`.api`);
the experiments do not come from here (see :mod:`..dbFetchingExperiment`).

* :mod:`.api` — :func:`fetchGps`, :func:`fetchSensorData` (the contract the
  real source fills) and :func:`sourceNote`.
"""
from .api import (
    DUMMY_EXPERIMENT_ID,
    GPS_COLUMNS,
    IS_DUMMY,
    STREAMS,
    fetchGps,
    fetchSensorData,
    sourceNote,
)

__all__ = ["fetchGps", "fetchSensorData", "sourceNote", "IS_DUMMY",
           "DUMMY_EXPERIMENT_ID", "GPS_COLUMNS", "STREAMS"]
