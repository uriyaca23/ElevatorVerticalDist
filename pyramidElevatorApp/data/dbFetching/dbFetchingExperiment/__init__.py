"""The experiments' data source — what the experiment screens (the
visualizer: see, analyse, edit the GT) read: Supabase (metadata, GT) and the
Firebase bucket (sensor files, the gramushka PDFs), cached in a local
storage. Production data
does not come from here (see :mod:`..dbFetchProd`).

* :mod:`.config`  — the Supabase / Firebase keys: git-ignored, in a repo
  checkout only (else the ``ELEVATOR_*`` environment variables, see
  :data:`.remote.KEY_ENV`).
* :mod:`.remote`  — fetch from Supabase / Firebase (no caching).
* :mod:`.storage` — the local storage: paths, read, write (swappable).
* :mod:`.api`     — the getters: local copy if there is one, else fetch,
  store and return. Every getter takes ``forceUpdate``. ``pushGt`` writes
  an edited GT back to Supabase; ``getGramushka`` is the building's plan.
* :mod:`.loader`  — ``for metaData, gt, sensorData in ExperimentLoader(): ...``
"""
from .api import (
    ALL_SENSORS,
    SENSORS,
    Gramushka,
    SensorData,
    getExperiments,
    getGramushka,
    getGps,
    getGt,
    getMetadata,
    getNmea,
    getSensorData,
    isStoredLocally,
    pushGt,
    getSensors,
)
from .loader import ExperimentLoader
from .remote import RemoteFetchError
from .storage import LocalStorage, Storage, getStorage, setStorage

__all__ = [
    "ExperimentLoader",
    "SensorData", "SENSORS", "ALL_SENSORS",
    "getExperiments", "getMetadata", "getGt", "pushGt",
    "getSensors", "getGps", "getNmea", "getSensorData", "isStoredLocally",
    "Gramushka", "getGramushka",
    "Storage", "LocalStorage", "getStorage", "setStorage",
    "RemoteFetchError",
]
