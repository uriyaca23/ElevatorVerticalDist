"""Where the app's data comes from: two separate sources.

* :mod:`.dbFetchingExperiment` — the experiments, for the visualizer (see,
  analyse and understand a recording, edit its GT): Supabase + the Firebase
  bucket, cached locally.
* :mod:`.dbFetchProd` — production: a real user's data, to run the app on.
  DUMMY for now: its functions are the contract the real source will fill.
* :mod:`.sensorData` — :class:`SensorData`, a session's streams, used by both.

Import the source you mean explicitly::

    from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment, dbFetchProd
"""
from .sensorData import SensorData

__all__ = ["SensorData"]
