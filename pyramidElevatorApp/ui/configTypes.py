"""The UI's display settings. (The algorithms' defaults are in
:mod:`pyramidElevatorApp.data.uiData.rides`, the production window in :mod:`pyramidElevatorApp.data.uiData.production.runs`.)"""
from __future__ import annotations

from pyramidElevatorDist import PredictAlgorithm, SegmentAlgorithm
from pyramidElevatorDist.signal import RECONSTRUCT_CHOICES

__all__ = [
    "TIMEZONE", "MAP_PAD_MIN", "ZOOM_PAD_S", "MAX_POINTS_PER_TRACE", "MAX_MAP_POINTS",
    "DEFAULT_RECONSTRUCT", "SEGMENTORS", "PREDICTORS", "RECONSTRUCTS",
    "DEFAULT_GRAPH_ROWS",
]

#: Times are shown and typed in this zone.
TIMEZONE = "Asia/Jerusalem"

#: Clicking a ride focuses the map on the GPS this many minutes around it.
MAP_PAD_MIN = 3
#: Clicking a ride zooms the sensor graphs to it plus this many seconds.
ZOOM_PAD_S = 10.0
#: Sensor traces are min/max decimated to about this many points over the
#: visible range (re-done on every zoom).
MAX_POINTS_PER_TRACE = 4000
#: A map layer (GPS fixes, a run's movements, a stay's fixes) draws at most
#: this many points; more are thinned to an even sample (two months of 1 Hz
#: GPS are some five million fixes).
MAX_MAP_POINTS = 4000
#: The sensor graphs shown until the user picks others (keys of
#: :data:`pyramidElevatorApp.ui.figures.GRAPH_ROWS`; the pick is remembered
#: in the browser).
DEFAULT_GRAPH_ROWS: tuple[str, ...] = ("vertical", "altitude", "accelerometer")

#: The orientation filter behind the reconstructed a_z on the accelerometer
#: graph ("none" shows |a| - g instead).
DEFAULT_RECONSTRUCT = "Madgwick"

#: Dropdown choices.
SEGMENTORS: tuple[str, ...] = tuple(a.value for a in SegmentAlgorithm)
PREDICTORS: tuple[str, ...] = tuple(a.value for a in PredictAlgorithm)
RECONSTRUCTS: tuple[str, ...] = tuple(RECONSTRUCT_CHOICES)
