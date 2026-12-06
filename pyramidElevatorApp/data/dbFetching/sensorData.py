"""The sensor streams of one session, as both data sources hand them over."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["SensorData"]


@dataclass
class SensorData:
    """The sensor streams of one session (an experiment, or a production
    user's time window); ``None`` where there is no such stream (or it
    wasn't requested)."""
    accelerometer: pd.DataFrame | None = None
    gyroscope: pd.DataFrame | None = None
    magnetometer: pd.DataFrame | None = None
    barometer: pd.DataFrame | None = None
    gps: pd.DataFrame | None = None
    nmea: pd.DataFrame | None = None
