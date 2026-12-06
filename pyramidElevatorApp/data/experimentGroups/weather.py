"""The air temperature where and when a walk was: the Open-Meteo archive.

The archive (``archive-api.open-meteo.com/v1/archive``) is the ERA5 /
ERA5-Land reanalysis: hourly 2 m temperature on a ~10 km grid, a few days
behind real time, no key needed. It is asked only for the point (rounded to
:data:`ROUND_DEG`, ~1 km) and the UTC days; each answer is kept in the
workspace (``weather/<lat>_<lon>/<day>.json``) so a point-day is fetched
once. The value is the hourly series interpolated to the walk's middle;
``min_c`` / ``max_c`` cover the walk.

It is the outdoor air: the barometer's height scale depends on the air in
the shaft, which indoors is usually a few degrees closer to 20–25 °C. At
3 m floors that is far below a snap (1 K ≈ 0.35 % of the height).
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.uiData import workspace

from .store import Temperature

__all__ = ["ARCHIVE_URL", "ROUND_DEG", "SOURCE", "WeatherError", "hourly",
           "temperatureAt"]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
#: Coordinates are rounded to this many decimals before they are sent.
ROUND_DEG = 2
SOURCE = "Open-Meteo archive (ERA5 reanalysis), hourly 2 m air temperature"
_HEADERS = {"User-Agent": "elevator-research-client"}


class WeatherError(RuntimeError):
    """The archive could not be read."""


def _get(params: dict[str, Any]) -> dict:
    import requests

    last: Exception | None = None
    for attempt in range(3):
        try:
            reply = requests.get(ARCHIVE_URL, params=params, headers=_HEADERS, timeout=30)
        except requests.RequestException as e:
            last = e
        else:
            if reply.status_code == 200:
                return reply.json()
            last = WeatherError(f"HTTP {reply.status_code}: {reply.text[:200]}")
            if reply.status_code not in (429, 500, 502, 503, 504):
                break
        time.sleep(2 * (attempt + 1))
    raise WeatherError(f"the Open-Meteo archive: {last}")


def hourly(lat: float, lon: float, day: str,
           fetch: Callable[[dict[str, Any]], dict] = _get) -> pd.DataFrame:
    """The hourly temperatures (``time_ms`` UTC, ``temperature_c``) of one
    UTC day at the (rounded) point."""
    lat, lon = round(float(lat), ROUND_DEG), round(float(lon), ROUND_DEG)
    key = f"weather/{lat:.{ROUND_DEG}f}_{lon:.{ROUND_DEG}f}/{day}.json"
    try:
        answer = workspace.readJson(key)
    except DataNotFoundError:
        answer = fetch({"latitude": lat, "longitude": lon, "start_date": day,
                        "end_date": day, "hourly": "temperature_2m",
                        "timezone": "GMT"})
        times = (answer.get("hourly") or {}).get("time")
        if not times:
            raise WeatherError(f"no hourly temperatures for {day} at {lat}, {lon}: "
                               f"{str(answer)[:200]}")
        workspace.writeJson(key, answer)
    data = answer["hourly"]
    frame = pd.DataFrame({
        "time_ms": pd.to_datetime(data["time"], utc=True).astype("int64") // 1_000_000,
        "temperature_c": pd.to_numeric(pd.Series(data["temperature_2m"]), errors="coerce"),
    })
    return frame.dropna().reset_index(drop=True)


def temperatureAt(lat: float, lon: float, startMs: float, endMs: float,
                  fetch: Callable[[dict[str, Any]], dict] = _get) -> Temperature:
    """The temperature at the walk's middle, with its min / max over the walk
    (from the hours around it)."""
    first = pd.Timestamp(startMs - 3_600_000, unit="ms", tz="UTC")
    last = pd.Timestamp(endMs + 3_600_000, unit="ms", tz="UTC")
    days = pd.date_range(first.normalize(), last.normalize(), freq="D")
    series = pd.concat([hourly(lat, lon, d.strftime("%Y-%m-%d"), fetch) for d in days],
                       ignore_index=True).drop_duplicates("time_ms").sort_values("time_ms")
    t = series["time_ms"].to_numpy(dtype=float)
    v = series["temperature_c"].to_numpy(dtype=float)
    if t.size == 0:
        raise WeatherError("no temperatures around the walk")
    middle = (startMs + endMs) / 2.0
    span = np.array([startMs, *t[(t > startMs) & (t < endMs)], endMs], dtype=float)
    values = np.interp(span, t, v)
    return Temperature(value_c=round(float(np.interp(middle, t, v)), 2),
                       min_c=round(float(values.min()), 2),
                       max_c=round(float(values.max()), 2),
                       source=SOURCE, lat=round(float(lat), ROUND_DEG),
                       lon=round(float(lon), ROUND_DEG))
