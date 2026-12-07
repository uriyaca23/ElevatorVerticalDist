"""Epoch milliseconds <-> the local wall-clock times the UI shows and reads."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .configTypes import TIMEZONE

__all__ = ["toLocal", "formatLocal", "formatLocalMany", "formatClock", "parseLocal",
           "parseNear", "localToMs"]

#: Below this a number is not epoch milliseconds (it is before 1973).
_MIN_EPOCH_MS = 100_000_000_000
#: A time of day without a date: ``H:MM``, ``HH:MM:SS``, ``HH:MM:SS.fff``.
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?$")
#: Looks like a time of day (digits, colons, a dot) — and must then be one:
#: pandas would read "09:23:4" as 09:23:04 today.
_CLOCKISH = re.compile(r"^[\d:.]*:[\d:.]*$")
_DAY_MS = 86_400_000


def toLocal(ms: Any, tz: str = TIMEZONE) -> pd.DatetimeIndex:
    """Naive local datetimes (what the plotly time axes show) for epoch ms."""
    stamps = pd.to_datetime(np.asarray(ms, dtype="float64"), unit="ms", utc=True)
    return stamps.tz_convert(tz).tz_localize(None)


def formatLocal(ms: float | None, tz: str = TIMEZONE, *, millis: bool = False) -> str:
    """``YYYY-MM-DD HH:MM:SS`` (``.mmm`` with ``millis``); ``""`` for none."""
    if ms is None or (isinstance(ms, float) and not math.isfinite(ms)):
        return ""
    text = toLocal([ms], tz)[0].strftime("%Y-%m-%d %H:%M:%S.%f")
    return text[:-3] if millis else text[:-7]


def formatLocalMany(ms: Any, tz: str = TIMEZONE, fmt: str = "%Y-%m-%d %H:%M:%S") -> list[str]:
    """:func:`formatLocal` of many epoch ms at once (``fmt`` as strftime)."""
    ms = np.asarray(ms, dtype="float64")
    return list(toLocal(ms, tz).strftime(fmt)) if ms.size else []


def formatClock(ms: float | None, tz: str = TIMEZONE) -> str:
    """``HH:MM:SS.mmm``, the local time of day; ``""`` for none."""
    return formatLocal(ms, tz, millis=True)[11:]


def localToMs(value: Any, tz: str = TIMEZONE) -> float | None:
    """A plotly axis value (a naive local datetime string) as epoch ms."""
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
    return stamp.value / 1e6


def parseLocal(text: Any, tz: str = TIMEZONE) -> int:
    """What the user typed as a time: a local ``YYYY-MM-DD HH:MM[:SS[.fff]]``
    (or one with its own offset), or epoch milliseconds. Raises
    :class:`ValueError` with a message the UI can show."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        raw = str(text)
    elif isinstance(text, str):
        raw = text.strip()
    else:
        raise ValueError("enter a time")
    if not raw:
        raise ValueError("enter a time")
    if raw.replace(".", "", 1).isdigit():
        value = float(raw)
        if value < _MIN_EPOCH_MS:
            raise ValueError(f"{raw!r} is not epoch milliseconds")
        return int(round(value))
    try:
        ms = localToMs(raw, tz)
    except (ValueError, TypeError):
        raise ValueError(f"{raw!r} is not a time (use YYYY-MM-DD HH:MM:SS)") from None
    if ms is None or not math.isfinite(ms):
        raise ValueError(f"{raw!r} is not a time (use YYYY-MM-DD HH:MM:SS)")
    return int(round(ms))


def parseNear(text: Any, nearMs: float, tz: str = TIMEZONE) -> int:
    """What the user typed as a time close to ``nearMs`` (epoch ms): a time
    of day alone (``HH:MM:SS.fff``) is on the day — the one before, that
    one or the next — that puts it nearest ``nearMs``, so an interval over
    midnight reads right; anything else as :func:`parseLocal`. Raises
    :class:`ValueError` with a message the UI can show."""
    raw = text.strip() if isinstance(text, str) else text
    match = _CLOCK.match(raw) if isinstance(raw, str) else None
    if match is None:
        if isinstance(raw, str) and _CLOCKISH.match(raw):
            raise ValueError(f"{raw!r} is not a time of day (use HH:MM:SS.mmm)")
        return parseLocal(text, tz)
    hours, minutes = int(match[1]), int(match[2])
    seconds = int(match[3] or 0)
    if hours > 23 or minutes > 59 or seconds > 59:
        raise ValueError(f"{raw!r} is not a time of day (use HH:MM:SS.mmm)")
    day = formatLocal(nearMs, tz)[:10]
    fraction = f".{match[4]}" if match[4] else ""
    onDay = parseLocal(f"{day} {hours:02d}:{minutes:02d}:{seconds:02d}{fraction}", tz)
    return min((onDay + k * _DAY_MS for k in (-1, 0, 1)), key=lambda ms: abs(ms - nearMs))
