"""What the maps show: the GPS fixes, a run's stays and movements, a house
entrance's surroundings and the entrance pins.

:func:`gpsMap` builds the map of the analysis screen (a session's fixes,
coloured by time) and of a run's page (the places the run stayed at, sized
by the time spent there, and the paths between them; or one picked entrance:
the stay, its hull, the movement next to it and the switch, like the
gps_stay UI's entrance tab). It gets the map only from
:mod:`.get_real_world_map` and draws on it only through :mod:`.mapDrawing`,
so the map can come from another source without a change here. No layer
draws more than
:data:`~.configTypes.MAX_MAP_POINTS` points, however long the run.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext
from pyramidElevatorApp.data.uiData.production.timeline import Place, Timeline, thinIndex

from .configTypes import MAX_MAP_POINTS, TIMEZONE
from .get_real_world_map import get_real_world_map
from .mapDrawing import addLines, addPoints, clickedPoints
from .times import formatLocalMany, toLocal

__all__ = ["ENTRANCE_LAYERS", "DEFAULT_ENTRANCE_LAYERS", "PIN_PREFIX", "gpsMap", "pinId"]

#: What a picked entrance draws: key -> checkbox label.
ENTRANCE_LAYERS = {
    "movement": "Movement",
    "hull": "Stay hull",
    "stay_fixes": "Stay fixes",
    "entrance": "Entrance point",
}
DEFAULT_ENTRANCE_LAYERS = list(ENTRANCE_LAYERS)
#: A pin's id on the map is this prefix and its ``id``: what a click on it
#: reports (:func:`pinId`).
PIN_PREFIX = "pin:"

#: Viridis: early (dark) to late (yellow).
_TIME_SCALE = [[0.0, "#440154"], [0.25, "#3b528b"], [0.5, "#21918c"],
               [0.75, "#5ec962"], [1.0, "#fde725"]]
_DIM = "rgba(120,120,120,0.35)"
_TRACK = "rgba(60,60,60,0.45)"
_COLORBAR_TICKS = 5
#: Fixes less accurate than this (m) are drawn as points but left off the line.
_PATH_ACCURACY_M = 30.0
_HULL = "#8e24aa"
_HULL_FILL = "rgba(142,36,170,0.2)"
_MOVE = "#e65100"
_MOVE_LINE = "rgba(230,81,0,0.55)"
_SWITCH = "#d50000"
#: Movement fixes: far from the entrance (light) to at it (dark).
_MOVE_SCALE = [[0.0, "#ffcc80"], [1.0, "#bf360c"]]
#: The places with the most time get their time written on their circle.
_LABELLED_PLACES = 5
#: Pins closer than this (m) share one label.
_SAME_PLACE_M = 30.0
#: More pins than this at one place are labelled by their count.
_JOINED_LABELS = 3


def gpsMap(gps: pd.DataFrame | None, *,
           focus: tuple[float, float] | None = None,
           markers: Iterable[Mapping] | None = None,
           tz: str = TIMEZONE,
           emptyMessage: str = "no GPS for this time",
           entrance: EntranceContext | None = None,
           entranceLayers: Iterable[str] = DEFAULT_ENTRANCE_LAYERS,
           timeline: Timeline | None = None,
           maxPoints: int = MAX_MAP_POINTS,
           uirevision: Any = None):
    """The GPS on a map (:func:`~.get_real_world_map.get_real_world_map`).

    Parameters
    ----------
    gps:
        Fixes with ``timestamp_ms``, ``latitude``, ``longitude`` (and
        optionally ``accuracy``); ``None`` or empty draws none.
    focus:
        ``(start_ms, end_ms)``: the fixes in that span are coloured by time
        and the map fits them; the rest are dimmed. ``None`` colours and
        fits every fix.
    markers:
        Points to pin: mappings with ``lat``, ``lon``, ``label`` and
        optionally ``color``, ``size``, ``hover`` and ``id`` (what a click
        on the pin reports, through :func:`pinId`).
    emptyMessage:
        What the map says when there is nothing to draw.
    entrance:
        A house entrance to show: only its ``entranceLayers`` (keys of
        :data:`ENTRANCE_LAYERS`) are drawn, ``gps`` is not, and the map fits
        them.
    timeline:
        A run's stays and movements: every place it stayed at is a circle
        sized by the time spent there, every movement its path coloured by
        time. What a long run is drawn as, instead of its fixes.
    maxPoints:
        The most points drawn of one layer (fixes, paths, a stay's fixes);
        more are thinned to an even sample, so a long run stays light.
    uirevision:
        While it stays the same, the user's pan and zoom survive a redraw
        (default: ``focus``).
    """
    fixes = _fixes(gps if entrance is None else None)
    shown, other = fixes, fixes.iloc[0:0]
    if focus is not None and len(fixes):
        t = fixes["timestamp_ms"]
        inside = (t >= focus[0]) & (t <= focus[1])
        shown, other = fixes[inside], fixes[~inside]
    drawsTimeline = timeline is not None and bool(timeline.stays or timeline.movements)
    pins = list(markers or [])

    fit = shown if len(shown) else fixes
    bounds = entrance.bounds() if entrance is not None else None
    if bounds is None and len(fit):
        bounds = (fit["longitude"].min(), fit["latitude"].min(),
                  fit["longitude"].max(), fit["latitude"].max())
    if bounds is None and drawsTimeline:
        bounds = timeline.bounds()
    if bounds is None and pins:
        lons, lats = [p["lon"] for p in pins], [p["lat"] for p in pins]
        bounds = (min(lons), min(lats), max(lons), max(lats))
    nothing = not len(fixes) and entrance is None and not drawsTimeline
    figure = get_real_world_map(
        bounds, message=emptyMessage if nothing else None,
        # the timeline's layers say what they are; the rest have their checkboxes
        legend=drawsTimeline,
        # a new focus re-centres the map; otherwise the user's pan / zoom stays
        uirevision=focus if uirevision is None else uirevision)

    if len(other):
        other = _thin(other, maxPoints)
        addPoints(figure, other["latitude"], other["longitude"], name="other fixes",
                  size=4, color=_DIM)
    if len(shown):
        _addFixes(figure, _thin(shown, maxPoints), tz)
    if drawsTimeline:
        _addTimeline(figure, timeline, tz, maxPoints)
    if entrance is not None:
        _addEntrance(figure, entrance, set(entranceLayers or ()), tz, maxPoints)
    if pins:
        addPoints(figure, [p["lat"] for p in pins], [p["lon"] for p in pins],
                  name="entrances", size=[p.get("size", 14) for p in pins],
                  color=[p.get("color", "#d62728") for p in pins],
                  labels=_pinLabels(pins), labelPosition="top right",
                  hover=[p.get("hover", p["label"]) for p in pins],
                  ids=[f"{PIN_PREFIX}{p.get('id', '')}" for p in pins], legend=True)
    return figure


def _addFixes(figure, fixes: pd.DataFrame, tz: str) -> None:
    """The fixes coloured by time, the accurate ones joined by a line (the
    coarse network fixes between them would zigzag it across the map)."""
    path = fixes
    if "accuracy" in fixes and (fixes["accuracy"] <= _PATH_ACCURACY_M).any():
        path = fixes[fixes["accuracy"] <= _PATH_ACCURACY_M]
    addLines(figure, [(path["latitude"], path["longitude"])], color=_TRACK, width=1.5)
    ms = fixes["timestamp_ms"]
    hover = [f"{when}<br>{lat:.6f}, {lon:.6f}" for when, lat, lon in
             zip(formatLocalMany(ms, tz), fixes["latitude"], fixes["longitude"])]
    if "accuracy" in fixes:
        hover = [h if pd.isna(a) else f"{h}<br>±{a:.0f} m"
                 for h, a in zip(hover, fixes["accuracy"])]
    addPoints(figure, fixes["latitude"], fixes["longitude"], name="GPS (colour = time)",
              size=7, color=ms, colorscale=_TIME_SCALE, colorbar=_timeColorbar(ms, tz),
              hover=hover)


def _addTimeline(figure, timeline: Timeline, tz: str, maxPoints: int) -> None:
    """The movements (their paths, coloured by time) and the places stayed at
    (sized by the time spent there), each within ``maxPoints``."""
    moves = [m for m in timeline.movements if len(m.path)]
    total = sum(len(m.path) for m in moves)
    share = min(1.0, maxPoints / total) if total else 1.0
    paths, lat, lon, t, hover = [], [], [], [], []
    for m in moves:
        keep = thinIndex(len(m.path), max(2, int(len(m.path) * share)))
        mLat = [m.path.lat[i] for i in keep]
        mLon = [m.path.lon[i] for i in keep]
        paths.append((mLat, mLon))
        lat += mLat
        lon += mLon
        t += [m.path.t_ms[i] for i in keep]
        text = (f"movement · {_span(m.start_ms, m.end_ms, tz)} · "
                f"{_duration(m.duration_s)} · {m.distance_m / 1000.0:.1f} km")
        hover += [text] * len(keep)
    if paths:
        addLines(figure, paths, name="movements", color=_MOVE_LINE, width=2.5, legend=True)
        addPoints(figure, lat, lon, name="movement times", size=5, color=t,
                  colorscale=_TIME_SCALE, colorbar=_timeColorbar(pd.Series(t), tz),
                  hover=hover)
    places = timeline.places()
    if places:
        hours = np.array([p.total_s / 3600.0 for p in places])
        addPoints(figure, [p.lat for p in places], [p.lon for p in places],
                  name="places stayed at (size: time there)",
                  size=np.clip(10 + 7 * np.log1p(hours), 10, 48).tolist(),
                  color=_HULL, opacity=0.45,
                  labels=[_duration(p.total_s) if i < _LABELLED_PLACES else ""
                          for i, p in enumerate(places)],
                  # under the circle: an entrance pin may sit on its centre
                  labelPosition="bottom center", labelFont={"size": 12, "color": "#4a0f63"},
                  hover=[_placeHover(p, tz) for p in places], legend=True)


def _addEntrance(figure, context: EntranceContext, layers: set, tz: str,
                 maxPoints: int = MAX_MAP_POINTS) -> None:
    """The entrance's layers, each only when ticked."""
    side = "before" if context.arriving else "after"
    if "hull" in layers and context.hull.lat:
        addLines(figure, [(context.hull.lat, context.hull.lon)], name="stay hull",
                 color=_HULL, width=2.5,
                 fill=_HULL_FILL if context.hull.isPolygon else None,
                 hover=(f"stay hull · {context.hull.area_m2:,.0f} m² · "
                        f"{context.stayFixes:,} fixes"))
    if "stay_fixes" in layers and len(context.stay):
        keep = thinIndex(len(context.stay), maxPoints)
        times = formatLocalMany([context.stay.t_ms[i] for i in keep], tz)
        addPoints(figure, [context.stay.lat[i] for i in keep],
                  [context.stay.lon[i] for i in keep], name="stay fixes",
                  size=5, color=_HULL, opacity=0.7, hover=[f"stay · {w}" for w in times])
    if "movement" in layers and len(context.movement):
        t = np.asarray(context.movement.t_ms, dtype=float)
        span = max(float(t.max() - t.min()), 1.0)
        # 0 far from the entrance, 1 at it, whichever side of it the movement is
        closeness = (t - t.min()) / span if context.arriving else 1.0 - (t - t.min()) / span
        addLines(figure, [(context.movement.lat, context.movement.lon)],
                 name=f"movement {side}", color=_MOVE, width=3)
        addPoints(figure, context.movement.lat, context.movement.lon,
                  name=f"movement {side}: fixes", size=8, color=closeness.tolist(),
                  colorscale=_MOVE_SCALE, colorRange=(0.0, 1.0),
                  hover=[f"movement {side} · {w}"
                         for w in formatLocalMany(context.movement.t_ms, tz)])
    if "entrance" in layers:
        fixes = [(f, label) for f, label in ((context.previous_fix, "last fix before"),
                                              (context.entrance_fix, "first fix after"))
                 if f is not None]
        if fixes:
            lats, lons = [f.lat for f, _ in fixes], [f.lon for f, _ in fixes]
            addLines(figure, [(lats, lons)], name="the switch", color=_SWITCH,
                     width=2 if context.unobserved else 4)
            times = formatLocalMany([f.t_ms for f, _ in fixes], tz)
            addPoints(figure, lats, lons, name="entrance (switch)",
                      size=[11, 16][-len(fixes):], color=_SWITCH,
                      hover=[f"{label} the switch · {w}"
                             for (_, label), w in zip(fixes, times)])


# --------------------------------------------------------------------------
# Pins
# --------------------------------------------------------------------------

def pinId(clickData: Mapping | None, pins: Iterable[Mapping] = (),
          withinM: float = 60.0) -> str | None:
    """The ``id`` of the pin a map click was on. A click on something else
    (a GPS fix: a stay's fixes pile up under its pin) picks the nearest of
    ``pins`` within ``withinM`` metres. ``None`` when there is none."""
    points = clickedPoints(clickData)
    for point in points:
        if isinstance(point["id"], str) and point["id"].startswith(PIN_PREFIX):
            return point["id"][len(PIN_PREFIX):]
    pins = [p for p in pins if p.get("id") is not None]
    for point in points:
        if point["lat"] is None or point["lon"] is None or not pins:
            continue
        nearest = min(pins, key=lambda p: _metres(p, point))
        if _metres(nearest, point) <= withinM:
            return str(nearest["id"])
    return None


def _pinLabels(pins: list[Mapping]) -> list[str]:
    """The pins' labels, those of pins at one place (within
    :data:`_SAME_PLACE_M`) joined on the last of them, which is drawn on
    top: a leaving and a coming back at one house would hide each other.
    More than :data:`_JOINED_LABELS` there (a long run comes home every
    day) are labelled by their count."""
    labels = [str(p["label"]) for p in pins]
    taken = [False] * len(pins)
    for i in range(len(pins) - 1, -1, -1):
        if taken[i]:
            continue
        group = [j for j in range(i + 1) if not taken[j]
                 and _metres(pins[i], pins[j]) <= _SAME_PLACE_M]
        for j in group:
            taken[j] = True
        joined = (" / ".join(str(pins[j]["label"]) for j in sorted(group))
                  if len(group) <= _JOINED_LABELS else f"{len(group)} entrances here")
        for j in group:
            labels[j] = joined if j == i else ""
    return labels


def _metres(a: Mapping, b: Mapping) -> float:
    lat = math.radians((float(a["lat"]) + float(b["lat"])) / 2.0)
    dy = math.radians(float(a["lat"]) - float(b["lat"])) * 6_371_000.0
    dx = math.radians(float(a["lon"]) - float(b["lon"])) * 6_371_000.0 * math.cos(lat)
    return math.hypot(dx, dy)


# --------------------------------------------------------------------------
# Text and thinning
# --------------------------------------------------------------------------

def _placeHover(place: Place, tz: str) -> str:
    visits = "1 stay" if place.stays == 1 else f"{place.stays} stays"
    return (f"place · {visits} · {_duration(place.total_s)} in all"
            + (f" (longest {_duration(place.longest_s)})" if place.stays > 1 else "")
            + f"<br>{_span(place.first_ms, place.last_ms, tz)}"
            + f"<br>{place.lat:.5f}, {place.lon:.5f} · ±{place.radius_m:.0f} m")


def _duration(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60.0:.0f} min"
    if seconds < 100 * 3600:
        return f"{seconds / 3600.0:.1f} h"
    return f"{seconds / 86400.0:.1f} days"


def _span(startMs: float, endMs: float, tz: str) -> str:
    """``12/10 08:10 → 08:42``; the end's date too when it is another day."""
    a, b = toLocal([startMs, endMs], tz)
    end = b.strftime("%H:%M") if a.date() == b.date() else b.strftime("%d/%m %H:%M")
    return f"{a.strftime('%d/%m %H:%M')} → {end}"


def _timeColorbar(ms: pd.Series, tz: str) -> dict:
    """The time colour bar: times of day within a day, dates over longer."""
    values = np.linspace(float(ms.min()), float(ms.max()), _COLORBAR_TICKS)
    days = (values[-1] - values[0]) / 86_400_000.0
    fmt = "%H:%M:%S" if days < 1 else ("%d/%m %H:%M" if days < 7 else "%d/%m/%y")
    return {"title": "time", "values": values.tolist(),
            "labels": formatLocalMany(values, tz, fmt)}


def _thin(frame: pd.DataFrame, maxPoints: int) -> pd.DataFrame:
    """An even sample of at most ``maxPoints`` rows, the first and last among them."""
    return frame if len(frame) <= maxPoints else frame.iloc[thinIndex(len(frame), maxPoints)]


def _fixes(gps: pd.DataFrame | None) -> pd.DataFrame:
    if gps is None or not len(gps):
        return pd.DataFrame(columns=["timestamp_ms", "latitude", "longitude"])
    return (gps.dropna(subset=["latitude", "longitude"])
            .sort_values("timestamp_ms").reset_index(drop=True))
