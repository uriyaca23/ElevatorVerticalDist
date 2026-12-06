"""The real-world map: the only place the UI draws a map.

:func:`get_real_world_map` returns a plotly figure with the GPS fixes on an
OpenStreetMap background (MapLibre ``go.Scattermap``, no token needed),
coloured by time, and optionally one house entrance's surroundings (the
stay, its hull, the movement next to it and the switch between them, like
the gps_stay UI's entrance tab). To use another map (satellite tiles,
another library), change this file and keep the function's signature; the
rest of the UI only puts the returned figure in a ``dcc.Graph``.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext

from .configTypes import TIMEZONE
from .times import formatLocal, toLocal

__all__ = ["MAP_STYLE", "ENTRANCE_LAYERS", "DEFAULT_ENTRANCE_LAYERS", "PIN_PREFIX",
           "get_real_world_map", "focus_layout", "pinId"]

#: The background. "open-street-map" needs the internet; offline,
#: "white-bg" draws the layers on a blank background.
MAP_STYLE = "open-street-map"

#: Where the map opens with nothing to show (lon, lat): Tel Aviv.
_DEFAULT_CENTER = (34.78, 32.08)
_DEFAULT_ZOOM = 10.0
#: The map's size in pixels, roughly, for fitting bounds.
_WIDTH_PX, _HEIGHT_PX = 480, 340
#: MapLibre's world is 512 px wide at zoom 0.
_TILE_PX = 512.0
_TIME_SCALE = "Viridis"
_DIM = "rgba(120,120,120,0.35)"
_COLORBAR_TICKS = 5
#: Fixes less accurate than this (m) are drawn as points but left off the line.
_PATH_ACCURACY_M = 30.0

#: What a picked entrance draws: key -> checkbox label.
ENTRANCE_LAYERS = {
    "movement": "Movement",
    "hull": "Stay hull",
    "stay_fixes": "Stay fixes",
    "entrance": "Entrance point",
}
DEFAULT_ENTRANCE_LAYERS = list(ENTRANCE_LAYERS)
_HULL = "#8e24aa"
_MOVE = "#e65100"
_SWITCH = "#d50000"
#: Movement fixes: far from the entrance (light) to at it (dark).
_MOVE_SCALE = [[0.0, "#ffcc80"], [1.0, "#bf360c"]]
#: A pin's ``customdata`` is this prefix and its ``id``: what a click on
#: the map reports (:func:`pinId`).
PIN_PREFIX = "pin:"
#: Pins closer than this (m) share one label.
_SAME_PLACE_M = 30.0


def get_real_world_map(gps: pd.DataFrame | None, *,
                       focus: tuple[float, float] | None = None,
                       markers: Iterable[Mapping] | None = None,
                       tz: str = TIMEZONE,
                       emptyMessage: str = "no GPS for this time",
                       entrance: EntranceContext | None = None,
                       entranceLayers: Iterable[str] = DEFAULT_ENTRANCE_LAYERS,
                       uirevision: Any = None) -> go.Figure:
    """The GPS track on a map.

    Parameters
    ----------
    gps:
        Fixes with ``timestamp_ms``, ``latitude``, ``longitude`` (and
        optionally ``accuracy``); ``None`` or empty draws an empty map.
    focus:
        ``(start_ms, end_ms)``: the fixes in that span are coloured by time
        and the map fits them; the rest are dimmed. ``None`` colours and
        fits every fix.
    markers:
        Points to pin: mappings with ``lat``, ``lon``, ``label`` and
        optionally ``color``, ``size``, ``hover`` and ``id`` (what a click
        on the pin reports, through :func:`pinId`).
    emptyMessage:
        What the map says when there are no fixes.
    entrance:
        A house entrance to show: the track is dimmed, the entrance's
        ``entranceLayers`` (keys of :data:`ENTRANCE_LAYERS`) are drawn over
        it and the map fits them.
    uirevision:
        While it stays the same, the user's pan and zoom survive a redraw
        (default: ``focus``).
    """
    # An empty trace keeps the background a map even with nothing on it.
    figure = go.Figure(go.Scattermap(lat=[], lon=[], mode="markers",
                                     showlegend=False, hoverinfo="skip"))
    fixes = _fixes(gps)
    shown = fixes
    if entrance is not None and len(fixes):
        figure.add_trace(go.Scattermap(
            lat=fixes["latitude"], lon=fixes["longitude"], mode="markers",
            marker={"size": 4, "color": _DIM}, name="other fixes", hoverinfo="skip"))
        shown = fixes.iloc[0:0]
    elif focus is not None and len(fixes):
        t = fixes["timestamp_ms"]
        inside = (t >= focus[0]) & (t <= focus[1])
        shown = fixes[inside]
        if (~inside).any():
            other = fixes[~inside]
            figure.add_trace(go.Scattermap(
                lat=other["latitude"], lon=other["longitude"], mode="markers",
                marker={"size": 4, "color": _DIM}, name="other fixes",
                hoverinfo="skip"))

    if len(shown):
        # The track line joins only the accurate fixes: the coarse network
        # fixes between them would zigzag it across the map.
        path = shown
        if "accuracy" in shown and (shown["accuracy"] <= _PATH_ACCURACY_M).any():
            path = shown[shown["accuracy"] <= _PATH_ACCURACY_M]
        figure.add_trace(go.Scattermap(
            lat=path["latitude"], lon=path["longitude"], mode="lines",
            line={"width": 1.5, "color": "rgba(60,60,60,0.45)"},
            hoverinfo="skip", showlegend=False))
        figure.add_trace(go.Scattermap(
            lat=shown["latitude"], lon=shown["longitude"], mode="markers",
            marker={"size": 7, "color": shown["timestamp_ms"],
                    "colorscale": _TIME_SCALE,
                    "colorbar": _timeColorbar(shown["timestamp_ms"], tz)},
            text=[formatLocal(ms, tz) for ms in shown["timestamp_ms"]],
            customdata=shown["accuracy"] if "accuracy" in shown else None,
            hovertemplate=("%{text}<br>%{lat:.6f}, %{lon:.6f}"
                           + ("<br>±%{customdata:.0f} m" if "accuracy" in shown else "")
                           + "<extra></extra>"),
            name="GPS (colour = time)"))

    if entrance is not None:
        _addEntrance(figure, entrance, set(entranceLayers or ()), tz)

    pins = list(markers or [])
    if pins:
        figure.add_trace(go.Scattermap(
            lat=[p["lat"] for p in pins], lon=[p["lon"] for p in pins],
            mode="markers+text",
            marker={"size": [p.get("size", 14) for p in pins],
                    "color": [p.get("color", "#d62728") for p in pins]},
            text=_pinLabels(pins), textposition="top right",
            hovertext=[p.get("hover", p["label"]) for p in pins], hoverinfo="text",
            customdata=[f"{PIN_PREFIX}{p.get('id', '')}" for p in pins],
            name="entrances"))

    fit = shown if len(shown) else fixes
    bounds = entrance.bounds() if entrance is not None else None
    if bounds is None and len(fit):
        bounds = (fit["longitude"].min(), fit["latitude"].min(),
                  fit["longitude"].max(), fit["latitude"].max())
    elif bounds is None and pins:
        lons, lats = [p["lon"] for p in pins], [p["lat"] for p in pins]
        bounds = (min(lons), min(lats), max(lons), max(lats))
    figure.update_layout(
        map={"style": MAP_STYLE, **focus_layout(bounds)["map"]},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        # A new focus re-centres the map; otherwise the user's pan / zoom stays.
        uirevision=str(focus if uirevision is None else uirevision),
    )
    if not len(fixes):
        figure.add_annotation(text=emptyMessage, showarrow=False,
                              x=0.5, y=0.5, xref="paper", yref="paper",
                              font={"size": 14, "color": "#6a737d"},
                              bgcolor="rgba(255,255,255,0.8)")
    return figure


def _pinLabels(pins: list[Mapping]) -> list[str]:
    """The pins' labels, those of pins at one place (within
    :data:`_SAME_PLACE_M`) joined on the last of them, which is drawn on
    top: a leaving and a coming back at one house would hide each other."""
    labels = [str(p["label"]) for p in pins]
    taken = [False] * len(pins)
    for i in range(len(pins) - 1, -1, -1):
        if taken[i]:
            continue
        group = [j for j in range(i + 1) if not taken[j]
                 and _metres(pins[i], pins[j]) <= _SAME_PLACE_M]
        for j in group:
            taken[j] = True
        joined = " / ".join(str(pins[j]["label"]) for j in sorted(group))
        for j in group:
            labels[j] = joined if j == i else ""
    return labels


def _metres(a: Mapping, b: Mapping) -> float:
    lat = math.radians((float(a["lat"]) + float(b["lat"])) / 2.0)
    dy = math.radians(float(a["lat"]) - float(b["lat"])) * 6_371_000.0
    dx = math.radians(float(a["lon"]) - float(b["lon"])) * 6_371_000.0 * math.cos(lat)
    return math.hypot(dx, dy)


def pinId(clickData: Mapping | None, pins: Iterable[Mapping] = (),
          withinM: float = 60.0) -> str | None:
    """The ``id`` of the pin a map click was on. A click on something else
    (a GPS fix: a stay's fixes pile up under its pin) picks the nearest of
    ``pins`` within ``withinM`` metres. ``None`` when there is none."""
    points = (clickData or {}).get("points", [])
    for point in points:
        custom = point.get("customdata")
        if isinstance(custom, str) and custom.startswith(PIN_PREFIX):
            return custom[len(PIN_PREFIX):]
    pins = [p for p in pins if p.get("id") is not None]
    for point in points:
        if point.get("lat") is None or point.get("lon") is None or not pins:
            continue
        nearest = min(pins, key=lambda p: _metres(p, point))
        if _metres(nearest, point) <= withinM:
            return str(nearest["id"])
    return None


def _addEntrance(figure: go.Figure, context: EntranceContext, layers: set, tz: str) -> None:
    """The entrance's layers, each only when ticked."""
    side = "before" if context.arriving else "after"
    if "hull" in layers and context.hull.lat:
        figure.add_trace(go.Scattermap(
            lat=context.hull.lat, lon=context.hull.lon, mode="lines",
            fill="toself" if context.hull.isPolygon else "none",
            fillcolor="rgba(142,36,170,0.2)", line={"color": _HULL, "width": 2.5},
            name="stay hull", hoverinfo="text",
            text=f"stay hull · {context.hull.area_m2:,.0f} m² · {len(context.stay):,} fixes"))
    if "stay_fixes" in layers and len(context.stay):
        figure.add_trace(go.Scattermap(
            lat=context.stay.lat, lon=context.stay.lon, mode="markers", name="stay fixes",
            marker={"size": 5, "color": _HULL, "opacity": 0.7}, hoverinfo="text",
            text=[f"stay · {formatLocal(ms, tz)}" for ms in context.stay.t_ms]))
    if "movement" in layers and len(context.movement):
        t = np.asarray(context.movement.t_ms, dtype=float)
        span = max(float(t.max() - t.min()), 1.0)
        # 0 far from the entrance, 1 at it, whichever side of it the movement is
        closeness = (t - t.min()) / span if context.arriving else 1.0 - (t - t.min()) / span
        figure.add_trace(go.Scattermap(
            lat=context.movement.lat, lon=context.movement.lon, mode="lines",
            line={"color": _MOVE, "width": 3}, name=f"movement {side}", hoverinfo="skip"))
        figure.add_trace(go.Scattermap(
            lat=context.movement.lat, lon=context.movement.lon, mode="markers",
            marker={"size": 8, "color": closeness, "colorscale": _MOVE_SCALE,
                    "cmin": 0, "cmax": 1},
            name=f"movement {side}: fixes", hoverinfo="text",
            text=[f"movement {side} · {formatLocal(ms, tz)}" for ms in context.movement.t_ms]))
    if "entrance" in layers:
        fixes = [(f, label) for f, label in ((context.previous_fix, "last fix before"),
                                              (context.entrance_fix, "first fix after"))
                 if f is not None]
        if fixes:
            figure.add_trace(go.Scattermap(
                lat=[f.lat for f, _ in fixes], lon=[f.lon for f, _ in fixes],
                mode="lines+markers", name="entrance (switch)",
                line={"color": _SWITCH, "width": 2 if context.unobserved else 4},
                marker={"size": [11, 16][-len(fixes):], "color": _SWITCH},
                hoverinfo="text",
                text=[f"{label} the switch · {formatLocal(f.t_ms, tz)}" for f, label in fixes]))


def focus_layout(bounds: tuple[float, float, float, float] | None) -> dict:
    """The layout keys showing ``bounds`` (min_lon, min_lat, max_lon,
    max_lat), nested as ``{"map": {"center": ..., "zoom": ...}}``."""
    center, zoom = _fit(bounds)
    return {"map": {"center": {"lon": center[0], "lat": center[1]}, "zoom": zoom}}


def _fixes(gps: pd.DataFrame | None) -> pd.DataFrame:
    if gps is None or not len(gps):
        return pd.DataFrame(columns=["timestamp_ms", "latitude", "longitude"])
    return (gps.dropna(subset=["latitude", "longitude"])
            .sort_values("timestamp_ms").reset_index(drop=True))


def _timeColorbar(ms: pd.Series, tz: str) -> dict:
    values = np.linspace(float(ms.min()), float(ms.max()), _COLORBAR_TICKS)
    labels = [t.strftime("%H:%M:%S") for t in toLocal(values, tz)]
    return {"title": {"text": "time", "side": "right"}, "tickvals": values,
            "ticktext": labels, "thickness": 10, "len": 0.8, "x": 1.0}


def _fit(bounds) -> tuple[tuple[float, float], float]:
    """The centre and web-mercator zoom that fit ``bounds`` in the map."""
    if bounds is None or not all(math.isfinite(float(v)) for v in bounds):
        return _DEFAULT_CENTER, _DEFAULT_ZOOM
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bounds)
    center = ((min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0)
    lon_span = max(max_lon - min_lon, 2e-4)
    # web mercator stretches latitude by 1 / cos(lat)
    lat_span = max(max_lat - min_lat, 2e-4) / max(math.cos(math.radians(center[1])), 0.1)
    zoom = min(math.log2(360.0 * _WIDTH_PX / _TILE_PX / lon_span),
               math.log2(360.0 * _HEIGHT_PX / _TILE_PX / lat_span))
    return center, max(1.0, min(18.0, zoom - 0.4))
