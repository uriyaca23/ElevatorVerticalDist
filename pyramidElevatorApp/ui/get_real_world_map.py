"""The real-world map: where the map comes from.

:func:`get_real_world_map` gives an empty map on its background
(OpenStreetMap tiles drawn by plotly's MapLibre ``go.Scattermap``; no token
needed) showing given bounds. Drawing on it and reading a click on it is in
:mod:`.mapDrawing`; what is drawn is decided in :mod:`.mapLayers`. To take
the map from another source (satellite tiles, another library), rewrite this
file and keep the function's signature.

Positions are degrees; bounds are ``(min_lon, min_lat, max_lon, max_lat)``.
"""
from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go

__all__ = ["MAP_STYLE", "Bounds", "get_real_world_map"]

#: The background. "open-street-map" needs the internet; offline,
#: "white-bg" draws the layers on a blank background.
MAP_STYLE = "open-street-map"

Bounds = tuple[float, float, float, float]

#: Where the map opens with nothing to show (lon, lat): Tel Aviv.
_DEFAULT_CENTER = (34.78, 32.08)
_DEFAULT_ZOOM = 10.0
#: The map's size in pixels, roughly, for fitting bounds.
_WIDTH_PX, _HEIGHT_PX = 480, 340
#: MapLibre's world is 512 px wide at zoom 0.
_TILE_PX = 512.0


def get_real_world_map(bounds: Bounds | None = None, *, message: str | None = None,
                       legend: bool = False, uirevision: Any = None) -> go.Figure:
    """An empty map showing ``bounds`` (``None``: Tel Aviv).

    Parameters
    ----------
    message:
        Written across the middle of the map (there is nothing to show).
    legend:
        List the layers drawn with ``legend=True`` in a box at the top left.
    uirevision:
        While it stays the same, the user's pan and zoom survive a redraw;
        a new one shows ``bounds`` again.
    """
    center, zoom = _fit(bounds)
    # An empty layer keeps the background a map even with nothing on it.
    figure = go.Figure(go.Scattermap(lat=[], lon=[], mode="markers",
                                     showlegend=False, hoverinfo="skip"))
    figure.update_layout(
        map={"style": MAP_STYLE, "center": {"lon": center[0], "lat": center[1]},
             "zoom": zoom},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=legend,
        legend={"x": 0.01, "y": 0.99, "xanchor": "left", "yanchor": "top",
                "bgcolor": "rgba(255,255,255,0.85)", "font": {"size": 11}},
        uirevision=str(uirevision),
    )
    if message:
        figure.add_annotation(text=message, showarrow=False,
                              x=0.5, y=0.5, xref="paper", yref="paper",
                              font={"size": 14, "color": "#6a737d"},
                              bgcolor="rgba(255,255,255,0.8)")
    return figure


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
