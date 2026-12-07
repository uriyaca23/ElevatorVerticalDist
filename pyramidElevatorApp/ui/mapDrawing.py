"""Drawing on the real-world map and reading a click on it.

:func:`addPoints` and :func:`addLines` draw on a map from
:func:`~.get_real_world_map.get_real_world_map`, and :func:`clickedPoints`
reads a click on it. What is drawn — the GPS, a run's stays and movements,
an entrance, the pins — is decided in :mod:`.mapLayers`, which draws only
through these three. A map from another library means rewriting these
three as well, keeping their signatures.

Positions are degrees. Colours are CSS colours; a colour scale is
``[[0, colour], ..., [1, colour]]``.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import plotly.graph_objects as go

__all__ = ["addPoints", "addLines", "clickedPoints"]


def addPoints(figure: go.Figure, lat: Sequence[float], lon: Sequence[float], *,
              name: str | None = None, size: float | Sequence[float] = 7,
              color: Any = "#d62728", opacity: float | None = None,
              colorscale: Sequence | None = None,
              colorRange: tuple[float, float] | None = None,
              colorbar: Mapping | None = None,
              labels: Sequence[str] | None = None, labelPosition: str = "top right",
              labelFont: Mapping | None = None,
              hover: str | Sequence[str] | None = None,
              ids: Sequence[Any] | None = None, legend: bool = False) -> None:
    """A dot at each point.

    Parameters
    ----------
    size, color:
        One for all the points or one per point. Numbers as ``color`` are
        coloured on ``colorscale`` over ``colorRange`` (default: their range).
    colorbar:
        ``{"title", "values", "labels"}``: a colour bar at the right with
        those values labelled.
    labels:
        Text written by each point (``""``: none), at ``labelPosition``
        ("top right", "middle center", ...) in ``labelFont`` (``size``,
        ``color``).
    hover:
        What pointing at a point shows (one for all or one per point;
        ``<br>`` breaks a line); ``None``: nothing.
    ids:
        Per point, what :func:`clickedPoints` reports for a click on it.
    legend:
        Listed in the legend (when the map has one) as ``name``.
    """
    marker: dict[str, Any] = {"size": _plain(size), "color": _plain(color)}
    if opacity is not None:
        marker["opacity"] = opacity
    if colorscale is not None:
        marker["colorscale"] = [list(stop) for stop in colorscale]
    if colorRange is not None:
        marker["cmin"], marker["cmax"] = colorRange
    if colorbar is not None:
        marker["colorbar"] = {"title": {"text": colorbar["title"], "side": "right"},
                              "tickvals": list(colorbar["values"]),
                              "ticktext": list(colorbar["labels"]),
                              "thickness": 10, "len": 0.8, "x": 1.0}
    trace: dict[str, Any] = {"lat": list(lat), "lon": list(lon), "marker": marker,
                             "mode": "markers" if labels is None else "markers+text",
                             "name": name, "showlegend": legend}
    if labels is not None:
        trace.update(text=list(labels), textposition=labelPosition)
        if labelFont is not None:
            trace["textfont"] = dict(labelFont)
    _hover(trace, hover)
    if ids is not None:
        trace["customdata"] = list(ids)
    figure.add_trace(go.Scattermap(**trace))


def addLines(figure: go.Figure, paths: Sequence[tuple[Sequence[float], Sequence[float]]], *,
             name: str | None = None, color: str = "#333333", width: float = 2.0,
             fill: str | None = None, hover: str | None = None,
             legend: bool = False) -> None:
    """A line along each path, a ``(lat, lon)`` pair of sequences; ``fill``
    fills each (closed) path with that colour, ``hover`` is what pointing
    at a line shows (``None``: nothing), ``legend`` as :func:`addPoints`."""
    lat: list = []
    lon: list = []
    for pathLat, pathLon in paths:
        if lat:
            lat.append(None)        # a break between paths
            lon.append(None)
        lat += list(pathLat)
        lon += list(pathLon)
    trace: dict[str, Any] = {"lat": lat, "lon": lon, "mode": "lines", "name": name,
                             "line": {"color": color, "width": width}, "showlegend": legend}
    if fill is not None:
        trace.update(fill="toself", fillcolor=fill)
    _hover(trace, hover)
    figure.add_trace(go.Scattermap(**trace))


def clickedPoints(clickData: Mapping | None) -> list[dict]:
    """The points a click on the map was on: ``lat``, ``lon`` and ``id``
    (what :func:`addPoints` was given as its ``ids``, else ``None``)."""
    return [{"lat": p.get("lat"), "lon": p.get("lon"), "id": p.get("customdata")}
            for p in (clickData or {}).get("points", [])]


def _hover(trace: dict, hover: Any) -> None:
    if hover is None:
        trace["hoverinfo"] = "skip"
    else:
        trace.update(hovertext=hover if isinstance(hover, str) else list(hover),
                     hoverinfo="text")


def _plain(value: Any) -> Any:
    """A sequence as a list (one value per point), anything else as it is."""
    if isinstance(value, (str, int, float)) or value is None:
        return value
    return list(value)
