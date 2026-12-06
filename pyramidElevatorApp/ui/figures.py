"""The graphs of an analysis screen.

:func:`rideDetailFigure` draws one ride's detail: the template-match R²
heatmaps of its two lobes, the trapezoid fit over the vertical
acceleration, and the template R² along the trace.

:func:`sensorFigure` stacks the graphs picked from :data:`GRAPH_ROWS` —
the vertical acceleration, the barometric altitude, the accelerometer, the
gyroscope, the magnetometer — on one shared local-time axis, each with its
own single y axis, and shades the segments. A session is tens of thousands
of samples per stream, so every trace is min/max decimated over the
visible range; the UI redraws the figure after each zoom.

:func:`floorWalkFigure` is the gramushka page's profile: the GT rides one
after another over the plan's floors.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pyramidElevatorDist.exceptions import PyramidElevatorDistError
from pyramidElevatorDist.signal import barometricAltitude, displaySeries

from pyramidElevatorApp.data.uiData.gramushka import Floor, FloorWalk
from pyramidElevatorApp.data.uiData.rides import DETAIL_PAD_S, RideDetail, streams

from .configTypes import MAX_POINTS_PER_TRACE, TIMEZONE
from .times import toLocal

__all__ = ["sensorFigure", "rideDetailFigure", "floorWalkFigure", "walkFigure", "decimate",
           "BAND_STYLES", "BAND_LABELS", "DRAG_MODES", "GRAPH_ROWS", "emptyFigure"]

# --------------------------------------------------------------------------
# Look: one light surface, hairline grid, the validated categorical slots
# --------------------------------------------------------------------------

_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
_SURFACE = "#ffffff"
_INK = "#191919"          #: primary text
_INK_2 = "#666666"        #: axis ticks, legends, notes
_GRID = "#e7e7e7"         #: hairline gridlines
_AXIS = "#c2c2c2"         #: zero lines, the hover crosshair
#: x / y / z of a 3-axis sensor: categorical slots 1-3 (blue, orange, aqua),
#: the three that stay apart for colour-blind readers even all-pairs.
_XYZ_COLORS = ("#257de0", "#f47230", "#00b894")
#: A graph with one series (vertical acceleration, altitude).
_ONE_SERIES = "#257de0"
#: The R² heatmaps: one hue, light -> dark (sequential blue).
_SEQUENTIAL_BLUE = [[0.0, "#cce3fd"], [0.17, "#9dc8f7"], [0.33, "#6aabf1"],
                    [0.5, "#338ced"], [0.67, "#2370cd"], [0.83, "#1757ac"],
                    [1.0, "#0e3d7e"]]

_BLUE, _AQUA, _ORANGE, _NEUTRAL = "37,125,224", "0,150,120", "244,114,48", "25,25,25"
#: How each kind of interval is drawn over the graphs. The segments are one
#: hue (a wash; outlined when made or moved by hand), the GT and the
#: suggestions the next two slots, and the interval being marked neutral ink
#: (dashed: it isn't a segment until it is approved).
BAND_STYLES: dict[str, dict[str, Any]] = {
    "found": {"fillcolor": f"rgba({_BLUE},0.13)", "line": {"width": 0}},
    "edited": {"fillcolor": f"rgba({_BLUE},0.13)",
               "line": {"width": 1.5, "color": f"rgba({_BLUE},0.9)"}},
    "manual": {"fillcolor": f"rgba({_BLUE},0.22)",
               "line": {"width": 1.5, "color": f"rgba({_BLUE},0.9)"}},
    "gt": {"fillcolor": f"rgba({_AQUA},0.08)",
           "line": {"width": 1.5, "color": f"rgba({_AQUA},0.95)"}},
    "suggestion": {"fillcolor": f"rgba({_ORANGE},0.07)",
                   "line": {"width": 1.2, "color": f"rgba({_ORANGE},0.95)", "dash": "dot"}},
    "mark": {"fillcolor": f"rgba({_NEUTRAL},0.09)",
             "line": {"width": 1.6, "color": f"rgba({_NEUTRAL},0.9)", "dash": "dash"}},
}
#: The band legend's names.
BAND_LABELS: dict[str, str] = {
    "found": "found segment", "edited": "edited", "manual": "added by hand",
    "gt": "ground truth", "suggestion": "suggestion",
    "mark": "being marked",
}
#: The graphs the sensor figure can show, top to bottom, by key.
GRAPH_ROWS: dict[str, str] = {
    "vertical": "vertical a",
    "altitude": "altitude",
    "accelerometer": "accelerometer",
    "gyroscope": "gyroscope",
    "magnetometer": "magnetometer",
}
_TITLES = {
    "vertical": ("Vertical acceleration", "m/s²"),
    "altitude": ("Barometric altitude", "m, from the first sample"),
    "accelerometer": ("Accelerometer", "m/s²"),
    "gyroscope": ("Gyroscope", "rad/s"),
    "magnetometer": ("Magnetometer", "µT"),
}
#: The stream each graph needs (the vertical acceleration comes from the
#: accelerometer).
_NEEDS = {"vertical": "accelerometer", "altitude": "barometer",
          "accelerometer": "accelerometer", "gyroscope": "gyroscope",
          "magnetometer": "magnetometer"}
_ROW_WEIGHT = {"vertical": 1.35}
_ROW_PX, _GAP_PX, _TOP_PX, _BOTTOM_PX = 190, 50, 34, 40
#: Segments get a "↑ +3.58 m" label once the view is at most this wide.
LABEL_SPAN_MS = 10 * 60_000


def emptyFigure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, x=0.5, y=0.5,
                          xref="paper", yref="paper", font={"size": 14, "color": _INK_2})
    figure.update_layout(xaxis={"visible": False}, yaxis={"visible": False},
                         paper_bgcolor=_SURFACE, plot_bgcolor=_SURFACE,
                         margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=300)
    return figure


#: What dragging on the graphs does.
DRAG_MODES = {"zoom": "zoom", "pan": "pan", "mark": "select"}


def sensorFigure(session: Any, recon: pd.DataFrame | None = None, *,
                 reconstruct: str = "none",
                 rows: Iterable[str] = tuple(GRAPH_ROWS),
                 bands: Iterable[Mapping[str, Any]] = (),
                 xrange: tuple[float, float] | None = None,
                 mark: tuple[float, float] | None = None,
                 dragMode: str = "zoom",
                 viewRevision: Any = 0,
                 uiRevision: Any = "sensors",
                 tz: str = TIMEZONE,
                 maxPoints: int = MAX_POINTS_PER_TRACE) -> go.Figure:
    """The graphs ``rows`` (keys of :data:`GRAPH_ROWS`, drawn in its order)
    over ``xrange`` (epoch ms; ``None`` = all) on one shared time axis, each
    with one y axis, its title on the left and, with several series, its
    legend on the right.

    ``recon`` is :func:`pyramidElevatorDist.reconstructedSignal`'s frame
    for the vertical acceleration, made with ``reconstruct``. ``bands`` are
    ``start_ms`` / ``end_ms`` / ``kind`` (a key of :data:`BAND_STYLES`)
    intervals shaded over every graph, with an optional ``label`` written
    over them once the view is at most :data:`LABEL_SPAN_MS` wide; ``mark``
    is the interval being marked. ``dragMode`` (a key of
    :data:`DRAG_MODES`) says what dragging does: box zoom, pan, or a
    horizontal box-select (what marking reads). The traces reach half a
    view past each edge, so panning shows data before the redraw. A new
    ``viewRevision`` makes plotly apply ``xrange`` even after the user
    zoomed.
    """
    s = streams(session)
    wanted = set(rows or ())
    shown = [key for key in GRAPH_ROWS if key in wanted]
    if not shown:
        return emptyFigure("pick a graph to show")
    lo, hi = _span(s, recon, xrange)
    if lo is None:
        return emptyFigure("no sensor data")
    reach = 0.5 * (hi - lo) if xrange is not None else 0.0
    dataLo, dataHi = lo - reach, hi + reach

    weights = [_ROW_WEIGHT.get(key, 1.0) for key in shown]
    paper = _ROW_PX * sum(weights) + _GAP_PX * (len(shown) - 1)
    figure = make_subplots(
        rows=len(shown), cols=1, shared_xaxes=True, row_heights=weights,
        vertical_spacing=_GAP_PX / paper if len(shown) > 1 else 0.0)
    rowOf = {key: i for i, key in enumerate(shown, start=1)}
    # a legend over each graph with x / y / z (one series needs none: its
    # title names it)
    legends = {key: ("legend" if n == 0 else f"legend{n + 1}")
               for n, key in enumerate(k for k in shown if k in (
                   "accelerometer", "gyroscope", "magnetometer") and s[k] is not None)}

    def add(key: str, t: np.ndarray, y: np.ndarray, name: str, color: str,
            width: float) -> None:
        td, yd = decimate(t, y, dataLo, dataHi, maxPoints)
        legend = legends.get(key)
        figure.add_trace(go.Scattergl(
            x=_axisMs(td, tz), y=yd, mode="lines", name=name,
            showlegend=legend is not None, legend=legend or "legend",
            line={"color": color, "width": width},
            hovertemplate=f"{name}  %{{y:.3f}}<extra></extra>"),
            row=rowOf[key], col=1)

    notes: dict[str, str] = {}
    for key in ("accelerometer", "gyroscope", "magnetometer"):
        frame = s[key]
        if key not in rowOf or frame is None:
            continue
        t = frame["timestamp_ms"].to_numpy(dtype=float)
        for axis, color in zip("xyz", _XYZ_COLORS):
            add(key, t, frame[axis].to_numpy(dtype=float), f"{key[:3]} {axis}", color, 1.2)

    if "vertical" in rowOf:
        values = np.array([])
        if recon is not None and len(recon):
            values, label, _ = displaySeries(recon, has_gyro=s["gyroscope"] is not None,
                                             reconstruct=reconstruct)
        if len(values):
            name = (label if reconstruct in (None, "none") or s["gyroscope"] is None
                    else f"{label} ({reconstruct})")
            add("vertical", recon["timestamp_ms"].to_numpy(dtype=float), values, name,
                _ONE_SERIES, 1.5)
            notes["vertical"] = name
        elif s["accelerometer"] is not None:
            notes["vertical"] = "couldn't reconstruct it"

    if "altitude" in rowOf and s["barometer"] is not None:
        try:
            alt = barometricAltitude(s["barometer"][["timestamp_ms", "pressure"]])
            alt_m = alt["altitude_m"].to_numpy(dtype=float)
            add("altitude", alt["timestamp_ms"].to_numpy(dtype=float), alt_m - alt_m[0],
                "altitude", _ONE_SERIES, 1.5)
        except PyramidElevatorDistError:
            notes["altitude"] = "couldn't compute it"

    annotations = []
    for key in shown:
        title, unit = _TITLES[key]
        extra = f" · {notes[key]}" if key in notes else ""
        top = figure.get_subplot(rowOf[key], 1).yaxis.domain[1]
        annotations.append(_rowTitle(title, unit + extra, top))
        if s[_NEEDS[key]] is None:
            annotations.append({
                "text": f"no {_NEEDS[key]} data", "showarrow": False, "x": 0.5, "y": 0.5,
                "xref": _ref("x", rowOf[key]) + " domain",
                "yref": _ref("y", rowOf[key]) + " domain",
                "font": {"color": _INK_2, "size": 12}})

    shapes = [_band(b["start_ms"], b["end_ms"], b.get("kind", "found"), tz)
              for b in bands if _finite(b.get("start_ms")) and _finite(b.get("end_ms"))]
    if hi - lo <= LABEL_SPAN_MS:
        annotations += [_bandLabel(b, tz) for b in bands
                        if b.get("label") and _finite(b.get("start_ms"))
                        and _finite(b.get("end_ms"))
                        and lo <= (float(b["start_ms"]) + float(b["end_ms"])) / 2 <= hi]
    if mark is not None and _finite(mark[0]) and _finite(mark[1]):
        shapes.append(_band(mark[0], mark[1], "mark", tz))

    _style(figure)
    figure.update_layout(
        shapes=shapes, annotations=annotations,
        height=int(paper + _TOP_PX + _BOTTOM_PX),
        margin={"l": 64, "r": 16, "t": _TOP_PX, "b": _BOTTOM_PX},
        hovermode="x unified",
        dragmode=DRAG_MODES.get(dragMode, "zoom"),
        selectdirection="h",
        # The user's zoom (y included) survives redraws and mode changes;
        # the drag mode is only set here (the modebar's drag buttons are off).
        uirevision=str(uiRevision),
        # A new mark (or none) clears plotly's own selection box: the mark
        # band shows what was marked.
        selectionrevision=str(mark),
        **{legend: _legendAbove(figure, rowOf[key]) for key, legend in legends.items()},
    )
    figure.update_xaxes(type="date", range=[str(x) for x in _axisMs([lo, hi], tz)],
                        uirevision=str(viewRevision), showspikes=True,
                        spikemode="across", spikesnap="cursor", spikecolor=_AXIS,
                        spikethickness=1, spikedash="solid")
    figure.update_xaxes(showticklabels=True, row=len(shown), col=1)
    return figure


def _ref(axis: str, row: int) -> str:
    """Row ``row``'s ``x`` / ``y`` axis reference: ``x``, ``x2``, …"""
    return axis if row == 1 else f"{axis}{row}"


def _rowTitle(title: str, unit: str, top: float) -> dict:
    """A graph's title, on the left just above it: its name, then its unit
    (and any note) in the secondary ink."""
    return {"text": f"<b>{title}</b>  <span style='color:{_INK_2}'>{unit}</span>",
            "showarrow": False, "xref": "paper", "yref": "paper", "x": 0, "y": top,
            "xanchor": "left", "yanchor": "bottom", "yshift": 4,
            "font": {"size": 12.5, "color": _INK}}


def _bandLabel(band: Mapping[str, Any], tz: str) -> dict:
    """A segment's label, at the top of the first graph over its middle."""
    middle = (float(band["start_ms"]) + float(band["end_ms"])) / 2
    return {"text": str(band["label"]), "showarrow": False,
            "x": str(_axisMs([middle], tz)[0]), "xref": "x",
            "y": 1, "yref": "y domain", "yanchor": "top", "yshift": -2,
            "font": {"size": 11, "color": _INK}, "bgcolor": "rgba(255,255,255,0.85)",
            "borderpad": 2}


def _style(figure: go.Figure) -> None:
    """The shared look: white surface, hairline grid, quiet axes and a light
    hover label."""
    figure.update_layout(
        template="plotly_white", paper_bgcolor=_SURFACE, plot_bgcolor=_SURFACE,
        font={"family": _FONT, "size": 12, "color": _INK_2},
        hoverlabel={"bgcolor": _SURFACE, "bordercolor": _GRID,
                    "font": {"family": _FONT, "size": 12, "color": _INK}})
    figure.update_xaxes(showgrid=True, gridcolor=_GRID, gridwidth=1, zeroline=False,
                        showline=True, linecolor=_GRID, ticks="",
                        tickfont={"size": 11, "color": _INK_2})
    figure.update_yaxes(showgrid=True, gridcolor=_GRID, gridwidth=1, zeroline=True,
                        zerolinecolor=_AXIS, zerolinewidth=1, showline=False, ticks="",
                        nticks=6, tickfont={"size": 11, "color": _INK_2})


def _legendAbove(figure: go.Figure, row: int) -> dict:
    """A horizontal legend on the right, just above row ``row`` (its title
    is on the left)."""
    top = figure.get_subplot(row, 1).yaxis.domain[1]
    return {"orientation": "h", "x": 1, "xanchor": "right", "y": top,
            "yanchor": "bottom", "font": {"size": 11, "color": _INK_2},
            "bgcolor": "rgba(0,0,0,0)", "itemwidth": 30,
            "itemclick": "toggle", "itemdoubleclick": "toggleothers"}


def rideDetailFigure(detail: RideDetail, recon: pd.DataFrame | None = None, *,
                     reconstruct: str = "none", hasGyro: bool = True,
                     tz: str = TIMEZONE, maxPoints: int = MAX_POINTS_PER_TRACE) -> go.Figure:
    """One ride in detail (:class:`pyramidElevatorApp.data.uiData.rides.RideDetail`).

    Top: the R² of every (half-width W, plateau f) template at each lobe,
    the chosen shape marked ×. Middle: the vertical acceleration shown on
    the sensor graphs (``recon``, ``reconstruct``), the one the
    trapezoid predictor fitted, and its fitted trapezoid pair. Bottom: the
    best up / down template R² along the trace.
    """
    lo = detail.start_ms - 1000.0 * DETAIL_PAD_S
    hi = detail.end_ms + 1000.0 * DETAIL_PAD_S
    lobes = detail.lobes
    titles = (
        [f"lobe 1 R² at {_clock(lobes[0].t_ms, tz)}", f"lobe 2 R² at {_clock(lobes[1].t_ms, tz)}"]
        if lobes else ["lobe 1 R²", "lobe 2 R²"]) + [
        "vertical acceleration and the trapezoid fit (m/s²)",
        "best template R² along the trace"]
    figure = make_subplots(
        rows=3, cols=2, specs=[[{}, {}], [{"colspan": 2}, None], [{"colspan": 2}, None]],
        row_heights=[0.36, 0.40, 0.24], vertical_spacing=0.11,
        horizontal_spacing=0.1, subplot_titles=titles)

    # --- heatmaps
    if detail.heatmaps is not None and lobes is not None:
        for col, (heat, lobe) in enumerate(zip(detail.heatmaps, lobes), start=1):
            figure.add_trace(go.Heatmap(
                z=heat, x=detail.grid_f, y=detail.grid_w_s, coloraxis="coloraxis",
                hovertemplate="W %{y:.2f} s · f %{x:.2f} · R² %{z:.3f}<extra></extra>"),
                row=1, col=col)
            figure.add_trace(go.Scatter(
                x=[lobe.frac_flat], y=[lobe.half_width_s], mode="markers",
                marker={"symbol": "x-thin", "size": 12, "line": {"width": 2.5, "color": _XYZ_COLORS[1]}},
                showlegend=False, hovertemplate="fitted: W %{y:.2f} s · f %{x:.2f}<extra></extra>"),
                row=1, col=col)
            figure.update_xaxes(title_text="plateau f", row=1, col=col)
            figure.update_yaxes(title_text="half-width W (s)", row=1, col=col)
    else:
        for xref, yref in (("x", "y"), ("x2", "y2")):
            _note(figure, detail.fit_note or "no template-match fit", xref, yref)

    # --- signal + fit
    if recon is not None and len(recon):
        values, label, _ = displaySeries(recon, has_gyro=hasGyro, reconstruct=reconstruct)
        if len(values):
            td, yd = decimate(recon["timestamp_ms"].to_numpy(dtype=float), values, lo, hi,
                              maxPoints)
            name = label if reconstruct in (None, "none") or not hasGyro \
                else f"{label} ({reconstruct})"
            figure.add_trace(go.Scattergl(
                x=_axisMs(td, tz), y=yd, mode="lines", name=name, legend="legend",
                line={"color": _AXIS, "width": 1.2}), row=2, col=1)
    if detail.template_ms is not None:
        x = _axisMs(detail.template_ms, tz)
        figure.add_trace(go.Scattergl(
            x=x, y=detail.a_smooth, mode="lines", name="a_z the fit used", legend="legend",
            line={"color": _XYZ_COLORS[0], "width": 1.5}), row=2, col=1)
        figure.add_trace(go.Scattergl(
            x=x, y=detail.a_template, mode="lines", name="trapezoid fit", legend="legend",
            line={"color": _XYZ_COLORS[1], "width": 2}), row=2, col=1)
    else:
        _note(figure, detail.template_note or "no trapezoid fit", "x3", "y3")

    # --- template R² along the trace
    if detail.correlation_ms is not None and len(detail.correlation_ms):
        x = _axisMs(detail.correlation_ms, tz)
        for values, name, color in ((detail.best_pos_r2, "best R² (+ lobe)", _XYZ_COLORS[0]),
                                    (detail.best_neg_r2, "best R² (− lobe)", _XYZ_COLORS[1])):
            values = np.asarray(values, dtype=float)
            values = np.where(np.isfinite(values), values, np.nan)  # −inf: nothing fits there
            figure.add_trace(go.Scattergl(
                x=x, y=values, mode="lines", name=name, legend="legend2",
                line={"color": color, "width": 1.5}), row=3, col=1)
    figure.update_yaxes(range=[0, 1.05], row=3, col=1)

    # --- the ride, the lobe centres
    shapes = [{**_band(detail.start_ms, detail.end_ms, "found", tz), "xref": "x3",
               "yref": "y3 domain"},
              {**_band(detail.start_ms, detail.end_ms, "found", tz), "xref": "x4",
               "yref": "y4 domain"}]
    for lobe in lobes or ():
        for axis in ("3", "4"):
            t = str(_axisMs([lobe.t_ms], tz)[0])
            shapes.append({"type": "line", "xref": f"x{axis}", "yref": f"y{axis} domain",
                           "x0": t, "x1": t, "y0": 0, "y1": 1,
                           "line": {"color": _INK_2, "width": 1, "dash": "dot"}})
    window = [str(x) for x in _axisMs([lo, hi], tz)]
    figure.update_xaxes(type="date", range=window, row=2, col=1)
    figure.update_xaxes(type="date", range=window, matches="x3", row=3, col=1)
    _style(figure)
    figure.update_layout(
        height=720, shapes=shapes, hovermode="closest",
        margin={"l": 64, "r": 20, "t": 40, "b": 30},
        coloraxis={"colorscale": _SEQUENTIAL_BLUE, "cmin": 0, "cmax": 1,
                   "colorbar": {"title": {"text": "R²", "font": {"color": _INK_2}},
                                "len": 0.32, "y": 1, "yanchor": "top", "thickness": 10,
                                "outlinewidth": 0, "tickfont": {"color": _INK_2}}},
        legend={**_legendAbove(figure, 2), "x": 1},
        legend2={**_legendAbove(figure, 3), "x": 1},
    )
    for i, annotation in enumerate(figure.layout.annotations[:4]):   # the subplot titles
        annotation.update(font={"size": 12.5, "color": _INK})
        if i >= 2:   # the wide rows: title left, legend right
            annotation.update(x=0, xanchor="left")
    return figure


# --------------------------------------------------------------------------
# The gramushka page
# --------------------------------------------------------------------------

#: A barometer estimate snapped further than SNAP_FLAG_M (the error red).
_FLAGGED = "#c62828"


def floorWalkFigure(walk: FloorWalk, floors: list[Floor] | None = None, *,
                    tz: str = TIMEZONE) -> go.Figure:
    """The height over time: each GT ride from where it starts to where it
    ends (flat between rides), the estimate of each ride's end (the open
    circles; when snapped, a dotted line to the floor it was snapped to)
    and, when the plan's floors were extracted, a line per floor."""
    steps = walk.steps
    if not steps:
        return emptyFigure("no GT rides to walk over the floors")
    figure = go.Figure()
    x: list[float] = []
    y: list[float] = []
    hover: list[str] = []
    for step in steps:
        moved = f"{step.from_floor} → {step.to_floor}<br>" if walk.snapped else ""
        gt = "" if step.gt_m is None else f" (GT {step.gt_m:+.2f})"
        text = (f"ride {step.index + 1} {step.direction} · "
                f"{_clock(step.start_ms, tz)}<br>{moved}Δh {step.height_m:+.2f} m{gt}")
        x += [step.start_ms, step.end_ms]
        y += [step.from_m, step.to_m]
        hover += [text, text]
    figure.add_trace(go.Scatter(
        x=_axisMs(x, tz), y=y, mode="lines+markers", name="the rides",
        line={"color": _ONE_SERIES, "width": 2}, marker={"size": 4},
        hovertext=hover, hoverinfo="text"))

    est = [s for s in steps if s.estimate_m is not None]
    if est:
        ends = list(_axisMs([s.end_ms for s in est], tz))
        if walk.snapped:
            cx: list[Any] = []
            cy: list[Any] = []
            for end, s in zip(ends, est):
                cx += [end, end, None]
                cy += [s.estimate_m, s.to_m, None]
            figure.add_trace(go.Scatter(
                x=cx, y=cy, mode="lines", hoverinfo="skip", showlegend=False,
                line={"color": _XYZ_COLORS[1], "width": 1, "dash": "dot"}))
        source = "barometer" if any(s.barometer_m is not None for s in est) else "GT"
        figure.add_trace(go.Scatter(
            x=ends, y=[s.estimate_m for s in est], mode="markers",
            name=f"{source} estimate", hoverinfo="text",
            marker={"symbol": "circle-open", "size": 9, "line": {"width": 2},
                    "color": [_FLAGGED if s.flagged else _XYZ_COLORS[1] for s in est]},
            hovertext=[_estimateText(s, source) for s in est]))

    heights = [h for s in steps for h in (s.from_m, s.to_m, s.estimate_m) if h is not None]
    lo, hi = min(heights) - 2.0, max(heights) + 2.0
    for floor in floors or []:
        if not lo <= floor.elevation_m <= hi:
            continue
        figure.add_hline(y=floor.elevation_m, layer="below",
                         line={"color": _AXIS, "width": 1, "dash": "dot"})
        figure.add_annotation(
            x=0, xref="paper", xanchor="left", y=floor.elevation_m, yanchor="bottom",
            text=f"{floor.name} · {floor.elevation_m:+.2f}", showarrow=False,
            font={"size": 10, "color": _INK_2}, bgcolor="rgba(255,255,255,0.8)")
    _style(figure)
    figure.update_layout(
        height=420, margin={"l": 50, "r": 10, "t": 30, "b": 36},
        showlegend=True, hovermode="closest",
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02,
                "yanchor": "bottom", "font": {"size": 11, "color": _INK_2}})
    figure.update_yaxes(range=[lo, hi], zeroline=False, title={
        "text": "m, from the plan's ±0.00" if walk.snapped else "m, from the start (0)",
        "font": {"size": 11}})
    return figure


#: A walk's phones: the three categorical slots, then the same again dashed
#: (identity never by colour alone past three: the legend and hover name
#: every phone).
_PHONE_DASHES = ("solid", "dash", "dot")


def walkFigure(view: Any, *, tz: str = TIMEZONE) -> go.Figure:
    """A walk (:class:`~pyramidElevatorApp.data.uiData.groups.WalkView`):
    every phone's barometer height on the walk's clock, the GT walk over
    them, its rides as bands and the plan's floors as lines. A recording
    whose barometer copies another's starts hidden (click it in the legend)."""
    if not view.traces and not view.walk:
        return emptyFigure("no barometer and no GT for this walk")
    figure = go.Figure()
    heights: list[float] = []
    # the real phones take the slots in order; a copy takes its original's, dotted
    slot = {t.experiment_id: i for i, t in
            enumerate(t for t in view.traces if t.copy_of is None)}
    for trace in view.traces:
        name = f"{trace.experiment_id} · {trace.phone}"
        i = slot.get(trace.experiment_id if trace.copy_of is None else trace.copy_of, 0)
        dash = _PHONE_DASHES[(i // 3) % 3]
        if trace.copy_of is not None:
            name += f" (copy of {trace.copy_of})"
            dash = "dot"
        figure.add_trace(go.Scatter(
            x=_axisMs(trace.t_ms, tz), y=trace.height_m, mode="lines", name=name,
            line={"color": _XYZ_COLORS[i % 3], "width": 1.5, "dash": dash},
            visible="legendonly" if trace.copy_of is not None else True,
            hovertemplate="%{y:.2f} m"))
        if trace.copy_of is None and len(trace.height_m):
            heights += [float(np.nanmin(trace.height_m)), float(np.nanmax(trace.height_m))]
    if view.walk:
        figure.add_trace(go.Scatter(
            x=_axisMs([t for t, _ in view.walk], tz), y=[h for _, h in view.walk],
            mode="lines+markers", name="GT walk", line={"color": _INK, "width": 2.5},
            marker={"size": 5}, hovertemplate="GT %{y:.2f} m"))
        heights += [h for _, h in view.walk]
    gt = view.record.gt
    for ride in (gt.rides if gt else []):
        figure.add_shape(**_band(ride.start_ms, ride.end_ms, "gt", tz))
    lo, hi = (min(heights) - 2.0, max(heights) + 2.0) if heights else (-5.0, 5.0)
    snapped = bool(gt and gt.snapped)
    for floor in view.floors if snapped else []:
        if not lo <= floor.elevation_m <= hi:
            continue
        figure.add_hline(y=floor.elevation_m, layer="below",
                         line={"color": _AXIS, "width": 1, "dash": "dot"})
        figure.add_annotation(
            x=0, xref="paper", xanchor="left", y=floor.elevation_m, yanchor="bottom",
            text=f"{floor.name} · {floor.elevation_m:+.2f}", showarrow=False,
            font={"size": 10, "color": _INK_2}, bgcolor="rgba(255,255,255,0.8)")
    _style(figure)
    figure.update_layout(
        height=460, margin={"l": 50, "r": 10, "t": 30, "b": 36},
        showlegend=True, hovermode="x unified",
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02,
                "yanchor": "bottom", "font": {"size": 11, "color": _INK_2}})
    figure.update_yaxes(range=[lo, hi], zeroline=False, title={
        "text": ("m, from the plan's ±0.00" if snapped else
                 "m, from the first ride's start" if view.walk else "m, from the start"),
        "font": {"size": 11}})
    return figure


def _estimateText(step: Any, source: str) -> str:
    change = step.barometer_m if step.barometer_m is not None else step.gt_m
    text = f"ride {step.index + 1}: {source} Δh {change:+.2f} m → {step.estimate_m:.2f} m"
    if step.snap_m is not None:
        text += f"<br>snapped {step.snap_m:.2f} m to {step.to_floor}"
        if step.flagged:
            text += " — flagged"
    return text


def _clock(ms: float, tz: str) -> str:
    return toLocal([ms], tz)[0].strftime("%H:%M:%S.%f")[:-4]


def _note(figure: go.Figure, text: str, xref: str, yref: str) -> None:
    """A grey message in the middle of a subplot that has nothing to show."""
    figure.add_annotation(text=text, showarrow=False, x=0.5, y=0.5,
                          xref=f"{xref} domain", yref=f"{yref} domain",
                          font={"color": _INK_2, "size": 12})
    figure.update_xaxes(visible=False, selector={"anchor": yref})
    figure.update_yaxes(visible=False, selector={"anchor": xref})


def decimate(t: np.ndarray, y: np.ndarray, lo: float, hi: float,
             maxPoints: int) -> tuple[np.ndarray, np.ndarray]:
    """``(t, y)`` over ``[lo, hi]`` (plus one sample each side), cut to at
    most ``maxPoints`` by keeping each bucket's min and max, so peaks
    survive."""
    i0 = max(int(np.searchsorted(t, lo, side="left")) - 1, 0)
    i1 = min(int(np.searchsorted(t, hi, side="right")) + 1, len(t))
    t, y = t[i0:i1], y[i0:i1]
    if len(t) <= maxPoints:
        return t, y
    buckets = max(maxPoints // 2, 1)
    size = math.ceil(len(t) / buckets)
    padded = np.concatenate([y, np.full(buckets * size - len(y), y[-1])])
    grid = padded.reshape(buckets, size)
    base = np.arange(buckets) * size
    keep = np.unique(np.concatenate([base + grid.argmin(axis=1),
                                     base + grid.argmax(axis=1)]))
    keep = keep[keep < len(t)]
    return t[keep], y[keep]


def _span(s: Mapping[str, pd.DataFrame | None], recon: pd.DataFrame | None,
          xrange: tuple[float, float] | None) -> tuple[float | None, float | None]:
    if xrange is not None and _finite(xrange[0]) and _finite(xrange[1]) \
            and xrange[1] > xrange[0]:
        return float(xrange[0]), float(xrange[1])
    frames = [f for f in s.values() if f is not None]
    if not frames:
        return None, None
    return (min(float(f["timestamp_ms"].iloc[0]) for f in frames),
            max(float(f["timestamp_ms"].iloc[-1]) for f in frames))


def _axisMs(ms, tz: str) -> np.ndarray:
    """Epoch ms as naive local datetime strings (``YYYY-MM-DDTHH:MM:SS.mmm``)
    for the date axis. Not numbers: plotly shows numeric dates in the
    browser's own timezone."""
    local = toLocal(ms, tz).values.astype("datetime64[ms]")
    return np.datetime_as_string(local, unit="ms")


def _band(start_ms: float, end_ms: float, kind: str, tz: str) -> dict:
    x0, x1 = (str(x) for x in _axisMs([start_ms, end_ms], tz))
    return {"type": "rect", "xref": "x", "yref": "paper", "x0": x0, "x1": x1,
            "y0": 0, "y1": 1, "layer": "below", **BAND_STYLES.get(kind, BAND_STYLES["found"])}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
