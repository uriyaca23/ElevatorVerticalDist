"""The run report's figures: matplotlib PNGs (:mod:`.report` lays them out).

Each function returns the PNG bytes, or ``b""`` when there is nothing to
draw. Times are drawn as local wall-clock times in ``tz``.
"""
from __future__ import annotations

import io
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from pyramidElevatorDist import PredictionOutput
from pyramidElevatorDist.exceptions import PyramidElevatorDistError
from pyramidElevatorDist.signal import barometricAltitude, displaySeries

from pyramidElevatorApp.data.uiData.production.entranceMap import EntranceContext
from pyramidElevatorApp.data.uiData.rides import Ride, RideDetail

__all__ = ["entranceGpsPng", "entranceSignalPng", "correlationPng",
           "trapezoidFitPng", "zuptPositionPng", "UP_COLOR", "DOWN_COLOR"]

UP_COLOR = "#1f6feb"
DOWN_COLOR = "#b54a9b"
_SELECTED = "#f0a500"
_INK = "#233044"
_MUTED = "#9aa5b1"
_HULL = "#8e24aa"
_MOVE = "#e65100"
_SWITCH = "#d50000"
_DPI = 180


def _moveCmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("movement", ["#ffcc80", "#bf360c"])


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _local(ms: Any, tz: str) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(np.asarray(ms, dtype="float64"), unit="ms", utc=True)
    return stamps.tz_convert(tz).tz_localize(None)


def _style(ax) -> None:
    """Tight, low-chrome axes (the old report's look)."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_MUTED)
        ax.spines[spine].set_linewidth(0.6)
    ax.tick_params(colors="#5b6677", labelsize=8, length=3, width=0.6)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)
    ax.grid(True, alpha=0.18, lw=0.5)
    ax.set_facecolor("#fbfcfe")


def _timeAxis(ax) -> None:
    from matplotlib.dates import DateFormatter
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M:%S"))


def _png(fig) -> bytes:
    plt = _pyplot()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_DPI, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _box(ax, text: str, loc: str = "upper left") -> None:
    x, ha = (0.01, "left") if "left" in loc else (0.99, "right")
    ax.text(x, 0.98, text, transform=ax.transAxes, ha=ha, va="top", fontsize=7,
            family="monospace", zorder=20,
            bbox={"facecolor": "#ffffff", "alpha": 0.85, "edgecolor": "#888",
                  "boxstyle": "round,pad=0.3"})


def _rideColor(ride: Ride) -> str:
    return UP_COLOR if ride.direction == "up" else DOWN_COLOR


# --------------------------------------------------------------------------
# An entrance
# --------------------------------------------------------------------------

def entranceGpsPng(context: EntranceContext | None, point: tuple[float, float],
                   tz: str, size: tuple[float, float] = (8.0, 3.0)) -> bytes:
    """The GPS around the entrance (no map background), as the run page's
    map draws it: the movement next to it (light far away, dark at it), the
    stay's fixes and hull, and the switch. ``point`` (lat, lon) is the
    entrance's stay centre, drawn when there is no context."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=size, dpi=_DPI)
    lats = [point[0]]
    if context is not None:
        if context.hull.lat:
            ax.fill(context.hull.lon, context.hull.lat, color=_HULL, alpha=0.18, lw=0)
            ax.plot(context.hull.lon, context.hull.lat, color=_HULL, lw=1.4,
                    label=f"stay hull ({context.hull.area_m2:,.0f} m²)")
        if len(context.stay):
            ax.scatter(context.stay.lon, context.stay.lat, s=3, color=_HULL, alpha=0.6,
                       linewidths=0, label=f"stay fixes ({len(context.stay):,})")
        if len(context.movement):
            t = np.asarray(context.movement.t_ms, dtype=float)
            k = (t - t.min()) / max(float(t.max() - t.min()), 1.0)
            closeness = k if context.arriving else 1.0 - k
            ax.plot(context.movement.lon, context.movement.lat, color=_MOVE, lw=1.2, alpha=0.7)
            ax.scatter(context.movement.lon, context.movement.lat, s=6, c=closeness,
                       cmap=_moveCmap(), vmin=0, vmax=1, linewidths=0,
                       label=f"movement {'before' if context.arriving else 'after'} "
                             f"({context.movement_minutes:g} min)")
        fixes = [f for f in (context.previous_fix, context.entrance_fix) if f is not None]
        if fixes:
            ax.plot([f.lon for f in fixes], [f.lat for f in fixes], color=_SWITCH, lw=2.0,
                    marker="o", markersize=5, label="entrance (switch)")
        lats += [*context.stay.lat, *context.movement.lat]
    else:
        ax.scatter([point[1]], [point[0]], s=60, color=_SWITCH, label="entrance")
    ax.set_aspect(1.0 / max(math.cos(math.radians(float(np.mean(lats)))), 0.1),
                  adjustable="datalim")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.ticklabel_format(useOffset=False)
    ax.legend(loc="best", fontsize=7, frameon=True, framealpha=0.85)
    _style(ax)
    return _png(fig)


def entranceSignalPng(recon: pd.DataFrame | None, barometer: pd.DataFrame | None,
                      rides: Iterable[Ride], *, hasGyro: bool, reconstruct: str,
                      tz: str, entranceMs: float | None = None,
                      size: tuple[float, float] = (8.0, 4.2)) -> bytes:
    """The vertical acceleration (and the barometric altitude, when there is
    a barometer) over the entrance's window, the rides shaded and numbered."""
    rides = list(rides)
    values = None
    if recon is not None and len(recon):
        values, label, _ = displaySeries(recon, has_gyro=hasGyro, reconstruct=reconstruct)
    altitude = None
    if barometer is not None and len(barometer):
        try:
            altitude = barometricAltitude(barometer[["timestamp_ms", "pressure"]])
        except PyramidElevatorDistError:
            altitude = None
    if values is None and altitude is None:
        return b""
    times = [f["timestamp_ms"] for f in (recon, altitude) if f is not None and len(f)]
    span = float(max(t.max() for t in times) - min(t.min() for t in times)) or 1.0
    plt = _pyplot()
    rows = [r for r in (values is not None, altitude is not None) if r]
    fig, axes = plt.subplots(len(rows), 1, figsize=size, dpi=_DPI, sharex=True,
                             squeeze=False)
    axes = axes[:, 0]
    i = 0
    if values is not None:
        ax = axes[i]
        i += 1
        ax.plot(_local(recon["timestamp_ms"], tz), values, color=_INK, lw=0.5, alpha=0.85)
        ax.set_ylabel(f"{label} (m/s²)" if reconstruct in (None, "none") or not hasGyro
                      else f"{label} ({reconstruct}, m/s²)", fontsize=8)
    if altitude is not None:
        ax = axes[i]
        alt_m = altitude["altitude_m"].to_numpy(dtype=float)
        ax.plot(_local(altitude["timestamp_ms"], tz), alt_m - alt_m[0], color="#8c564b", lw=0.9)
        ax.set_ylabel("altitude (m)", fontsize=8)
    for ax in axes:
        for ride in rides:
            lo, hi = _local([ride.start_ms, ride.end_ms], tz)
            ax.axvspan(lo, hi, color=_rideColor(ride), alpha=0.18, lw=0)
        if entranceMs is not None:
            ax.axvline(_local([entranceMs], tz)[0], color="#c0392b", lw=0.8, ls="--", alpha=0.8)
        _style(ax)
        _timeAxis(ax)
    top = axes[0]
    labels: list[tuple[float, str, str]] = []   # (centre ms, text, colour)
    for n, ride in enumerate(rides, start=1):
        mid = (ride.start_ms + ride.end_ms) / 2.0
        if labels and mid - labels[-1][0] < 0.02 * span:   # too close: join them
            labels[-1] = (labels[-1][0], f"{labels[-1][1]},{n}", labels[-1][2])
        else:
            labels.append((mid, str(n), _rideColor(ride)))
    for mid, text, color in labels:
        top.annotate(text, (_local([mid], tz)[0], 1.0), xycoords=("data", "axes fraction"),
                     ha="center", va="bottom", fontsize=7, color=color, fontweight="bold")
    axes[-1].set_xlabel("local time")
    fig.autofmt_xdate()
    return _png(fig)


# --------------------------------------------------------------------------
# A ride
# --------------------------------------------------------------------------

def correlationPng(detail: RideDetail, tz: str,
                   size: tuple[float, float] = (7.6, 2.1)) -> bytes:
    """The template-match R² of each sign around the ride."""
    if detail.correlation_ms is None or not len(detail.correlation_ms):
        return b""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=size, dpi=_DPI)
    t = _local(detail.correlation_ms, tz)
    pos = np.where(np.isfinite(detail.best_pos_r2), detail.best_pos_r2, np.nan)
    neg = np.where(np.isfinite(detail.best_neg_r2), detail.best_neg_r2, np.nan)
    ax.plot(t, pos, color="#2980b9", lw=0.9, label="max R² (+)")
    ax.plot(t, neg, color="#c0392b", lw=0.9, label="max R² (−)")
    lo, hi = _local([detail.start_ms, detail.end_ms], tz)
    ax.axvspan(lo, hi, color=_SELECTED, alpha=0.12, lw=0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("local time")
    ax.set_ylabel("R² (per sign)")
    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    _style(ax)
    _timeAxis(ax)
    fig.autofmt_xdate()
    return _png(fig)


def trapezoidFitPng(detail: RideDetail, size: tuple[float, float] = (7.6, 2.2)) -> bytes:
    """The fitted trapezoid pair over the smoothed vertical acceleration,
    in seconds from the fit window's first sample."""
    if detail.template_ms is None or detail.a_smooth is None or detail.a_template is None:
        return b""
    t_ms = np.asarray(detail.template_ms, dtype=float)
    if not t_ms.size:
        return b""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=size, dpi=_DPI)
    t = (t_ms - t_ms[0]) / 1000.0
    ax.plot(t, detail.a_smooth, color="#2c3e50", lw=0.9, label="a_smooth")
    ax.plot(t, detail.a_template, color="#c0392b", lw=1.6, alpha=0.9,
            label="trapezoid template")
    ax.axhline(0.0, color="#888", lw=0.4, ls="--", alpha=0.6)
    p = detail.template_params or {}
    for name in ("t_c1", "t_c2"):
        v = p.get(name)
        if v is not None and math.isfinite(float(v)):
            ax.axvline(float(v), color="#c0392b", lw=0.6, ls=":", alpha=0.7)
    if p:
        def f(name: str, fmt: str) -> str:
            try:
                v = float(p.get(name))
            except (TypeError, ValueError):
                return "—"
            return format(v, fmt) if math.isfinite(v) else "—"
        _box(ax, f"A_used={f('A_used', '.2f')} m/s²  W={f('W', '.2f')}s  "
                 f"f={f('f', '.2f')}  sign={f('sign', '+.0f')}\n"
                 f"t_c1={f('t_c1', '.2f')}s  t_c2={f('t_c2', '.2f')}s  "
                 f"R²={f('joint_r2', '.3f')}  v_peak={f('v_peak_measured', '+.2f')} m/s")
    ax.set_xlabel("t (s, ride-local)")
    ax.set_ylabel("a (m/s²)")
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    _style(ax)
    return _png(fig)


def zuptPositionPng(output: PredictionOutput | None,
                    size: tuple[float, float] = (7.6, 2.0)) -> bytes:
    """The ZUPT double-integrated position with its motion window shaded."""
    g = output.additional_graph_data if output is not None else {}
    pos = g.get("pos_curve")
    if pos is None:
        return b""
    pos = np.asarray(pos, dtype=float)
    if not pos.size:
        return b""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=size, dpi=_DPI)
    idx = np.arange(pos.size)
    ax.plot(idx, pos, color="#27ae60", lw=1.1, label="pos(t)")
    start, end = g.get("start_idx"), g.get("end_idx")
    if (start is not None and end is not None and math.isfinite(start)
            and math.isfinite(end) and int(end) > int(start)):
        ax.axvspan(int(start), int(end), color="#27ae60", alpha=0.15, label="motion window")
    ax.axhline(0.0, color="#888", lw=0.4, ls="--", alpha=0.6)
    bits = []
    if g.get("n_active") is not None:
        bits.append(f"n_active={int(g['n_active'])}")
    frac = g.get("active_fraction")
    if frac is not None and math.isfinite(float(frac)):
        bits.append(f"active_frac={float(frac):.2f}")
    if g.get("method"):
        bits.append(f"method={g['method']}")
    if bits:
        _box(ax, "  ".join(bits))
    ax.set_xlabel("sample index")
    ax.set_ylabel("pos (m)")
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    _style(ax)
    return _png(fig)
