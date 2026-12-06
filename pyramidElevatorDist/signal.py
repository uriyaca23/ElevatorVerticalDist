"""Public display-signal API.

The UI plots the acceleration the pipeline actually operates on, but must not
reach into detector internals. :func:`reconstructedSignal` returns that
whole-trace series — optionally after gyro orientation reconstruction — as a
clean, schema-validated frame, so the UI stays presentation-only.

``RECONSTRUCT_CHOICES`` is re-exported so the UI can offer the method picker
(``"none"`` + the accel+gyro filters) without importing the physics package.

Inputs are validated on entry; outputs are validated against
:data:`~pyramidElevatorDist.schemas.RECONSTRUCTED_SIGNAL_SCHEMA` /
:data:`~pyramidElevatorDist.schemas.ALTITUDE_SCHEMA` before being returned.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from pyramidElevatorDist._validation import (
    check_reconstruct,
    validate_acc,
    validate_gyro,
    validate_prs,
)
from pyramidElevatorDist.physics.barometric import pressure_to_altitude
from pyramidElevatorDist.physics.reconstruct_az import (
    RECONSTRUCT_CHOICES,
    reconstruct_az,
)
from pyramidElevatorDist.schemas import (
    ALTITUDE_SCHEMA,
    RECONSTRUCTED_SIGNAL_SCHEMA,
)
from pyramidElevatorDist.segmentation.algorithms.accelerometer_only.template_match.fit_elevator_parameters.common import (  # noqa: E501
    _a_mag_minus_g,
    _estimate_fs_hz,
    _vertical_accel,
)
from pyramidElevatorDist.utils.resampling import resample_frame

__all__ = [
    "reconstructedSignal",
    "barometricAltitude",
    "displaySeries",
    "DisplaySeries",
    "RECONSTRUCT_CHOICES",
]

#: The uniform cadence external input is normalized onto.
RESAMPLE_TARGET_HZ = 50

#: Human labels for the two vertical-acceleration display modes.
AZ_LABEL_RECONSTRUCTED = "a_z reconstructed"
AZ_LABEL_FALLBACK = "|a|-g"


class DisplaySeries(NamedTuple):
    """The trace :func:`displaySeries` picked: unpacks as
    ``(values, label, reconstructed)``."""

    values: np.ndarray     #: the chosen column as float (empty when no data)
    label: str             #: "a_z reconstructed" or "|a|-g"
    reconstructed: bool    #: True when the signed, reconstructed a_z is shown


def reconstructedSignal(
    acc: pd.DataFrame,
    gyro: pd.DataFrame | None = None,
    reconstruct: str = "none",
    resample: bool = True,
) -> pd.DataFrame:
    """Whole-trace vertical-acceleration series for display.

    Parameters
    ----------
    acc:
        Raw accelerometer samples — columns ``timestamp_ms``, ``x``, ``y``,
        ``z``. May be at any (even variable) sample rate.
    gyro:
        Optional gyroscope stream (``timestamp_ms``, ``x``, ``y``, ``z``,
        rad/s). Required for a meaningful reconstruction; ignored when
        ``reconstruct == "none"``.
    reconstruct:
        One of :data:`RECONSTRUCT_CHOICES`. ``"none"`` (default) returns the
        plain vertical accel; any filter name returns the gyro
        orientation-corrected "reconstructed a_z". Unknown names raise
        :class:`~pyramidElevatorDist.exceptions.UnknownReconstructError`,
        with or without a gyro.
    resample:
        When ``True`` (default), ``acc`` is first normalized onto the uniform
        50 Hz grid, as the segmentor and predictors do. Set ``False`` when ``acc``
        is already at the canonical cadence.

    Returns
    -------
    pandas.DataFrame
        Columns ``timestamp_ms``, ``a_vert`` (gravity-projected vertical accel,
        m/s², post-reconstruction), ``a_mag_g`` (``|a| − g``), validated
        against ``RECONSTRUCTED_SIGNAL_SCHEMA``.
    """
    acc = validate_acc(acc, func="reconstructedSignal")
    gyro = validate_gyro(gyro, func="reconstructedSignal")
    reconstruct = check_reconstruct(reconstruct, func="reconstructedSignal")
    if resample:
        acc = resample_frame(acc, RESAMPLE_TARGET_HZ)
    acc = reconstruct_az(reconstruct, acc, gyro)
    ts = acc["timestamp_ms"].to_numpy(dtype=float)
    fs = _estimate_fs_hz(ts)
    ax = acc["x"].to_numpy(dtype=float)
    ay = acc["y"].to_numpy(dtype=float)
    az = acc["z"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "timestamp_ms": acc["timestamp_ms"].to_numpy(),
        "a_vert": _vertical_accel(ax, ay, az, fs),
        "a_mag_g": _a_mag_minus_g(ax, ay, az, fs),
    })
    return RECONSTRUCTED_SIGNAL_SCHEMA.validate(
        out, func="reconstructedSignal", param="return", internal=True,
    )


def displaySeries(
    sig: pd.DataFrame | None,
    has_gyro: bool = False,
    reconstruct: str = "none",
) -> DisplaySeries:
    """Pick the vertical-acceleration trace to display, with its label.

    The UI shows the gyro-reconstructed vertical acceleration (``a_vert`` —
    the signed, world-frame a_z) whenever a reconstruction is actually
    *active*: a gyro stream is present **and** ``reconstruct != "none"``.
    Without a gyro (or with ``reconstruct == "none"``) there is nothing to
    reconstruct, so it falls back to the rotation-invariant ``|a| − g``
    residual the detector matches on. The plain fixed-gravity projection is
    intentionally never surfaced — the display is always either the
    reconstructed a_z or ``|a| − g``.

    Parameters
    ----------
    sig:
        A frame from :func:`reconstructedSignal` (columns ``a_vert``,
        ``a_mag_g``). ``None`` / empty is tolerated — no validation here,
        by design: the editor calls this on frames that may have failed to
        reconstruct.
    has_gyro:
        Whether the experiment actually has a gyroscope stream.
    reconstruct:
        The selected reconstruction method (``"none"`` or a filter name).

    Returns
    -------
    DisplaySeries
        A named tuple ``(values, label, reconstructed)`` — unpacks exactly
        like the historical 3-tuple. ``values`` is the chosen column as a
        float ndarray (empty when ``sig`` is empty); ``label`` is
        ``"a_z reconstructed"`` or ``"|a|-g"``; ``reconstructed`` says which
        branch was taken, so callers can drop ``|a| − g``-domain overlays
        (e.g. lobe amplitude markers) when the signed a_z is on screen.
    """
    reconstructed = bool(has_gyro) and reconstruct not in (None, "none")
    col = "a_vert" if reconstructed else "a_mag_g"
    label = AZ_LABEL_RECONSTRUCTED if reconstructed else AZ_LABEL_FALLBACK
    if sig is None or len(sig) == 0 or col not in getattr(sig, "columns", []):
        return DisplaySeries(np.empty(0, dtype=float), label, reconstructed)
    return DisplaySeries(sig[col].to_numpy(dtype=float), label, reconstructed)


def barometricAltitude(
    prs: pd.DataFrame,
    temperature_c: float | None = None,
) -> pd.DataFrame:
    """Whole-trace barometric altitude — the ground-truth reference signal.

    Parameters
    ----------
    prs:
        Pressure samples — columns ``timestamp_ms``, ``pressure`` (hPa).
        Validated on entry; an empty frame raises
        :class:`~pyramidElevatorDist.exceptions.EmptyInputError`.
    temperature_c:
        Optional surface temperature for the ISA inversion; ``None`` uses the
        standard 15 °C.

    Returns
    -------
    pandas.DataFrame
        Columns ``timestamp_ms``, ``altitude_m`` (metres above the ISA
        reference), validated against ``ALTITUDE_SCHEMA``.
    """
    prs = validate_prs(prs, func="barometricAltitude")
    out = pd.DataFrame({
        "timestamp_ms": prs["timestamp_ms"].to_numpy(),
        "altitude_m": pressure_to_altitude(
            prs["pressure"].to_numpy(dtype=float), temperature_c=temperature_c,
        ),
    })
    return ALTITUDE_SCHEMA.validate(
        out, func="barometricAltitude", param="return", internal=True,
    )
