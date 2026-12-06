"""Cut time windows out of timestamped sensor frames.

Times are seconds relative to a caller-chosen origin ``t0_ms`` (Unix-epoch
ms), the convention of the public API. Works on any frame with a
``timestamp_ms`` column.
"""
from __future__ import annotations

import pandas as pd

__all__ = ["slice_window", "stationary_windows"]


def slice_window(frame: pd.DataFrame, t0_ms: float,
                 t_lo: float, t_hi: float) -> pd.DataFrame:
    """Rows with ``t0_ms + t_lo·1000 <= timestamp_ms <= t0_ms + t_hi·1000``.

    Inclusive on both ends, matching the segmenter, so a sample landing
    exactly on a boundary is kept rather than dropped on uneven sampling.
    """
    ts = frame["timestamp_ms"].astype(float).to_numpy()
    lo_ms = t0_ms + t_lo * 1000.0
    hi_ms = t0_ms + t_hi * 1000.0
    mask = (ts >= lo_ms) & (ts <= hi_ms)
    return frame.loc[mask].reset_index(drop=True)


def stationary_windows(
    frame: pd.DataFrame, t0_ms: float, t_lo: float, t_hi: float,
    window_s: float,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The ``window_s`` seconds just before ``t_lo`` and just after ``t_hi``.

    These are the stationary windows the accelerometer algorithms calibrate
    gravity on. Either is ``None`` when it holds no samples.
    """
    pre = slice_window(frame, t0_ms, t_lo - window_s, t_lo)
    post = slice_window(frame, t0_ms, t_hi, t_hi + window_s)
    return (None if pre.empty else pre), (None if post.empty else post)
