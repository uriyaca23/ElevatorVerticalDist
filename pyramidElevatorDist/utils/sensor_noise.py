"""Accelerometer white-noise σ for the prediction noise models.

One generic figure serves every phone: a mid-range MEMS accelerometer's
datasheet noise density, converted to σ at the sampling rate as
σ = ND · √fs. A per-phone chip lookup used to sit here; on the labelled
corpus it changed no Δh or accept/reject decision and moved the CI
half-widths by at most 0.2 %, so it was dropped.
"""

from __future__ import annotations

import math

__all__ = ["ACCEL_NOISE_DENSITY_UG_SQRT_HZ", "accel_noise_sigma"]

#: Generic mid-range accelerometer noise density (µg/√Hz).
ACCEL_NOISE_DENSITY_UG_SQRT_HZ = 150.0

_UG_TO_M_S2 = 9.81e-6


def accel_noise_sigma(fs_hz: float = 50.0) -> float:
    """Accelerometer white-noise σ (m/s²) at sampling rate ``fs_hz``."""
    return float(ACCEL_NOISE_DENSITY_UG_SQRT_HZ * math.sqrt(fs_hz) * _UG_TO_M_S2)
