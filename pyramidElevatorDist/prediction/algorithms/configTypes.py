"""Pydantic config models for the prediction algorithm dispatcher.

Three algorithms are registered:
  * ``BAROMETER_HEIGHT_DIFF`` — ISA-inversion Δh from pressure.
  * ``ZUPT_ACCEL`` — Zero-Velocity Update double integration.
  * ``TRAPEZOID_ACCEL`` — shared-shape trapezoid pulse-pair matched-filter
    fit in the acceleration domain. Replaces the old 7-step S-curve
    velocity-domain NLS fitter — the new method is physically
    equivalent (the trapezoid is the jerk-limited acceleration profile
    with phases 1-3 collapsed to a single symmetric pulse), simpler
    (2 shape params + closed-form amplitude), and more accurate on
    our dataset.

Each algorithm has its own Pydantic config model. The models declare the
fields and their meaning but carry no default values: the values live in the
``hyperparameters.yaml`` next to each algorithm and are validated against
these models when the algorithm loads them. The top-level
``PREDICT_ALGORITHM_CONFIG`` selects one algorithm and (optionally)
overrides individual values for one run.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyramidElevatorDist.physics.reconstruct_az import RECONSTRUCT_CHOICES
from pyramidElevatorDist.utils.hyperparameters import read_hyperparameters


def _known_reconstruct(v: str) -> str:
    if v not in RECONSTRUCT_CHOICES:
        raise ValueError(
            f"unknown reconstruct method {v!r}; choose one of "
            f"{tuple(RECONSTRUCT_CHOICES)!r} (names are case-sensitive)"
        )
    return v


# Input preparation of the accelerometer algorithms (ZUPT, trapezoid):
#   reconstruct : accel+gyro orientation reconstruction applied to every
#                 window first — "none" or a key of
#                 pyramidElevatorDist.physics.reconstruct_az.RECONSTRUCTORS
#                 (Complementary, Mahony, Madgwick, Valenti, ESKF); needs a
#                 gyroscope to take effect.
#   resample_hz : resample every window onto a uniform grid at this rate
#                 first (gap-aware, time-correct), so data at any or variable
#                 sample rate meets the cadence the estimator is tuned for;
#                 null consumes the windows at their native rate.


class PredictAlgorithm(str, Enum):
    BAROMETER_HEIGHT_DIFF = "barometer_height_diff"
    ZUPT_ACCEL = "zupt_accel"
    TRAPEZOID_ACCEL = "trapezoid_accel"


class BarometerHeightDiffConfig(BaseModel):
    time_col: str
    pressure_col: str
    p0_hpa: float
    edge_avg_samples: int

    model_config = ConfigDict(extra="forbid")


class ZuptAccelConfig(BaseModel):
    # Sensor columns (in the DataFrame the caller hands us)
    time_col: str
    ax_col: str
    ay_col: str
    az_col: str

    # Motion-window detection
    lowpass_cutoff_hz: float
    active_threshold_m_s2: float
    active_smooth_window: int
    active_margin_sec: float

    # Gravity projection (pre/post stationary windows)
    grav_window_sec: float
    grav_stability_max: float
    grav_pre_post_angle_deg: float

    # Quality filter thresholds
    min_segment_samples: int
    min_displacement_m: float
    max_distance_m: float
    max_ride_drift_deg: float
    max_peak_m_s2: float
    min_active_fraction: float
    quality_score_reject: float

    # Conformal / CI
    # We calibrate at α=0.08 (→ nominal 92% coverage) rather than
    # α=0.10 so the blind-test coverage (on a smaller sample) has a
    # small buffer above the 90% target.
    alpha: float
    min_theoretical_sigma_m: float
    ci_absolute_floor_m: float
    ci_absolute_cap_m: float

    # Sampling rate assumed when the ride has too few samples to measure it
    default_fs_hz: float

    # Scalar acceleration signal fed to ZUPT integration.
    #   "a_vert"        : gravity-projected vertical acceleration (default).
    #   "a_mag_minus_g" : rotation-invariant ``|a| − |ĝ|`` magnitude residual,
    #                      preserves sign (take-off > 0, landing < 0) and is
    #                      robust to in-ride phone rotation.
    input_signal: str

    # Input preparation (see the note at the top of this module).
    reconstruct: str
    resample_hz: int | None

    model_config = ConfigDict(extra="forbid")

    _check_reconstruct = field_validator("reconstruct")(_known_reconstruct)


class TrapezoidAccelConfig(BaseModel):
    # Sensor columns
    time_col: str
    ax_col: str
    ay_col: str
    az_col: str

    # Preprocessing
    smooth_sec: float
    detrend_sec: float

    # Duration-adaptive W floor
    W_floor_min_sec: float
    W_floor_alpha: float

    # Velocity-anchored amplitude correction
    velocity_anchor_A: bool
    velocity_anchor_min_cruise_sec: float

    # Gravity reference (pre/post stationary windows)
    grav_window_sec: float
    grav_stability_max: float

    # Quality filter — core thresholds
    min_segment_samples: int
    min_distance_m: float
    max_distance_m: float
    min_active_fraction: float
    quality_score_reject: float

    # Quality filter — graded minimum joint R² (bin-dependent).
    # A short ride has inherently lower SNR, so we allow a lower R²
    # threshold there; long rides must fit well.
    min_r2_short: float   # applied when predicted |Δh| < 3 m
    min_r2_mid: float     # applied for 3 ≤ |Δh| < 6 m
    min_r2_long: float    # applied for |Δh| ≥ 6 m

    # Lobe-overlap inflation factor applied inside the σ calculator for
    # genuinely unphysical Δt_c < 2W configurations. In the physically
    # valid touching regime (Δt_c = 2W) the off-diagonal Fisher block
    # is zero and no inflation is applied — the joined-pulse fit
    # handles that case directly (see fields below).
    overlap_delta: float
    # Absolute hard floor on Δt_c. We no longer apply a W-relative
    # reject rule in the quality filter; the estimator's joined-pulse
    # branch handles the overlap regime.
    min_delta_tc_sec: float

    # --- Joined-pulse hybrid ---
    # Prefer the joined-pulse fit (Δt_c = 2W constrained) over the
    # unconstrained pair fit whenever either:
    #   1. joined_r2 > pair_r2 + joined_r2_advantage, OR
    #   2. pair Δt_c / 2W < pair_overlap_handoff AND joined R² is
    #      within joined_r2_advantage of the pair R².
    # These thresholds express Occam's razor (a tie in fit quality
    # favours the model with fewer free parameters) and respect the
    # physics of short rides (overlap regime naturally fits joined).
    joined_r2_advantage: float
    pair_overlap_handoff: float
    # ZUPT-fallback threshold. When both the pair and joined fits
    # have joint R² below this value the matched-filter framework is
    # judged unreliable and the estimator returns an inline ZUPT
    # displacement flagged as ``zupt_fallback_both_fits_failed``.
    zupt_fallback_r2: float

    # Quality filter — new outlier catchers (pull out Yitzchaki-style
    # 13-22 m MAE rides before they pollute the CI coverage pool).
    # - A_anchor_ratio: A_used / A_fit; should be close to 1.
    # - out_of_lobe_residual_frac: ratio of residual-energy *density*
    #   outside the two lobe support windows to the density inside.
    #   A healthy fit has uniform residuals (ratio ≈ 1); a
    #   mid-ride disturbance pushes the ratio >> 1.
    # - cruise_v_cv: coefficient of variation of ZUPT-integrated
    #   velocity across the cruise window; > 0.6 means the cabin is
    #   not really at steady cruise.
    # - pre_post_angle_deg: promoted from score-only to hard reject.
    max_A_anchor_ratio: float
    min_A_anchor_ratio: float
    # Density-ratio threshold: >4x means outside-lobe residuals are
    # dramatically noisier than inside-lobe residuals — a clear
    # sign of a mid-ride disturbance.
    max_out_of_lobe_frac: float
    max_cruise_v_cv: float
    max_pre_post_angle_deg: float

    # Theoretical-σ knobs.
    # The new σ is a pure delta-method propagation on
    # Δh = s·A·W(1+f)·Δt_c with two physics-grounded modifiers:
    #   1. effective sensor noise is scaled by 1/max(R², r2_epsilon) —
    #      the Wald post-regression form that widens the CI for
    #      poor-fit segments in every parameter simultaneously;
    #   2. σ_Δt_c² is inflated by the off-diagonal-Fisher factor
    #      (2W / (Δt_c - 2W))² in the soft overlap regime
    #      (Δt_c < 4W), to capture the loss of identifiability as
    #      the lobes approach each other.
    # The old ``drift_scale`` and ``relative_sigma_factor`` knobs have
    # been removed — the drift term was inherited from ZUPT (cumulative
    # double-integration drift, which doesn't apply to a matched-filter
    # closed-form), and the relative term double-counted the |Δh|
    # scaling already present through ∂Δh/∂A · Δt_c.
    r2_epsilon: float
    min_theoretical_sigma_m: float

    # CI floor + cap (absolute meters, applied after conformal multiplier).
    ci_absolute_floor_m: float
    ci_absolute_cap_m: float

    # Conformal
    alpha: float   # 90% target CI (1 - alpha)
    # Group-conditional (Mondrian) CI: when on, the conformal multiplier is
    # fit *per bin* of the predicted ride magnitude |Δh| (≈ ride duration,
    # corr≈0.96) instead of a single global scalar. This flattens coverage to
    # the target in every distance/duration bin — shrinking the CI where the
    # global multiplier over-covers (short rides) and widening it where it
    # under-covers (long rides) — at the tightest width consistent with the
    # per-bin target. Bins with < ci_bin_min_count calibration samples fall
    # back to the global multiplier. Edges are the |Δh| bins (m).
    conditional_ci: bool
    ci_distance_bins_m: list[float]
    ci_bin_min_count: int

    # Sampling rate assumed when the ride has too few samples to measure it
    default_fs_hz: float

    # Scalar acceleration signal the trapezoid matched filter scores against.
    #   "a_vert"        : gravity-projected vertical acceleration (default).
    #   "a_mag_minus_g" : rotation-invariant ``|a| − |ĝ|`` magnitude residual,
    #                      preserves sign (take-off > 0, landing < 0) and is
    #                      robust to in-ride phone rotation. See
    #                      ``docs/latex/algorithm_report.tex``.
    input_signal: str

    # Input preparation (see the note at the top of this module).
    reconstruct: str
    resample_hz: int | None

    model_config = ConfigDict(extra="forbid")

    _check_reconstruct = field_validator("reconstruct")(_known_reconstruct)


class PREDICT_ALGORITHM_CONFIG(BaseModel):
    """Selects one registered algorithm for a run; build it with
    :meth:`~.factory.PredictionAlgorithmFactory.from_config`.

    The algorithm's hyperparameters — including how it prepares its input
    (``reconstruct``, ``resample_hz``) — come from the
    ``hyperparameters.yaml`` in its own folder (see :attr:`config_path`);
    ``overrides`` replaces individual values for this run only.
    """

    algorithm: PredictAlgorithm = PredictAlgorithm.BAROMETER_HEIGHT_DIFF
    overrides: dict[str, Any] = Field(default_factory=dict)

    @property
    def config_path(self) -> Path:
        """The selected algorithm's ``hyperparameters.yaml``."""
        from .factory import PredictionAlgorithmFactory
        return PredictionAlgorithmFactory.get(self.algorithm).HYPERPARAMETERS_PATH

    def load_params(self) -> dict[str, Any]:
        """The YAML values with ``overrides`` applied, as a plain dict."""
        params = read_hyperparameters(self.config_path)
        params.update(self.overrides)
        return params
