"""Pydantic config models for the segmentation algorithms.

Each algorithm has its own model. The models declare the fields and their
meaning but carry no default values: the values live in the
``hyperparameters.yaml`` in each algorithm's own folder and are validated
against these models when the algorithm is built. ``SEGMENT_ALGORITHM_CONFIG``
selects one algorithm and (optionally) overrides individual values for one
run; build it with
:meth:`~.factory.SegmentationAlgorithmFactory.from_config`.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyramidElevatorDist.physics.reconstruct_az import RECONSTRUCT_CHOICES
from pyramidElevatorDist.utils.hyperparameters import (
    load_hyperparameters,
    read_hyperparameters,
)


class SegmentAlgorithm(str, Enum):
    PRESSURE_FILTER = "pressure_filter"
    ACC_TEMPLATE_MATCH = "acc_template_match"


class PressureFilterConfig(BaseModel):
    velocity_threshold: float
    smooth_window_sec: float
    height_lowpass_sec: float
    min_duration_sec: float
    min_height_diff_m: float
    merge_gap_sec: float
    pad_sec: float
    time_col: str
    height_col: str

    model_config = ConfigDict(extra="forbid")


class TemplateMatchConfig(BaseModel):
    """Hyperparameters for the trapezoid-pulse-pair grid detector.

    Every field but ``reconstruct`` / ``resample_hz`` mirrors one field of
    ``pyramidElevatorDist.segmentation.algorithms.accelerometer_only.template_match.check_grid_across_signal.detect.DetectConfig``;
    this model is the Pydantic-validated face of that dataclass, so
    ``hyperparameters.yaml`` / ``SEGMENT_ALGORITHM_CONFIG.overrides`` work the
    same as for every other algorithm. ``reconstruct`` and ``resample_hz``
    say how the raw accelerometer is prepared before the detector sees it.
    """
    # Peak-pick / same-sample NMS (detect stages 3–4). Values from the
    # iter_07 tuning round (2026-04).
    r2_peak_thresh: float
    min_peak_abs_a: float
    nms_radius_s: float
    same_sign_min_gap_s: float

    # Pair filter (stages 5–6)
    min_ride_s: float
    max_ride_s: float
    joint_r2_thresh: float
    min_pair_abs_a: float
    heatmap_energy_thresh: float
    # Quiet-middle filter added in iter_04. Reject pairs whose inter-lobe
    # plateau RMS exceeds ``quiet_middle_ratio × pair_A_abs``. Set ≥ 1.0
    # to disable.
    quiet_middle_ratio: float

    # Segment padding for downstream integrators (ZUPT / trapezoid_accel).
    # Emitted ride interval is ``[t_c1 - W - ε, t_c2 + W + ε]``.
    # Optimum chosen by predictor-MAE sweep (see
    # ``improvement_iterations/_sweep_epsilon.py``). Set to 0.0 for the
    # zero-padded behaviour.
    segment_pad_eps_s: float

    # (W, f) trapezoid-template grid. ``w_min_s`` was lowered from 0.4 to
    # 0.3 in the iter_15 tuning round after diagnostics showed many
    # missed rides had ``pair_W`` pinned at the floor.
    w_min_s: float
    w_max_s: float
    n_w: int
    f_min: float
    f_max: float
    n_f: int

    # iter_13: prepend an explicit f=0 (pure-triangle) row to the (W, f)
    # grid built by ``DetectConfig.grid_f()``. One-floor / joined-pulse
    # rides have no cruise phase, so each lobe collapses to a triangle;
    # the per-pair argmax in ``joint_pair_score`` picks trapezoid vs.
    # triangle on a pair-by-pair basis with no separate branch needed.
    include_triangle_row: bool

    # Scalar acceleration signal the matched filter scores against.
    # ``"a_vert"``: signed projection onto the estimated gravity vector
    # (orientation-aware but vulnerable to in-ride phone rotation that
    # invalidates the frozen ``ĝ``; what the research evaluators use).
    # ``"a_mag_minus_g"``: rotation-invariant ``|a| − |ĝ|`` magnitude
    # residual; robust to phone tilt mid-ride, but picks up horizontal user
    # motion. See ``docs/latex/algorithm_report.tex`` for the trade-off.
    input_signal: str

    # Input preparation, applied to the raw accelerometer before detection.
    # ``reconstruct``: accel+gyro orientation reconstruction — ``"none"`` or
    # a key of ``pyramidElevatorDist.physics.reconstruct_az.RECONSTRUCTORS``
    # (Complementary, Mahony, Madgwick, Valenti, ESKF); needs a gyroscope
    # stream to take effect. ``resample_hz``: resample the trace onto a
    # uniform grid at this rate first (gap-aware, time-correct), so data at
    # any or variable sample rate meets the cadence the detector is tuned
    # for; ``null`` consumes the trace at its native rate.
    reconstruct: str
    resample_hz: int | None

    model_config = ConfigDict(extra="forbid")

    @field_validator("reconstruct")
    @classmethod
    def _known_reconstruct(cls, v: str) -> str:
        if v not in RECONSTRUCT_CHOICES:
            raise ValueError(
                f"unknown reconstruct method {v!r}; choose one of "
                f"{tuple(RECONSTRUCT_CHOICES)!r} (names are case-sensitive)"
            )
        return v


class SEGMENT_ALGORITHM_CONFIG(BaseModel):
    """Selects one registered segmentation algorithm for a run; build it
    with :meth:`~.factory.SegmentationAlgorithmFactory.from_config`.

    The algorithm's hyperparameters come from the ``hyperparameters.yaml``
    in its own folder (see :attr:`config_path`); ``overrides`` replaces
    individual values for this run only.
    """

    algorithm: SegmentAlgorithm = SegmentAlgorithm.PRESSURE_FILTER
    overrides: dict[str, Any] = Field(default_factory=dict)

    @property
    def config_path(self) -> Path:
        """The selected algorithm's ``hyperparameters.yaml``."""
        from .factory import SegmentationAlgorithmFactory
        return SegmentationAlgorithmFactory.get(self.algorithm).HYPERPARAMETERS_PATH

    def load_params(self) -> dict[str, Any]:
        """The YAML values with ``overrides`` applied, as a plain dict."""
        params = read_hyperparameters(self.config_path)
        params.update(self.overrides)
        return params

    def load_hyperparameters(self) -> PressureFilterConfig | TemplateMatchConfig:
        """The same values, validated into the algorithm's typed model."""
        from .factory import SegmentationAlgorithmFactory
        model = SegmentationAlgorithmFactory.get(self.algorithm).CONFIG_MODEL
        return load_hyperparameters(self.config_path, model, self.overrides)
