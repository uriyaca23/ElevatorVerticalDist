"""The interface every Δh prediction algorithm implements.

A :class:`PredictionAlgorithm` is registered with
:class:`~.factory.PredictionAlgorithmFactory`, which builds it from a
``PREDICT_ALGORITHM_CONFIG``, and offers two entry points:

* :meth:`~PredictionAlgorithm.predictSegment` — the typed one. It takes a
  :class:`~pyramidElevatorDist.types.PredictionInput` (the raw session
  streams plus the ride interval), runs
  :meth:`~PredictionAlgorithm.verifyInput` first, cuts the windows it needs,
  and returns a :class:`~pyramidElevatorDist.types.PredictionOutput`. A
  failure inside the algorithm comes back as a rejected output, so a batch
  over many rides never stops on one bad ride.
* :meth:`~PredictionAlgorithm.predictWindow` — the research one. It takes an
  already-cut ride window (plus optional stationary ``pre`` / ``post``
  windows, never ride samples) and returns the raw estimate. The evaluation
  harnesses build the algorithm with
  :meth:`~.factory.PredictionAlgorithmFactory.from_config` and call it with
  their own ground-truth windows.

Each algorithm loads its hyperparameters from the ``hyperparameters.yaml``
next to its code, validated against its ``CONFIG_MODEL``. That includes how
an accelerometer algorithm prepares its raw windows: ``resample_hz`` and the
orientation ``reconstruct`` method.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

import pandas as pd
from pydantic import BaseModel

from pyramidElevatorDist._validation import (
    coerce_prediction_input,
    require_sensor,
    validate_acc,
    validate_gyro,
)
from pyramidElevatorDist.physics.reconstruct_az import reconstruct_az
from pyramidElevatorDist.types.common import Direction
from pyramidElevatorDist.types.prediction import PredictionInput, PredictionOutput
from pyramidElevatorDist.utils.hyperparameters import load_hyperparameters
from pyramidElevatorDist.utils.resampling import resample_frame
from pyramidElevatorDist.utils.windows import slice_window, stationary_windows

__all__ = [
    "CalibrationSample",
    "PredictionAlgorithm",
    "STATIONARY_WINDOW_S",
    "direction_of",
    "rejected_output",
    "window_output",
]

#: Length of the stationary windows cut before / after a ride for gravity
#: calibration by :meth:`PredictionAlgorithm.predictSegment`.
STATIONARY_WINDOW_S = 5.0


@dataclass
class CalibrationSample:
    """One (prediction, truth) pair used to fit the conformal multiplier."""
    predicted_dh: float
    true_dh: float
    theoretical_sigma: float
    accepted: bool
    quality_score: float
    signal_clear: bool
    exp_name: str = ""
    segment_idx: int = -1
    duration_sec: float = 0.0  # ride duration, for time-scaled conformal CI

    @property
    def abs_error(self) -> float:
        return abs(self.predicted_dh - self.true_dh)


@dataclass
class _RideWindows:
    """The accelerometer (and matching gyroscope) cuts around one ride."""
    ride: pd.DataFrame
    pre: Optional[pd.DataFrame]
    post: Optional[pd.DataFrame]
    ride_gyro: Optional[pd.DataFrame] = None
    pre_gyro: Optional[pd.DataFrame] = None
    post_gyro: Optional[pd.DataFrame] = None


def direction_of(height_m: float) -> Direction:
    """The ride direction a signed Δh implies (``>= 0`` is up)."""
    return "up" if height_m >= 0 else "down"


def window_output(height_m: float, ci_m: float, sigma_m: float,
                  accepted: bool, score: float, reject_reason: str = "",
                  graph_data: dict[str, Any] | None = None) -> PredictionOutput:
    """A :meth:`PredictionAlgorithm.predictWindow` result: ``direction`` is
    the sign of the raw estimate."""
    return PredictionOutput(
        direction=direction_of(height_m), height_m=height_m, ci_m=ci_m,
        score=score, accepted=accepted, reject_reason=reject_reason,
        sigma_m=sigma_m, additional_graph_data=graph_data or {},
    )


def rejected_output(direction: Direction, reason: str) -> PredictionOutput:
    """The output for a ride no estimate could be made for: every number is
    NaN, ``accepted`` is False and ``reject_reason`` says why."""
    nan = float("nan")
    return PredictionOutput(
        direction=direction, height_m=nan, ci_m=nan, score=nan,
        accepted=False, reject_reason=reason, sigma_m=nan,
    )


class PredictionAlgorithm(ABC):
    """Base class of every registered Δh algorithm.

    Subclasses set :attr:`HYPERPARAMETERS_PATH` and :attr:`CONFIG_MODEL`,
    register themselves with ``@PredictionAlgorithmFactory.register(...)``
    (which sets :attr:`name`), and implement :meth:`verifyInput`,
    :meth:`_predict_segment` and :meth:`predictWindow`.

    Parameters
    ----------
    config:
        Ready hyperparameters; ``None`` loads ``HYPERPARAMETERS_PATH``.
    overrides:
        Values replacing individual YAML entries (ignored with ``config``).
    """

    #: Registry name, set by the factory's ``register`` decorator.
    name: ClassVar[str] = ""
    #: The algorithm's ``hyperparameters.yaml``.
    HYPERPARAMETERS_PATH: ClassVar[Path]
    #: The pydantic model the YAML is validated against.
    CONFIG_MODEL: ClassVar[type[BaseModel]]

    def __init__(self, config: BaseModel | None = None, *,
                 overrides: Mapping[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_hyperparameters(
            self.HYPERPARAMETERS_PATH, self.CONFIG_MODEL, overrides,
        )

    # ------------------------------------------------------------------
    # The interface
    # ------------------------------------------------------------------
    def predictSegment(self, data: PredictionInput | Mapping[str, Any]
                       ) -> PredictionOutput:
        """Predict the signed Δh of one ride.

        Parameters
        ----------
        data:
            A :class:`PredictionInput` or a mapping of its fields: the raw
            session streams (``accelerometer``, optional ``gyroscope`` /
            ``barometer``), the ride's ``start_time`` / ``end_time`` (seconds
            from the first accelerometer sample, as the segmentor returns
            them), its ``direction`` and an optional manual trapezoid
            ``parameters`` override (``W``, ``f``, ``abs_A``), which only the
            trapezoid algorithm consumes.

        Returns
        -------
        PredictionOutput
            For the accelerometer algorithms ``direction`` is the ride's
            declared direction and ``height_m`` carries its sign; the
            barometer reports the measured sign. A CI that could not be
            computed is NaN. Missing or malformed input raises; a failure
            inside the algorithm is returned as ``accepted=False`` with
            ``reject_reason="<Error>: <message>"``.
        """
        func = f"{type(self).__name__}.predictSegment"
        data = coerce_prediction_input(data, func=func)
        self.verifyInput(data, func=func)
        try:
            return self._predict_segment(data)
        except Exception as exc:  # noqa: BLE001 — reported as a rejected ride
            return rejected_output(data.direction,
                                   f"{type(exc).__name__}: {exc}")

    @abstractmethod
    def verifyInput(self, data: PredictionInput, *,
                    func: str = "verifyInput") -> None:
        """Raise unless every stream this algorithm needs is present and
        valid. ``func`` names the entry point in error messages."""

    @abstractmethod
    def _predict_segment(self, data: PredictionInput) -> PredictionOutput:
        """:meth:`predictSegment` on verified input."""

    @abstractmethod
    def predictWindow(
        self,
        ride: pd.DataFrame,
        *,
        pre: Optional[pd.DataFrame] = None,
        post: Optional[pd.DataFrame] = None,
        gyro: Optional[pd.DataFrame] = None,
        pre_gyro: Optional[pd.DataFrame] = None,
        post_gyro: Optional[pd.DataFrame] = None,
        parameters: Mapping[str, Any] | BaseModel | None = None,
    ) -> PredictionOutput:
        """Δh on an already-cut ride window.

        ``pre`` / ``post`` are stationary windows around the ride (used for
        gravity calibration), ``gyro`` / ``pre_gyro`` / ``post_gyro`` the
        matching gyroscope cuts, ``parameters`` an optional manual trapezoid
        shape. ``direction`` of the result is the sign of the raw estimate.
        """

    # ------------------------------------------------------------------
    # Conformal calibration (no-ops unless an algorithm overrides them)
    # ------------------------------------------------------------------
    def calibrate(self, samples: list[CalibrationSample]) -> dict:
        return {"note": f"{self.name}_does_not_require_calibration"}

    def save_calibration(self, path: Path | str | None = None) -> None:
        return None

    def load_calibration(self, path: Path | str | None = None) -> None:
        return None

    # ------------------------------------------------------------------
    # Helpers shared by the implementations
    # ------------------------------------------------------------------
    def _prepare_windows(
        self, ride: pd.DataFrame, pre: Optional[pd.DataFrame],
        post: Optional[pd.DataFrame], gyro: Optional[pd.DataFrame],
        pre_gyro: Optional[pd.DataFrame], post_gyro: Optional[pd.DataFrame],
    ) -> tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Resample (``resample_hz``), then reconstruct the orientation
        (``reconstruct``) of the ride and its stationary windows — each
        window independently, as the YAML says."""
        hz = self.config.resample_hz
        if hz:
            ride = resample_frame(ride, hz)
            pre = resample_frame(pre, hz)
            post = resample_frame(post, hz)
        r = self.config.reconstruct
        ride = reconstruct_az(r, ride, gyro)
        if pre is not None:
            pre = reconstruct_az(r, pre, pre_gyro)
        if post is not None:
            post = reconstruct_az(r, post, post_gyro)
        return ride, pre, post

    def _verify_accelerometer_input(self, data: PredictionInput, *,
                                    func: str) -> None:
        """The accelerometer is required; a gyroscope, when given, must be
        valid (an empty one means "no gyroscope")."""
        require_sensor(data.accelerometer, field="accelerometer", func=func,
                       needed_by=f"the {self.name} algorithm")
        validate_acc(data.accelerometer, func=func)
        validate_gyro(data.gyroscope, func=func)

    def _predict_accelerometer_segment(self, data: PredictionInput
                                       ) -> PredictionOutput:
        """The typed path of the accelerometer algorithms.

        Cuts the ride and its stationary windows, runs :meth:`predictWindow`,
        then reports the result on the ride's declared ``direction``: the
        detector decides the direction, the estimator the magnitude. A CI or
        σ that could not be computed is NaN rather than inf.
        """
        w = self._accelerometer_windows(data)
        if w.ride.empty:
            return rejected_output(data.direction, "empty_slice")
        out = self.predictWindow(
            w.ride, pre=w.pre, post=w.post,
            gyro=w.ride_gyro, pre_gyro=w.pre_gyro, post_gyro=w.post_gyro,
            parameters=data.parameters,
        )
        magnitude = abs(out.height_m)
        return out.model_copy(update={
            "direction": data.direction,
            "height_m": magnitude if data.direction == "up" else -magnitude,
            "ci_m": self._finite_or_nan(out.ci_m),
            "sigma_m": self._finite_or_nan(out.sigma_m),
        })

    @staticmethod
    def _accelerometer_windows(data: PredictionInput) -> _RideWindows:
        """Cut the ride and its stationary windows from the session streams.

        Times are relative to the first accelerometer sample.
        """
        acc = data.accelerometer
        t0_ms = float(acc["timestamp_ms"].iloc[0])
        lo, hi = float(data.start_time), float(data.end_time)
        ride = slice_window(acc, t0_ms, lo, hi)
        pre, post = stationary_windows(acc, t0_ms, lo, hi, STATIONARY_WINDOW_S)
        out = _RideWindows(ride=ride, pre=pre, post=post)
        gyro = data.gyroscope
        if gyro is not None and len(gyro):
            out.ride_gyro = slice_window(gyro, t0_ms, lo, hi)
            out.pre_gyro, out.post_gyro = stationary_windows(
                gyro, t0_ms, lo, hi, STATIONARY_WINDOW_S,
            )
        return out

    @staticmethod
    def _finite_or_nan(x: float) -> float:
        return float(x) if math.isfinite(x) else float("nan")
