"""Predict the height difference of a segment from barometric pressure.

Converts each pressure sample to altitude via the ISA inversion in
``pyramidElevatorDist/physics/barometric.py`` and returns
``altitude_end - altitude_start``. A configurable edge-averaging window
smooths the first/last samples to damp barometer noise. This is the
ground-truth reference; it does not model quality or a CI, so its output is
always accepted with an infinite CI (NaN on the typed path).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from pyramidElevatorDist._validation import require_sensor, validate_acc, validate_prs
from pyramidElevatorDist.physics.barometric import pressure_to_altitude
from pyramidElevatorDist.types.prediction import PredictionInput, PredictionOutput
from pyramidElevatorDist.utils.windows import slice_window

from ..base import (
    CalibrationSample,
    PredictionAlgorithm,
    direction_of,
    rejected_output,
)
from ..configTypes import BarometerHeightDiffConfig, PredictAlgorithm
from ..factory import PredictionAlgorithmFactory


def predict_height_difference_from_barometer(
    data: pd.DataFrame,
    config: BarometerHeightDiffConfig,
) -> float:
    pressure = np.asarray(data[config.pressure_col].to_numpy(), dtype=float)
    if pressure.size < 2:
        return 0.0

    altitude = pressure_to_altitude(pressure, p0_hpa=config.p0_hpa)
    k = max(1, min(int(config.edge_avg_samples), pressure.size // 2))
    start_alt = float(np.mean(altitude[:k]))
    end_alt = float(np.mean(altitude[-k:]))
    return end_alt - start_alt


@PredictionAlgorithmFactory.register(PredictAlgorithm.BAROMETER_HEIGHT_DIFF)
class BarometerHeightDiffEstimator(PredictionAlgorithm):
    """Δh = ISA altitude at the end of the ride − at its start."""

    HYPERPARAMETERS_PATH = Path(__file__).with_name("hyperparameters.yaml")
    CONFIG_MODEL = BarometerHeightDiffConfig

    def verifyInput(self, data: PredictionInput, *,
                    func: str = "BarometerHeightDiffEstimator.verifyInput"
                    ) -> None:
        require_sensor(data.barometer, field="barometer", func=func,
                       needed_by=f"the {self.name} algorithm")
        # Empty is allowed: it yields the documented "no_pressure" rejection.
        validate_prs(data.barometer, func=func, allow_empty=True)
        if data.accelerometer is not None:
            validate_acc(data.accelerometer, func=func)

    def _predict_segment(self, data: PredictionInput) -> PredictionOutput:
        """Barometer Δh over the ride; keeps the *measured* sign, so
        ``direction`` reports what the pressure says, not the label."""
        prs = data.barometer
        origin = data.accelerometer if data.accelerometer is not None else prs
        if prs.empty or origin.empty:
            return rejected_output(data.direction, "no_pressure")
        t0_ms = float(origin["timestamp_ms"].iloc[0])
        ride = slice_window(prs, t0_ms, data.start_time, data.end_time)
        if len(ride) < 2:
            return rejected_output(data.direction, "no_pressure")
        out = self.predictWindow(ride)
        return out.model_copy(update={
            "ci_m": self._finite_or_nan(out.ci_m),
            "sigma_m": self._finite_or_nan(out.sigma_m),
        })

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
        """``ride`` is the pressure samples of the ride; the stationary
        windows, gyroscope and ``parameters`` are not used."""
        dh = float(predict_height_difference_from_barometer(ride, self.config))
        return PredictionOutput(
            direction=direction_of(dh), height_m=dh, ci_m=math.inf,
            score=0.0, accepted=True, reject_reason="", sigma_m=math.inf,
            additional_graph_data={"method": "barometer"},
        )

    def calibrate(self, samples: list[CalibrationSample]) -> dict:
        return {"note": "barometer_does_not_require_calibration"}
