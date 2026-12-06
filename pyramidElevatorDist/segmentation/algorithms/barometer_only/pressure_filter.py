"""The barometric pressure filter as a registered segmentation algorithm.

It takes the raw barometer, converts it to ISA altitude, and thresholds the
smoothed vertical velocity (:class:`.height_segmentation.HeightSegmenter`).
Mostly a ground-truth source on phones that have a barometer.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pyramidElevatorDist._validation import require_sensor
from pyramidElevatorDist.physics.barometric import pressure_to_altitude
from pyramidElevatorDist.types.segmentation import SegmentorInput, SegmentorOutput

from ..base import SegmentationAlgorithm
from ..configTypes import PressureFilterConfig, SegmentAlgorithm
from ..factory import SegmentationAlgorithmFactory
from .height_segmentation import HeightSegmenter

__all__ = ["PressureFilterSegmenter"]


@SegmentationAlgorithmFactory.register(SegmentAlgorithm.PRESSURE_FILTER)
class PressureFilterSegmenter(SegmentationAlgorithm):
    """Rides are runs where the barometric altitude moves fast and far.

    Its rides carry no ``trapezoid_parameters`` or graph data, and it cannot
    fit a hand-marked interval.
    """

    HYPERPARAMETERS_PATH = Path(__file__).with_name("hyperparameters.yaml")
    CONFIG_MODEL = PressureFilterConfig

    def verifyInput(self, data: SegmentorInput, *,
                    func: str = "PressureFilterSegmenter.verifyInput") -> None:
        """Needs ``barometer``; an ``accelerometer``, when given, sets the
        session clock."""
        require_sensor(data.barometer, field="barometer", func=func,
                       needed_by=f"the {self.name} segmentor")

    def _detect(self, data: pd.DataFrame, *,
                gyro: pd.DataFrame | None) -> pd.DataFrame:
        """``data`` is an altitude series: columns ``time_col`` (seconds)
        and ``height_col`` (metres), named as the YAML says."""
        return HeightSegmenter(self.config).segment(data)

    def _find_segments(self, data: SegmentorInput, *,
                       include_graph_data: bool) -> list[SegmentorOutput]:
        prs = data.barometer
        origin = data.accelerometer if data.accelerometer is not None else prs
        t0_ms = float(origin["timestamp_ms"].iloc[0])
        altitude = pd.DataFrame({
            self.config.time_col:
                (prs["timestamp_ms"].to_numpy(dtype=float) - t0_ms) / 1000.0,
            self.config.height_col:
                pressure_to_altitude(prs["pressure"].to_numpy(dtype=float)),
        })
        table = self.detect(altitude)
        # The filter is deterministic: every CI is zero-width.
        return [
            SegmentorOutput(start_time=float(row.start_ci[0]),
                            end_time=float(row.end_ci[0]),
                            direction=row.type)
            for row in table.itertuples(index=False)
        ]
