"""Run a prediction algorithm over a list of ``SegmentRecord``s and collect
:class:`PredictionOutput` + :class:`CalibrationSample` entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from pyramidElevatorDist.prediction.algorithms import (
    CalibrationSample,
    PredictionAlgorithm,
)
from pyramidElevatorDist.prediction.algorithms.base import window_output
from pyramidElevatorDist.types import PredictionOutput
from .dataset import SegmentRecord


@dataclass
class RecordPrediction:
    """One (record, prediction) pair + the per-row metrics we want to
    sort and filter on later.
    """
    record: SegmentRecord
    output: PredictionOutput

    @property
    def abs_error(self) -> float:
        return abs(self.output.height_m - self.record.true_dh)

    @property
    def covered(self) -> bool:
        return self.abs_error <= self.output.ci_m


def run_predictions(
    algorithm: PredictionAlgorithm,
    records: Iterable[SegmentRecord],
    verbose: bool = False,
) -> list[RecordPrediction]:
    preds: list[RecordPrediction] = []
    for i, rec in enumerate(records):
        try:
            out = algorithm.predictWindow(
                rec.acc,
                pre=rec.pre_acc,
                post=rec.post_acc,
                gyro=rec.gyr,
                pre_gyro=rec.pre_gyr,
                post_gyro=rec.post_gyr,
            )
        except Exception as e:
            out = window_output(
                height_m=0.0, ci_m=float("inf"), sigma_m=float("inf"),
                accepted=False, score=10.0,
                reject_reason=f"exception_{type(e).__name__}",
                graph_data={"error": str(e)},
            )
        preds.append(RecordPrediction(record=rec, output=out))
        if verbose and (i + 1) % 50 == 0:
            print(f"    predicted {i + 1}/{len(list(records)) if hasattr(records, '__len__') else '?'}")
    return preds


def collect_predictions(preds: list[RecordPrediction]) -> pd.DataFrame:
    """Flatten a list of ``RecordPrediction`` into a tidy DataFrame.

    The DataFrame is *the* shape we hand to the metric functions and
    the plot functions. One row per segment.
    """
    rows = []
    for rp in preds:
        rec = rp.record; out = rp.output
        rows.append({
            "exp_name": rec.exp_name,
            "experimenter": rec.experimenter,
            "phone": rec.phone,
            "location": rec.location,
            "seg_idx": rec.seg_idx,
            "ride_type": rec.ride_type,
            "start_ms": rec.start_ms, "end_ms": rec.end_ms,
            "duration_sec": rec.duration_sec,
            "true_dh": rec.true_dh,
            "signal_clear": rec.signal_clear,
            "experiment_type": rec.experiment_type,
            "pred_dh": out.height_m,
            "ci_half_width": out.ci_m,
            "theoretical_sigma": out.sigma_m,
            "accepted": out.accepted,
            "quality_score": out.score,
            "reject_reason": out.reject_reason,
            "mode": out.additional_graph_data.get("mode", ""),
            "pair_r2": out.additional_graph_data.get("pair_r2"),
            "joined_r2": out.additional_graph_data.get("joined_r2"),
            "abs_error": abs(out.height_m - rec.true_dh),
            "covered": abs(out.height_m - rec.true_dh) <= out.ci_m,
        })
    return pd.DataFrame(rows)


def to_calibration_samples(preds: list[RecordPrediction]) -> list[CalibrationSample]:
    return [
        CalibrationSample(
            predicted_dh=rp.output.height_m,
            true_dh=rp.record.true_dh,
            theoretical_sigma=rp.output.sigma_m,
            accepted=rp.output.accepted,
            quality_score=rp.output.score,
            signal_clear=rp.record.signal_clear,
            exp_name=rp.record.exp_name,
            segment_idx=rp.record.seg_idx,
            duration_sec=rp.record.duration_sec,
        )
        for rp in preds
    ]
