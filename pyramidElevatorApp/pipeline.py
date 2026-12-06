"""End-to-end run on one experiment: fetch → segment → predict every ride → print.

Edit the parameters below, then run::

    python -m pyramidElevatorApp.pipeline

The sensors come from :mod:`pyramidElevatorApp.data.dbFetching.dbFetchingExperiment` (the local
copy, else Supabase / Firebase); the work is
:func:`pyramidElevatorDist.analyzeSession`. This script only fetches the
experiment and prints the result.
"""
import math

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import getSensors
from pyramidElevatorDist import (
    PREDICT_ALGORITHM_CONFIG,
    SEGMENT_ALGORITHM_CONFIG,
    DataNotFoundError,
    PredictAlgorithm,
    PredictionAlgorithmFactory,
    SegmentAlgorithm,
    SegmentationAlgorithmFactory,
    analyzeSession,
)

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
EXPERIMENT_ID = 8   # the Supabase session id (RoyTurgeman_Haari3_SamsungGalaxyZFlip6_10-4-2026)
START_TIME = None   # Unix-epoch ms; None = from the start of the experiment
END_TIME = None     # Unix-epoch ms; None = to the end of the experiment
SEGMENTATION = SEGMENT_ALGORITHM_CONFIG(algorithm=SegmentAlgorithm.ACC_TEMPLATE_MATCH)
PREDICTION = PREDICT_ALGORITHM_CONFIG(algorithm=PredictAlgorithm.TRAPEZOID_ACCEL)


def _window(frame, startMs, endMs):
    """The rows of ``frame`` in ``[startMs, endMs]`` (``None`` = open);
    ``None`` when there are none."""
    if frame is None:
        return None
    t = frame["timestamp_ms"]
    lo = -math.inf if startMs is None else startMs
    hi = math.inf if endMs is None else endMs
    kept = frame[(t >= lo) & (t <= hi)].reset_index(drop=True)
    return kept if len(kept) else None


if __name__ == "__main__":
    # 1. Fetch the experiment's raw sensor streams.
    data = {name: _window(frame, START_TIME, END_TIME)
            for name, frame in getSensors(EXPERIMENT_ID).items()}
    if all(frame is None for frame in data.values()):
        raise DataNotFoundError(
            f"experiment {EXPERIMENT_ID} has no sensor samples between "
            f"START_TIME={START_TIME} and END_TIME={END_TIME} (Unix-epoch ms).")

    # 2. Find the rides and predict each one's Δh.
    result = analyzeSession(
        data,
        SegmentationAlgorithmFactory.from_config(SEGMENTATION),
        PredictionAlgorithmFactory.from_config(PREDICTION),
    )

    # 3. Print them.
    print(f"experiment {EXPERIMENT_ID}: {len(result.rides)} ride(s) "
          f"({result.segmentor} → {result.predictor})")
    for i, ride in enumerate(result.rides):
        status = "accepted" if ride.accepted else f"rejected: {ride.reject_reason}"
        height = "  n/a  " if ride.height_m is None else f"{ride.height_m:+6.2f}"
        ci = " n/a " if ride.ci_m is None else f"{ride.ci_m:5.2f}"
        print(f"{i:>3}  {ride.direction:<4}  "
              f"{ride.start_time:8.2f} - {ride.end_time:8.2f} s  "
              f"Δh = {height} m  ± {ci} m  {status}")
    s = result.summary
    print(f"net Δh {s.net_height_m:+.2f} m over {s.accepted} accepted ride(s) "
          f"≈ {s.floors:+d} floor(s) of {s.floor_height_m:g} m")
