"""The pipeline script (dbFetchingExperiment → segment → predict → print), on a
synthetic experiment put in the local data folder, so nothing is fetched."""
from __future__ import annotations

import runpy
import sys

import pandas as pd
import pytest

from pyramidElevatorDist import DataNotFoundError
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import getStorage
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment.storage import (
    experimentsKey, sensorKey,
)
from tests.package.conftest import T0_MS, make_gyro, make_prs, make_ride_acc

_SCRIPT = "pyramidElevatorApp.pipeline"


def _store_experiment(eid: int, shift_ms: int = 0, sensors: bool = True) -> None:
    """Experiment ``eid`` in the local storage: accelerometer, gyroscope and
    barometer (or nothing), and no other sensor file, so none is fetched."""
    storage = getStorage()
    storage.write(experimentsKey(), pd.DataFrame({"id": [eid], "files": [{}]}))
    if not sensors:
        return
    for name, frame in (("accelerometer", make_ride_acc()),
                        ("gyroscope", make_gyro()),
                        ("barometer", make_prs(dh_m=3.0))):
        storage.write(sensorKey(eid, name),
                      frame.assign(timestamp_ms=frame["timestamp_ms"] + shift_ms))


def _run_as_main(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, _SCRIPT, raising=False)
    runpy.run_module(_SCRIPT, run_name="__main__")


def test_importing_the_pipeline_runs_nothing(capsys):
    params = runpy.run_module(_SCRIPT)          # run_name != "__main__"
    assert isinstance(params["EXPERIMENT_ID"], int)
    assert capsys.readouterr().out == ""


def test_the_pipeline_script_runs(monkeypatch, capsys):
    """Run the script on a synthetic experiment with its hard-coded
    EXPERIMENT_ID, shifted to start at its START_TIME when one is set."""
    params = runpy.run_module(_SCRIPT)
    _store_experiment(params["EXPERIMENT_ID"],
                      int((params["START_TIME"] or T0_MS) - T0_MS))

    _run_as_main(monkeypatch)

    out = capsys.readouterr().out
    assert out.startswith(f"experiment {params['EXPERIMENT_ID']}: ")
    assert f"{params['SEGMENTATION'].algorithm.value} → " \
           f"{params['PREDICTION'].algorithm.value}" in out
    assert "net Δh" in out


def test_an_experiment_without_samples_is_not_found(monkeypatch):
    params = runpy.run_module(_SCRIPT)
    _store_experiment(params["EXPERIMENT_ID"], sensors=False)
    with pytest.raises(DataNotFoundError, match="no sensor samples"):
        _run_as_main(monkeypatch)


def test_the_window_is_inclusive_epoch_ms_with_open_sides():
    window = runpy.run_module(_SCRIPT)["_window"]
    acc = make_ride_acc()
    lo, hi = T0_MS + 10_000, T0_MS + 40_000

    both = window(acc, lo, hi)["timestamp_ms"]
    assert both.min() == lo and both.max() == hi
    assert window(acc, None, None).equals(acc)
    head, tail = window(acc, None, lo), window(acc, lo, None)
    assert head["timestamp_ms"].max() == lo and tail["timestamp_ms"].min() == lo
    # The boundary sample is in both halves.
    assert len(head) + len(tail) == len(acc) + 1
    assert window(acc, 0, 10) is None
    assert window(None, lo, hi) is None
