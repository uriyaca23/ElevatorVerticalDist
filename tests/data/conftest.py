"""Shared fixtures of the pyramidElevatorApp.data tests: a synthetic session (one up ride
of about 3 m, from the package tests' generators) and a private workspace."""
from __future__ import annotations

import pytest

from pyramidElevatorApp.data.uiData import sessions  # noqa: E402
from pyramidElevatorApp.data.dbFetching import SensorData  # noqa: E402
from tests.package.conftest import (  # noqa: E402
    T0_MS,
    make_gyro,
    make_prs,
    make_ride_acc,
)

#: The synthetic ride's lobes are centred at t0 + 20 s and t0 + 32 s.
RIDE_START_MS = T0_MS + 18_000
RIDE_END_MS = T0_MS + 34_000


@pytest.fixture
def session() -> SensorData:
    return SensorData(accelerometer=make_ride_acc(), gyroscope=make_gyro(),
                      barometer=make_prs(dh_m=3.0))


@pytest.fixture(autouse=True)
def local_data(tmp_path, monkeypatch):
    """Every test gets its own empty local data folder."""
    monkeypatch.setenv("ELEVATOR_LOCAL_DATA_DIR", str(tmp_path))
    from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import storage as db_storage
    db_storage.setStorage(None)
    sessions.clearCache()
    yield tmp_path
    db_storage.setStorage(None)
    sessions.clearCache()
