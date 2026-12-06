"""The UI tests use the pyramidElevatorApp.data fixtures (synthetic session, private
local data folder) and need the ui dependency group."""
from __future__ import annotations

import pytest

pytest.importorskip("dash", reason="the ui dependency group isn't installed")

from tests.data.conftest import (  # noqa: E402,F401
    RIDE_END_MS,
    RIDE_START_MS,
    local_data,
    session,
)
