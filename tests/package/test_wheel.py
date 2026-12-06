"""The wheel: both packages, the app's libraries only as the ``[all]`` extra,
and never the git-ignored keys or local data.

Builds the wheel from this checkout (where ``config.py`` and ``localData``
usually exist), so a packaging change that would ship them fails here.
"""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> zipfile.ZipFile:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("wheel")
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(out), str(ROOT)],
                   check=True, capture_output=True, text=True)
    (path,) = out.glob("*.whl")
    with zipfile.ZipFile(path) as z:
        yield z


def _metadata(wheel: zipfile.ZipFile) -> str:
    (name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
    return wheel.read(name).decode()


def test_the_wheel_never_holds_the_keys_or_the_local_data(wheel):
    names = wheel.namelist()
    assert not [n for n in names if "/dbFetching/" in n and n.endswith("/config.py")]
    assert not [n for n in names if "localData" in n]
    assert not [n for n in names if n.split("/")[0] in ("src", "tests", "docs")]


def test_the_wheel_holds_both_packages_and_their_files(wheel):
    names = set(wheel.namelist())
    assert "pyramidElevatorDist/__init__.py" in names
    assert any(n.endswith("trapezoid_accel/calibration.json") for n in names)
    assert any(n.endswith("hyperparameters.yaml") for n in names)
    assert "pyramidElevatorApp/ui/app.py" in names
    assert "pyramidElevatorApp/ui/assets/style.css" in names
    assert "pyramidElevatorApp/data/dbFetching/dbFetchingExperiment/remote.py" in names
    assert "pyramidElevatorApp/data/dbFetching/dbFetchProd/api.py" in names


def test_the_app_libraries_are_only_extras(wheel):
    required = [line.split(":", 1)[1].strip() for line in _metadata(wheel).splitlines()
                if line.startswith("Requires-Dist:")]
    plain = sorted(r.split(">")[0].split("=")[0].split("<")[0].strip()
                   for r in required if "extra ==" not in r)
    assert plain == ["numpy", "pandas", "pydantic", "pyyaml", "scipy"]
    extra = " ".join(r for r in required if "extra == 'all'" in r)
    for name in ("dash", "plotly", "reportlab", "matplotlib", "requests"):
        assert name in extra
    assert "gps-stay" not in extra


def test_the_ui_command_is_installed(wheel):
    (name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/entry_points.txt")]
    assert "pyramid-elevator-ui = pyramidElevatorApp.ui.__main__:run" in wheel.read(name).decode()
