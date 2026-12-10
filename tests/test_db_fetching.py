"""pyramidElevatorApp.data.dbFetching.dbFetchingExperiment, offline: the parsers, the local storage, the
cache-or-fetch getters and the loader, with the remote calls faked."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from pyramidElevatorDist.exceptions import DataNotFoundError, InputTypeError  # noqa: E402
from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment as db  # noqa: E402
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import remote  # noqa: E402

# 2026-04-09T23:46:11.017+0300 == 20:46:11.017 UTC
T0 = 1775767571017
#: Experiment 9's building plan in the fake bucket.
PLAN = "web-assets/gramushka/buildings/somewhere.pdf"

ACC_CSV = (
    '"timestamp","x","y","z"\n'
    '"2026-04-09T23:46:11.039+0300","4","5","6"\n'
    '"2026-04-09T23:46:11.017+0300","1","2","3"\n'
    '"not a time","7","8","9"\n'
    '"2026-04-09T23:46:11.050+0300","","8","9"\n'
)
BARO_CSV = ('"timestamp","pressure","altitude"\n'
            '"2026-04-09T23:46:11.017+0300","1009.665","69.29903"\n')
LOC_CSV = (
    '"timestamp","timeUTC","provider","longitude","latitude","altitude",'
    '"speed","bearing","accuracy"\n'
    '"2026-04-09T23:46:11.017+0300","1775767570000","gps","34.8","31.2",'
    '"390.3","0.0","0.0","64.0"\n'
    '"2026-04-09T23:46:12.017+0300","","Location services were off","","",'
    '"","","",""\n'
)
NMEA_TXT = (
    "Narnia\n"
    "20260409234611017|$GPGGA,204611.00,,,,,0,00,999.9,,M,,M,,*63\n"
    "20260409234611100|$PGLOR,0,RID,4755*33\n"
    "garbage line\n"
)


# --------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------

def test_sensor_csv_is_epoch_ms_sorted_and_clean():
    frame = remote.parseSensorCsv(ACC_CSV, ("x", "y", "z"))
    assert list(frame.columns) == ["timestamp_ms", "x", "y", "z"]
    assert frame["timestamp_ms"].tolist() == [T0, T0 + 22]  # sorted; bad rows dropped
    assert frame["timestamp_ms"].dtype == "int64"
    assert frame["x"].tolist() == [1.0, 4.0]


def test_barometer_keeps_the_altitude():
    frame = remote.parseSensorCsv(BARO_CSV, ("pressure",))
    assert list(frame.columns) == ["timestamp_ms", "pressure", "altitude"]


@pytest.mark.parametrize("cut", ['"2026-0', '"2026-04-09T23:46:12.017+0300","1009.6'])
def test_an_upload_cut_off_midline_loses_only_that_line(cut):
    frame = remote.parseSensorCsv(BARO_CSV + cut, ("pressure",))
    assert frame["timestamp_ms"].tolist() == [T0]


def test_a_last_line_without_newline_is_kept():
    whole = BARO_CSV + '"2026-04-09T23:46:12.017+0300","1009.6","69.3"'
    assert len(remote.parseSensorCsv(whole, ("pressure",))) == 2


def test_missing_required_column_is_an_error():
    with pytest.raises(ValueError, match="missing"):
        remote.parseSensorCsv('"timestamp","x"\n', ("x", "y", "z"))


def test_gps_drops_rows_without_a_position():
    frame = remote.parseGpsCsv(LOC_CSV)
    assert len(frame) == 1
    assert frame.loc[0, "timestamp_ms"] == T0
    assert frame.loc[0, "provider"] == "gps"
    assert frame.loc[0, "latitude"] == pytest.approx(31.2)


def test_nmea_local_clock_becomes_epoch_ms():
    frame = remote.parseNmea(NMEA_TXT, "Asia/Jerusalem")  # +03:00 in April
    assert frame["timestamp_ms"].tolist() == [T0, T0 + 83]
    assert frame["type"].tolist() == ["GPGGA", "PGLOR"]
    assert frame.loc[1, "sentence"] == "$PGLOR,0,RID,4755*33"


def test_fetch_sensors_only_knows_the_four():
    with pytest.raises(ValueError, match="gps"):
        remote.fetchSensors({}, ["gps"])


# --------------------------------------------------------------------------
# Local storage
# --------------------------------------------------------------------------

@pytest.fixture
def noKeys(monkeypatch):
    """As installed from a wheel: no config.py and no environment variables."""
    monkeypatch.setattr(remote, "config", None)
    for env in remote.KEY_ENV.values():
        monkeypatch.delenv(env, raising=False)


def test_without_keys_fetching_says_what_to_set(noKeys):
    with pytest.raises(db.RemoteFetchError, match="ELEVATOR_SUPABASE_URL"):
        remote._key("SUPABASE_URL")
    assert remote._key("LABELS_TABLE") == "shaft_labels"     # not a secret


def test_keys_from_the_environment(noKeys, monkeypatch, tmp_path):
    monkeypatch.setenv("ELEVATOR_SUPABASE_KEY", "k")
    assert remote._key("SUPABASE_KEY") == "k"
    account = {"type": "service_account", "project_id": "p"}
    monkeypatch.setenv("ELEVATOR_FIREBASE_SERVICE_ACCOUNT", json.dumps(account))
    assert remote._key("FIREBASE_SERVICE_ACCOUNT") == account
    path = tmp_path / "account.json"
    path.write_text(json.dumps(account))
    monkeypatch.setenv("ELEVATOR_FIREBASE_SERVICE_ACCOUNT", str(path))
    assert remote._key("FIREBASE_SERVICE_ACCOUNT") == account
    monkeypatch.setenv("ELEVATOR_FIREBASE_SERVICE_ACCOUNT", str(tmp_path / "missing.json"))
    with pytest.raises(db.RemoteFetchError, match="missing.json"):
        remote._key("FIREBASE_SERVICE_ACCOUNT")


def test_storage_round_trips_json_cells(tmp_path):
    s = db.LocalStorage(tmp_path)
    s.write("a/b.csv", pd.DataFrame({"id": [1, 2],
                                     "files": [{"accel": "p"}, None]}))
    assert s.exists("a/b.csv") and (tmp_path / "a" / "b.csv").is_file()
    assert not list(tmp_path.rglob("*.tmp"))
    back = s.read("a/b.csv", jsonColumns=["files"])
    assert back["files"].tolist() == [{"accel": "p"}, None]


@pytest.mark.parametrize("key", ["", "/abs.csv", "../out.csv", "a/../../b.csv"])
def test_storage_rejects_keys_outside_its_root(tmp_path, key):
    with pytest.raises(ValueError):
        db.LocalStorage(tmp_path).path(key)


def test_storage_read_of_a_missing_key(tmp_path):
    with pytest.raises(DataNotFoundError):
        db.LocalStorage(tmp_path).read("nope.csv")


def test_storage_root_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("ELEVATOR_LOCAL_DATA_DIR", str(tmp_path))
    assert db.LocalStorage().root == tmp_path


def test_storage_keeps_files_as_they_are(tmp_path):
    s = db.LocalStorage(tmp_path)
    s.writeBytes("gramushka/buildings/b.pdf", b"%PDF-1.4\x00\xff")
    assert (tmp_path / "gramushka" / "buildings" / "b.pdf").read_bytes() == b"%PDF-1.4\x00\xff"
    assert s.readBytes("gramushka/buildings/b.pdf") == b"%PDF-1.4\x00\xff"
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(DataNotFoundError):
        s.readBytes("gramushka/none.pdf")


def test_set_storage_installs_a_backend(tmp_path):
    custom = db.LocalStorage(tmp_path)
    db.setStorage(custom)
    try:
        assert db.getStorage() is custom
    finally:
        db.setStorage(None)
    assert db.getStorage() is not custom
    with pytest.raises(TypeError):
        db.setStorage("not a storage")


# --------------------------------------------------------------------------
# Getters + loader, with a fake remote
# --------------------------------------------------------------------------

class FakeRemote:
    """Stands in for Supabase / Firebase and records the calls."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.experiments = pd.DataFrame({
            "id": [8, 9, 10],
            "username": ["roy", "uriya", "gone"],
            "files": [{"accel": "a8", "barometer": "b8", "loc": "l8",
                       "nmea": "n8"},
                      {"accel": "a9"}, {"accel": "a10"}],
            "recording_settings": [{"timezone": "Asia/Jerusalem"},
                                   {"gramushka_path": PLAN}, None],
            "deleted_at": [None, None, "2026-11-01T00:00:00+00:00"],
        })
        self.gt = {8: pd.DataFrame({
            "start_ms": [T0 + 1000], "end_ms": [T0 + 9000], "type": ["up"],
            "height_diff_m": [6.0], "description": [None],
            "labeled_by": ["gt.csv"], "updated_at": ["2026-10-21"]})}

    def fetchExperiments(self):
        self.calls.append(("experiments",))
        return self.experiments.copy()

    def fetchGt(self, eid):
        self.calls.append(("gt", eid))
        empty = pd.DataFrame(columns=list(remote.GT_COLUMNS))
        return self.gt.get(eid, empty).copy()

    def fetchSensors(self, metadata, sensors=remote.SENSORS):
        sensors = tuple(sensors)
        self.calls.append(("sensors", metadata["id"], sensors))
        files = metadata["files"]
        assert all(remote.SENSOR_FILES[s] in files for s in sensors), \
            "asked for a sensor the experiment has no file for"
        return {s: (remote.parseSensorCsv(BARO_CSV, ("pressure",))
                    if s == "barometer"
                    else remote.parseSensorCsv(ACC_CSV, ("x", "y", "z")))
                for s in sensors}

    def fetchGps(self, metadata):
        assert "loc" in metadata["files"]
        self.calls.append(("gps", metadata["id"]))
        return remote.parseGpsCsv(LOC_CSV)

    def fetchNmea(self, metadata):
        assert "nmea" in metadata["files"]
        self.calls.append(("nmea", metadata["id"]))
        return remote.parseNmea(NMEA_TXT)

    def fetchGramushka(self, metadata):
        """Only experiment 9 has one: its building's plan."""
        self.calls.append(("gramushka", metadata["id"]))
        paths = remote.gramushkaPaths(metadata)
        return (PLAN, b"%PDF-1.4 plan") if PLAN in paths else None

    def sensorCalls(self, eid):
        return [c for c in self.calls if c[0] == "sensors" and c[1] == eid]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    f = FakeRemote()
    for name in ("fetchExperiments", "fetchGt", "fetchSensors", "fetchGps",
                 "fetchNmea", "fetchGramushka"):
        monkeypatch.setattr(remote, name, getattr(f, name))
    db.setStorage(db.LocalStorage(tmp_path))
    yield f
    db.setStorage(None)


def test_experiments_are_fetched_once_then_read_locally(fake, tmp_path):
    first = db.getExperiments()
    assert (tmp_path / "experiments.csv").is_file()
    second = db.getExperiments()
    assert fake.calls == [("experiments",)]
    pd.testing.assert_frame_equal(first, second)
    assert first["id"].tolist() == [8, 9]                    # deleted one hidden
    assert db.getExperiments(includeDeleted=True)["id"].tolist() == [8, 9, 10]
    assert first.loc[1, "files"] == {"accel": "a9"}


def test_force_update_refetches(fake):
    db.getExperiments()
    db.getExperiments(forceUpdate=True)
    assert fake.calls == [("experiments",)] * 2


def test_metadata_of_a_new_experiment_refreshes_the_table(fake):
    db.getExperiments()
    fake.experiments.loc[len(fake.experiments)] = [11, "new", {}, None, None]
    assert db.getMetadata(11)["username"] == "new"
    assert fake.calls == [("experiments",)] * 2


def test_metadata_is_plain_python(fake):
    meta = db.getMetadata("8")
    assert meta["id"] == 8 and type(meta["id"]) is int
    assert meta["deleted_at"] is None
    assert meta["recording_settings"] == {"timezone": "Asia/Jerusalem"}


def test_unknown_or_malformed_ids(fake):
    with pytest.raises(DataNotFoundError):
        db.getMetadata(999)
    with pytest.raises(DataNotFoundError):
        db.getGt(999)            # never an empty GT for a missing experiment
    for bad in (True, 8.5, "eight", None):
        with pytest.raises(InputTypeError):
            db.getMetadata(bad)


def test_gt_is_cached_even_when_empty(fake):
    assert db.getGt(8)["height_diff_m"].tolist() == [6.0]
    assert db.getGt(9).empty
    db.getGt(8), db.getGt(9)
    assert [c for c in fake.calls if c[0] == "gt"] == [("gt", 8), ("gt", 9)]
    db.getGt(8, forceUpdate=True)
    assert [c for c in fake.calls if c[0] == "gt"][-1] == ("gt", 8)


def test_get_sensors_fetches_what_is_missing_in_one_call(fake, tmp_path):
    out = db.getSensors(8)
    assert list(out) == list(db.SENSORS)
    assert out["accelerometer"]["timestamp_ms"].tolist() == [T0, T0 + 22]
    assert list(out["barometer"].columns) == ["timestamp_ms", "pressure", "altitude"]
    assert out["gyroscope"] is None and out["magnetometer"] is None  # no file
    assert fake.sensorCalls(8) == [("sensors", 8, ("accelerometer", "barometer"))]
    assert (tmp_path / "experiments" / "8" / "accelerometer.csv").is_file()

    again = db.getSensors(8)                                 # all cached
    pd.testing.assert_frame_equal(again["accelerometer"], out["accelerometer"])
    assert len(fake.sensorCalls(8)) == 1

    db.getSensors(8, forceUpdate=True)
    assert len(fake.sensorCalls(8)) == 2


def test_get_sensors_subset_and_partial_cache(fake):
    only = db.getSensors(9, sensors=["accelerometer"])
    assert list(only) == ["accelerometer"]
    db.getSensors(9)              # the rest have no file: nothing left to fetch
    assert fake.sensorCalls(9) == [("sensors", 9, ("accelerometer",))]
    with pytest.raises(InputTypeError):
        db.getSensors(9, sensors=["gps"])


def test_gps_and_nmea(fake):
    assert db.getGps(8)["latitude"].tolist() == [pytest.approx(31.2)]
    assert db.getNmea(8)["type"].tolist() == ["GPGGA", "PGLOR"]
    db.getGps(8), db.getNmea(8)
    assert fake.calls.count(("gps", 8)) == 1 and fake.calls.count(("nmea", 8)) == 1
    assert db.getGps(9) is None and db.getNmea(9) is None   # no file: no fetch
    db.getGps(8, forceUpdate=True)
    assert fake.calls.count(("gps", 8)) == 2


def test_sensor_data_bundle(fake):
    data = db.getSensorData(8)
    assert isinstance(data, db.SensorData)
    for name in ("accelerometer", "barometer", "gps", "nmea"):
        assert getattr(data, name) is not None, name
    assert data.gyroscope is None and data.magnetometer is None
    only = db.getSensorData(9, sensors=["barometer", "gps"])
    assert only.accelerometer is None
    with pytest.raises(InputTypeError):
        db.getSensorData(8, sensors=["thermometer"])


def test_loader_yields_metadata_gt_and_sensors(fake):
    loader = db.ExperimentLoader()
    assert len(loader) == 2
    seen = [(meta["id"], len(gt), sd.accelerometer is not None)
            for meta, gt, sd in loader]
    assert seen == [(8, 1, True), (9, 0, True)]
    fake.calls.clear()
    list(db.ExperimentLoader())                           # all cached now
    assert fake.calls == []


def test_loader_only_with_gt_skips_the_sensor_download(fake):
    out = list(db.ExperimentLoader([9, 8], onlyWithGt=True,
                                   sensors=["accelerometer"]))
    assert [meta["id"] for meta, _, _ in out] == [8]
    assert fake.sensorCalls(9) == []


def test_loader_force_update_refetches_everything(fake):
    list(db.ExperimentLoader([8], sensors=["accelerometer", "gps"]))
    fake.calls.clear()
    list(db.ExperimentLoader([8], sensors=["accelerometer", "gps"],
                             forceUpdate=True))
    assert fake.calls == [("experiments",), ("gt", 8),
                          ("sensors", 8, ("accelerometer",)), ("gps", 8)]


# --------------------------------------------------------------------------
# The gramushka
# --------------------------------------------------------------------------

def test_gramushka_paths_and_names():
    own = "web-assets/gramushka/8.pdf"
    assert remote.gramushkaPaths({"id": 8}) == [own]
    assert remote.gramushkaPaths({"id": 8, "recording_settings": {"gramushka_path": PLAN}}) \
        == [own, PLAN]                                   # an upload for it wins
    assert remote.gramushkaName(PLAN) == "buildings/somewhere.pdf"
    assert remote.gramushkaName("elsewhere/x.pdf") == "x.pdf"


def test_gramushka_is_fetched_once_and_shared(fake, tmp_path):
    plan = db.getGramushka(9)
    assert (plan.path, plan.data, plan.name) == (PLAN, b"%PDF-1.4 plan", "somewhere")
    assert (tmp_path / "gramushka" / "buildings" / "somewhere.pdf").is_file()
    assert db.getGramushka(9).data == plan.data
    assert [c for c in fake.calls if c[0] == "gramushka"] == [("gramushka", 9)]
    db.getGramushka(9, forceUpdate=True)
    assert [c for c in fake.calls if c[0] == "gramushka"] == [("gramushka", 9)] * 2


def test_no_gramushka_is_none(fake):
    assert db.getGramushka(8) is None
