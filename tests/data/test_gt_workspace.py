"""The workspace store, local GT edits and pushing the GT (with Supabase faked)."""
from __future__ import annotations

import pandas as pd
import pytest

from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import api, remote
from pyramidElevatorApp.data.uiData import gt as gtEdits
from pyramidElevatorApp.data.uiData import workspace as storage

T = 1775767571017
SUPABASE_GT = pd.DataFrame({
    "start_ms": [T], "end_ms": [T + 10_000], "type": ["up"],
    "height_diff_m": [6.0], "description": ["imported"],
    "labeled_by": ["web"], "updated_at": ["2026-11-01"]})


def test_workspace_lives_under_the_local_data_folder(local_data):
    assert storage.root() == local_data / "workspace"
    storage.writeJson("a/b.json", {"x": [1, 2]})
    assert storage.readJson("a/b.json") == {"x": [1, 2]}
    storage.writeFrame("a/c.csv", pd.DataFrame({"v": [1]}))
    assert storage.readFrame("a/c.csv")["v"].tolist() == [1]
    storage.writeJson("a/d/e.json", 1)
    assert storage.children("a") == ["d"]
    assert storage.children("missing") == []
    storage.delete("a")
    assert not storage.exists("a/b.json")
    with pytest.raises(DataNotFoundError):
        storage.readJson("a/b.json")
    with pytest.raises(ValueError):
        storage.readJson("../outside.json")
    with pytest.raises(ValueError):
        storage.runPrefix("../x")


@pytest.fixture
def supabase_gt(monkeypatch):
    calls = []
    monkeypatch.setattr(gtEdits, "getGt", lambda eid, forceUpdate=False: SUPABASE_GT.copy())

    def push(eid, gt):
        calls.append((eid, gt))
        return gt.assign(labeled_by="research-ui", updated_at="now")
    monkeypatch.setattr(gtEdits, "pushGt", push)
    return calls


def test_a_local_edit_overrides_supabase_until_discarded(supabase_gt):
    assert not gtEdits.isEdited(8)
    edited = gtEdits.loadGt(8).assign(height_diff_m=9.0)
    gtEdits.saveLocal(8, edited)
    assert gtEdits.isEdited(8)
    assert gtEdits.loadGt(8)["height_diff_m"].tolist() == [9.0]
    assert gtEdits.loadGt(8)["start_ms"].tolist() == [T]
    gtEdits.discardLocal(8)
    assert not gtEdits.isEdited(8)
    assert gtEdits.loadGt(8)["height_diff_m"].tolist() == [6.0]


def test_push_sends_the_gt_and_drops_the_edit(supabase_gt):
    edited = gtEdits.saveLocal(8, gtEdits.loadGt(8).assign(height_diff_m=9.0))
    pushed = gtEdits.push(8, edited)
    assert [eid for eid, _ in supabase_gt] == [8]
    assert pushed["height_diff_m"].tolist() == [9.0]
    assert not gtEdits.isEdited(8)


# ---------------- dbFetching.pushGt (no network) ----------------

@pytest.fixture
def fake_api(monkeypatch):
    sent = []
    meta = {"approved_at": None}
    monkeypatch.setattr(api, "getMetadata", lambda eid, forceUpdate=False: dict(meta))
    monkeypatch.setattr(api.remote, "pushGt",
                        lambda eid, rows, labeledBy: sent.append((eid, rows, labeledBy)))
    monkeypatch.setattr(api, "getGt", lambda eid, forceUpdate=False: SUPABASE_GT)
    return sent, meta


def test_api_push_validates_then_pushes(fake_api):
    sent, _ = fake_api
    gt = pd.DataFrame({"start_ms": [T + 5, T], "end_ms": [T + 9, T + 4],
                       "type": ["down", "up"]})
    api.pushGt(8, gt)
    eid, rows, labeledBy = sent[0]
    assert eid == 8 and labeledBy == api.DEFAULT_LABELED_BY
    assert rows["start_ms"].tolist() == [T, T + 5]           # sorted
    assert rows["height_diff_m"].isna().all() and "description" in rows


@pytest.mark.parametrize("gt", [
    pd.DataFrame({"start_ms": [T], "end_ms": [T], "type": ["up"]}),
    pd.DataFrame({"start_ms": [T], "end_ms": [T + 1], "type": ["left"]}),
    pd.DataFrame({"start_ms": [T], "type": ["up"]}),
])
def test_api_push_rejects_bad_rows(fake_api, gt):
    with pytest.raises((ValueError, TypeError)):
        api.pushGt(8, gt)
    assert fake_api[0] == []


def test_api_push_refuses_an_approved_experiment(fake_api):
    sent, meta = fake_api
    meta["approved_at"] = "2026-11-30T10:00:00Z"
    with pytest.raises(PermissionError, match="approved"):
        api.pushGt(8, SUPABASE_GT)
    assert sent == []


def test_remote_push_deletes_then_inserts(monkeypatch):
    requests = pytest.importorskip("requests")
    calls = []

    class Ok:
        ok, status_code, text = True, 201, ""

    def request(method, url, **kw):
        calls.append((method, url, kw))
        return Ok()
    monkeypatch.setattr(requests, "request", request)
    gt = pd.DataFrame({"start_ms": [T], "end_ms": [T + 10_000.4], "type": ["up"],
                       "height_diff_m": [float("nan")], "description": [None]})
    remote.pushGt(8, gt, "research-ui")
    (m1, u1, k1), (m2, u2, k2) = calls
    assert (m1, k1["params"]) == ("DELETE", {"session_id": "eq.8"})
    assert u1.endswith("/rest/v1/shaft_labels") and m2 == "POST"
    row = k2["json"][0]
    assert row["session_id"] == 8 and row["end_ms"] == T + 10_000
    assert row["height_diff_m"] is None and row["description"] is None
    assert row["labeled_by"] == "research-ui"
    remote.pushGt(8, gt.iloc[:0], "research-ui")      # empty: delete only
    assert [c[0] for c in calls[2:]] == ["DELETE"]
