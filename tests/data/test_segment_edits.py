"""Deleting, editing and restoring a target's segments (pyramidElevatorApp.data.uiData.sessions)."""
from __future__ import annotations

import pytest

from pyramidElevatorApp.data.uiData import rides, sessions, workspace

from .conftest import RIDE_END_MS, RIDE_START_MS

SEG, PRED = rides.DEFAULT_SEGMENTOR, rides.DEFAULT_PREDICTOR


@pytest.fixture
def target(session, monkeypatch):
    monkeypatch.setattr(sessions, "loadSession", lambda target: session)
    return sessions.experimentTarget(1)


def test_segments_are_the_found_rides_and_the_manual_ones(target):
    (found,) = sessions.segments(target, SEG, PRED)
    assert (found.id, found.source) == ("found-0", "found")
    manual = sessions.predictManual(target, RIDE_START_MS + 40_000, RIDE_END_MS + 40_000,
                                    "up", rideId="m1")
    sessions.saveManualRides(target, [manual])
    assert [r.id for r in sessions.segments(target, SEG, PRED)] == ["found-0", "m1"]


def test_adding_a_manual_segment_stores_it(target):
    first = sessions.addManualSegment(target, RIDE_START_MS + 40_000,
                                      RIDE_END_MS + 40_000, "up")
    second = sessions.addManualSegment(target, RIDE_START_MS + 60_000,
                                       RIDE_END_MS + 60_000, "down")
    assert first.source == second.source == "manual" and first.id != second.id
    assert [r.id for r in sessions.manualRides(target)] == [first.id, second.id]
    ids = [r.id for r in sessions.segments(target, SEG, PRED)]
    assert ids == ["found-0", first.id, second.id]
    with pytest.raises(ValueError, match="start < end"):
        sessions.addManualSegment(target, RIDE_END_MS, RIDE_START_MS)
    assert len(sessions.manualRides(target)) == 2      # nothing stored on failure


def test_deleting_a_found_ride_and_restoring_it(target):
    assert sessions.deleteSegments(target, SEG, PRED, ["found-0"]) == 1
    assert sessions.segments(target, SEG, PRED) == []
    assert sessions.loadEdits(target, SEG, PRED).deleted == ["found-0"]
    assert sessions.deleteSegments(target, SEG, PRED, ["found-0"]) == 0   # already gone
    # the analysis itself is untouched; another analysis has its own edits
    assert len(sessions.getAnalysis(target, SEG, PRED).rides) == 1
    assert sessions.loadEdits(target, SEG, "zupt_accel").deleted == []
    sessions.restoreFound(target, SEG, PRED)
    assert [r.id for r in sessions.segments(target, SEG, PRED)] == ["found-0"]


def test_deleting_a_manual_ride_removes_it(target):
    manual = sessions.predictManual(target, RIDE_START_MS, RIDE_END_MS, rideId="m1")
    sessions.saveManualRides(target, [manual])
    assert sessions.deleteSegments(target, SEG, PRED, ["m1", "nope"]) == 1
    assert sessions.manualRides(target) == []


def test_editing_a_found_ride_moves_it_and_predicts_again(target):
    (found,) = sessions.segments(target, SEG, PRED)
    edited = sessions.editSegment(target, SEG, PRED, "found-0",
                                  found.start_ms - 2000, found.end_ms + 2000, "up")
    assert (edited.id, edited.source) == ("found-0", "edited")
    assert (edited.start_ms, edited.end_ms) == (found.start_ms - 2000, found.end_ms + 2000)
    assert edited.height_m is not None
    (now,) = sessions.segments(target, SEG, PRED)
    assert now == edited
    # deleting an edited ride drops the edit too; restoring brings the original back
    sessions.deleteSegments(target, SEG, PRED, ["found-0"])
    assert sessions.loadEdits(target, SEG, PRED).edited == {}
    sessions.restoreFound(target, SEG, PRED)
    assert sessions.segments(target, SEG, PRED) == [found]


def test_editing_a_manual_ride_keeps_it_manual(target):
    manual = sessions.predictManual(target, RIDE_START_MS, RIDE_END_MS, rideId="m1")
    sessions.saveManualRides(target, [manual])
    edited = sessions.editSegment(target, SEG, PRED, "m1", RIDE_START_MS - 1000,
                                  RIDE_END_MS, "up")
    assert edited.source == "manual" and sessions.manualRides(target) == [edited]
    assert sessions.loadEdits(target, SEG, PRED).edited == {}


def test_editing_a_missing_or_bad_segment_says_why(target):
    with pytest.raises(ValueError, match="no segment"):
        sessions.editSegment(target, SEG, PRED, "found-7", RIDE_START_MS, RIDE_END_MS)
    sessions.deleteSegments(target, SEG, PRED, ["found-0"])
    with pytest.raises(ValueError, match="no segment"):
        sessions.editSegment(target, SEG, PRED, "found-0", RIDE_START_MS, RIDE_END_MS)
    sessions.restoreFound(target, SEG, PRED)
    with pytest.raises(ValueError, match="start < end"):
        sessions.editSegment(target, SEG, PRED, "found-0", RIDE_END_MS, RIDE_START_MS)


def test_no_edits_leave_no_file(target):
    sessions.deleteSegments(target, SEG, PRED, ["found-0"])
    sessions.restoreFound(target, SEG, PRED)
    sessions.deleteSegments(target, SEG, PRED, [])
    key = workspace.analysisKey(sessions.prefix(target), SEG, PRED)
    assert not workspace.exists(key[:-len(".json")] + ".edits.json")


def test_stored_segments_never_compute(target, monkeypatch):
    assert sessions.storedSegments(target, SEG, PRED) is None
    sessions.getAnalysis(target, SEG, PRED)
    sessions.deleteSegments(target, SEG, PRED, ["found-0"])
    monkeypatch.setattr(sessions, "loadSession", lambda t: pytest.fail("computed"))
    assert sessions.storedSegments(target, SEG, PRED) == []
