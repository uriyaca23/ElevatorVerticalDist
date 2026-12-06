"""Local-time parsing and the GT table rows (pyramidElevatorApp.ui.times, pyramidElevatorApp.ui.tables)."""
from __future__ import annotations

import pandas as pd
import pytest

from pyramidElevatorApp.ui import tables, times

# 2026-04-09 23:46:11.017 in Israel (UTC+3)
T = 1775767571017


def test_local_round_trip():
    assert times.formatLocal(T) == "2026-04-09 23:46:11"
    assert times.formatLocal(T, millis=True) == "2026-04-09 23:46:11.017"
    assert times.parseLocal("2026-04-09 23:46:11.017") == T
    assert times.parseLocal(" 2026-04-09 23:46 ") == T - 11_017
    assert times.parseLocal(str(T)) == T          # epoch ms pass through
    assert times.parseLocal("2026-04-09T20:46:11.017Z") == T
    assert times.formatLocal(None) == ""


def test_a_time_of_day_is_read_on_the_nearest_day():
    assert times.formatClock(T) == "23:46:11.017" and times.formatClock(None) == ""
    assert times.parseNear("23:46:11.017", T) == T
    assert times.parseNear("23:46:11.5", T + 3_600_000) == T + 483
    assert times.parseNear("9:05", T + 3_600_000) - T == 9 * 3_600_000 + 18 * 60_000 + 48_983
    assert times.parseNear("00:00:01", T) == T + 829_983          # just after midnight
    assert times.parseNear("23:59:59", T + 900_000) == T + 827_983
    assert times.parseNear("2026-04-01 10:00", T) == times.parseLocal("2026-04-01 10:00")
    for bad in ("24:00", "12:61", "12:00:75", "09:23:4", "9:23:48:1", ":30", "soon", ""):
        with pytest.raises(ValueError):
            times.parseNear(bad, T)


def test_the_runs_count():
    assert tables.runsCount(4, 4, 3) == "4 runs of 3 users · "
    assert tables.runsCount(1, 1, 1) == "1 run of 1 user · "
    assert tables.runsCount(2, 4, 3, searching=True) == "2 of 4 runs · "
    assert tables.runsCount(4, 4, 3, searching=True) == "4 of 4 runs · "


@pytest.mark.parametrize("bad", ["", None, "yesterday", "12345", "2026-13-40 10:00"])
def test_parse_rejects_non_times(bad):
    with pytest.raises(ValueError):
        times.parseLocal(bad)


def _gt():
    return pd.DataFrame({
        "start_ms": [T, T + 60_000], "end_ms": [T + 13_584, T + 75_000],
        "type": ["up", "down"], "height_diff_m": [6.123456789, None],
        "description": ["imported", None]})


def test_gt_rows_round_trip_exactly():
    back = tables.gtFrame(tables.gtRows(_gt()))
    assert back["start_ms"].tolist() == [T, T + 60_000]
    assert back["end_ms"].tolist() == [T + 13_584, T + 75_000]
    assert back["height_diff_m"].iloc[0] == 6.123456789      # never rounded
    assert pd.isna(back["height_diff_m"].iloc[1])
    assert back["description"].tolist() == ["imported", None]


def test_an_edited_time_is_read_from_its_text():
    rows = tables.gtRows(_gt())
    rows[0]["start"] = "2026-04-09 23:46:12.000"
    assert tables.gtFrame(rows)["start_ms"].iloc[0] == T - 17 + 1000


def test_unparsable_rows_are_skipped_or_named():
    rows = tables.gtRows(_gt())
    rows[1]["end"] = "2026-04-09 23:4"            # half typed
    rows.append({"id": "x", "start": "2026-04-09 23:50", "end": "2026-04-09 23:51",
                 "type": "sideways"})
    assert len(tables.gtFrame(rows)) == 1
    with pytest.raises(ValueError, match="GT row 2"):
        tables.gtFrame(rows, strict=True)


def test_gt_row_ids_are_unique():
    gt = pd.concat([_gt(), _gt()], ignore_index=True)
    ids = [r["id"] for r in tables.gtRows(gt)]
    assert len(set(ids)) == len(ids)
