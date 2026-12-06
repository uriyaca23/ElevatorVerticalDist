"""Experiment groups: the recordings of one walk, made on several phones at once.

In most experiments 3–4 phones were carried together (to see whether the
phone matters), so one walk is 3–4 rows of the experiments table. Two
recordings are of the same walk when they were made on *different* phones
and their spans overlap by at least :data:`MIN_OVERLAP` of the shorter one;
a group is everything linked that way (a union-find over the recordings in
start order). On the experiments of Oct–Nov 2026 the phones of a group
start within ~20 s of each other (60 s at most) and the shortest recording
is ≥ 70 % of the longest, so the rule has a wide margin.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel

__all__ = [
    "MIN_OVERLAP", "TIMEZONE", "Member", "ExperimentGroup", "groupRecordings",
]

#: Two recordings on different phones are one walk when they overlap by at
#: least this share of the shorter one.
MIN_OVERLAP = 0.5
#: Group ids and dates are in this time zone.
TIMEZONE = "Asia/Jerusalem"
#: A recording dated before this has a wrong clock (or is a test).
_PLAUSIBLE_FROM = pd.Timestamp("2026-01-01", tz="UTC")


class Member(BaseModel):
    """One recording of a group."""

    id: int
    device: str                      #: the phone (``device_id``)
    device_model: str = ""
    username: str = ""
    start_ms: int
    end_ms: int
    legacy: bool = False             #: an old lab experiment (``legacy_import``)
    has_gps: bool = False            #: it has a location file
    has_barometer: bool = False


class ExperimentGroup(BaseModel):
    """One walk: its recordings, earliest first."""

    id: str                          #: ``g<local YYYYMMDD-HHMM>-<lowest experiment id>``
    members: list[Member]
    start_ms: int
    end_ms: int
    legacy: bool = False
    #: ``single`` (one phone), ``same_phone_twice`` (a phone restarted),
    #: ``implausible_date`` (a wrong phone clock), ``mixed_legacy``
    flags: list[str] = []

    @property
    def ids(self) -> list[int]:
        return [m.id for m in self.members]


def groupRecordings(experiments: pd.DataFrame,
                    minOverlap: float = MIN_OVERLAP) -> list[ExperimentGroup]:
    """The experiments table (as ``getExperiments`` gives it) as groups,
    earliest first. Rows without a start or an end are left out."""
    members = sorted((m for m in (_member(r) for r in experiments.to_dict("records"))
                      if m is not None), key=lambda m: (m.start_ms, m.id))
    parent = list(range(len(members)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(members):
        for j in range(i + 1, len(members)):
            b = members[j]
            if b.start_ms > a.end_ms:
                break
            if a.device == b.device:
                continue
            overlap = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
            shorter = min(a.end_ms - a.start_ms, b.end_ms - b.start_ms)
            if shorter > 0 and overlap >= minOverlap * shorter:
                parent[root(i)] = root(j)

    byRoot: dict[int, list[Member]] = {}
    for i, m in enumerate(members):
        byRoot.setdefault(root(i), []).append(m)
    groups = [_group(ms) for ms in byRoot.values()]
    return sorted(groups, key=lambda g: (g.start_ms, g.id))


def _group(members: list[Member]) -> ExperimentGroup:
    members = sorted(members, key=lambda m: (m.start_ms, m.id))
    start = min(m.start_ms for m in members)
    stamp = pd.Timestamp(start, unit="ms", tz="UTC").tz_convert(TIMEZONE)
    flags = []
    if len(members) == 1:
        flags.append("single")
    if len({m.device for m in members}) < len(members):
        flags.append("same_phone_twice")
    if pd.Timestamp(start, unit="ms", tz="UTC") < _PLAUSIBLE_FROM:
        flags.append("implausible_date")
    legacy = {m.legacy for m in members}
    if len(legacy) > 1:
        flags.append("mixed_legacy")
    return ExperimentGroup(
        id=f"g{stamp:%Y%m%d-%H%M}-{min(m.id for m in members)}",
        members=members, start_ms=start, end_ms=max(m.end_ms for m in members),
        legacy=all(legacy), flags=flags)


def _member(row: dict[str, Any]) -> Member | None:
    start, end = _ms(row.get("start_time")), _ms(row.get("end_time"))
    if start is None or end is None or end < start:
        return None
    settings = row.get("recording_settings") or {}
    files = row.get("files") or {}
    device = row.get("device_id")
    if not isinstance(device, str) or not device:
        device = f"{row.get('username')}/{row.get('device_model')}/{row.get('id')}"
    return Member(
        id=int(row["id"]), device=device,
        device_model=str(row.get("device_model") or ""),
        username=str(row.get("username") or ""),
        start_ms=start, end_ms=end,
        legacy=isinstance(settings, dict) and settings.get("source") == "legacy_import",
        has_gps=isinstance(files, dict) and bool(files.get("loc")),
        has_barometer=isinstance(files, dict) and bool(files.get("barometer")))


def _ms(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return int(stamp.value // 1_000_000)
