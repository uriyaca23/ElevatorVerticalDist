"""Push the experiment groups to the cloud: the walks, which walk each
recording is in, the buildings, their plan PDFs and the floors read off them.
The tables are ``sql/20261208120000_shaft_groups.sql`` (next to this file).
Shaft Lab, the website that read them, moved to the Skydex repo as Kepler
Data Collection; since 2026-12-16 it reads its own ``walks`` /
``walk_sessions`` / ``buildings`` / ``building_plans`` instead;
the plan PDFs go to the bucket's gramushka folder
(``web-assets/gramushka/buildings/<file>.pdf``). Each table keeps a few
columns to query by and the whole local record in ``data``. Run again, it
updates the rows (upsert); a different PDF already in the bucket is never
overwritten.

The GT itself goes to ``shaft_labels`` separately, one recording at a time
(``uiData.gt.push``, the UI's Push button).
"""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Callable, Iterable

from pyramidElevatorApp.data.dbFetching.dbFetchingExperiment import remote
from pyramidElevatorApp.data.uiData import workspace
from pyramidElevatorApp.data.uiData.gramushka import loadExtraction

from .store import Building, GroupRecord, now

__all__ = ["planBucketPath", "buildingRows", "planRows", "groupRows", "memberRows",
           "duplicateRows", "pushAll"]


def planBucketPath(plan: str) -> str:
    """A plan's path in the bucket, from its workspace key
    (``buildings/<bid>/plans/<file>.pdf`` → ``web-assets/gramushka/buildings/<file>.pdf``);
    a plan already in the bucket (the old experiments') keeps its path."""
    if plan.startswith(remote.GRAMUSHKA_PREFIX):
        return plan
    return f"{remote.GRAMUSHKA_PREFIX}buildings/{PurePosixPath(plan).name}"


def buildingRows(buildings: Iterable[Building]) -> list[dict[str, Any]]:
    return [{"id": b.id, "name": b.name or None, "address": b.address or None,
             "city": b.city or None, "block": b.block, "parcel": b.parcel,
             "lat": b.lat, "lon": b.lon, "plan_status": b.status.get("plan"),
             "data": b.model_dump(mode="json"), "updated_at": now()}
            for b in buildings]


def planRows(buildings: Iterable[Building]) -> list[dict[str, Any]]:
    rows = []
    for b in buildings:
        for plan in b.plans:
            extraction = loadExtraction(plan)
            rows.append({
                "path": planBucketPath(plan), "building_id": b.id, "used": plan == b.plan,
                "floors": None if extraction is None else
                [f.model_dump(mode="json") for f in extraction.floors],
                "extraction": None if extraction is None else extraction.model_dump(mode="json"),
                "updated_at": now()})
    return rows


def groupRows(records: Iterable[GroupRecord],
              buildings: dict[str, Building]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        position = r.location.position if r.location else None
        building = buildings.get(r.building) if r.building else None
        plan = (r.gt.plan if r.gt and r.gt.plan else building.plan if building else None)
        weather = r.temperature.value_c if r.temperature else None
        rows.append({
            "id": r.id, "start_ms": r.group.start_ms, "end_ms": r.group.end_ms,
            "legacy": r.group.legacy,
            "flags": sorted(set(r.flags) | set(r.group.flags)),
            "lat": position.lat if position else None,
            "lon": position.lon if position else None,
            "position_source": position.source if position else None,
            "started_outdoors": r.location.started_outdoors if r.location else None,
            "site": r.location.site if r.location else None,
            "building_id": building.id if building else None,
            "plan_path": planBucketPath(plan) if plan and building and plan in building.plans else None,
            "temperature_c": (r.gt.temperature_c if r.gt and r.gt.temperature_c is not None
                              else weather),
            "weather_c": weather,
            "temperature_source": r.temperature.source if r.temperature else None,
            "start_floor": (r.gt.start_floor or None) if r.gt else None,
            "start_floor_source": (r.gt.start_floor_source or None) if r.gt else None,
            "gt_status": r.status.get("gt"),
            "ride_count": len(r.gt.rides) if r.gt else 0,
            "gt": r.gt.model_dump(mode="json") if r.gt else None,
            "data": r.model_dump(mode="json"),
            "updated_at": now()})
    return rows


def duplicateRows(record: GroupRecord) -> dict[int, int]:
    """Recordings uploaded as two rows (the same phone, the same start and
    end to the millisecond, the files split between them): each row → the
    other."""
    out: dict[int, int] = {}
    members = record.group.members
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            if (a.device == b.device and a.start_ms == b.start_ms
                    and a.end_ms == b.end_ms):
                out[a.id], out[b.id] = b.id, a.id
    return out


def memberRows(records: Iterable[GroupRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        offsets = r.gt.offsets_ms if r.gt else {}
        reference = r.gt.reference if r.gt else None
        duplicates = duplicateRows(r)
        for m in r.group.members:
            rows.append({"session_id": m.id, "group_id": r.id, "device_id": m.device,
                         "clock_offset_ms": offsets.get(str(m.id)),
                         "is_reference": reference == m.id,
                         "duplicate_of": duplicates.get(m.id),
                         "updated_at": now()})
    return rows


def pushAll(records: list[GroupRecord], buildings: list[Building], *,
            upsert: Callable[[str, list[dict], str], None] = remote.upsertRows,
            upload: Callable[[str, bytes, str], str] = remote.uploadFile,
            delete: Callable[[str, str, list], None] = remote.deleteRowsNotIn,
            readPdf: Callable[[str], bytes] | None = None,
            log: Callable[[str], None] = print) -> dict[str, int]:
    """Upload the plan PDFs, then upsert the buildings, plans, walks and
    members (in that order: each refers to the one before), then delete the
    rows an earlier push left that are no longer here (in the reverse
    order). Returns how many of each."""
    readPdf = readPdf or (lambda key: workspace.root().joinpath(key).read_bytes())
    counts = {"uploaded": 0, "already there": 0}
    for b in buildings:
        for plan in b.plans:
            if plan.startswith(remote.GRAMUSHKA_PREFIX):        # already in the bucket
                continue
            outcome = upload(planBucketPath(plan), readPdf(plan), "application/pdf")
            counts["uploaded" if outcome == "uploaded" else "already there"] += 1
            log(f"{planBucketPath(plan)}: {outcome}")
    byId = {b.id: b for b in buildings}
    tables = [("BUILDINGS_TABLE", buildingRows(buildings), "id"),
              ("PLANS_TABLE", planRows(buildings), "path"),
              ("GROUPS_TABLE", groupRows(records, byId), "id"),
              ("GROUP_MEMBERS_TABLE", memberRows(records), "session_id")]
    for key, rows, conflict in tables:
        upsert(key, rows, conflict)
        counts[key] = len(rows)
        log(f"{key}: {len(rows)} rows")
    for key, rows, conflict in reversed(tables):
        if rows:
            delete(key, conflict, [row[conflict] for row in rows])
    return counts
