"""Experiment groups: the recordings of one walk (made on several phones at
once) put together, with where and when the walk was, the temperature
there, the building, its plan, the plan's floors and the GT made from them.

* :mod:`.grouping`    — the recordings as groups (one walk each).
* :mod:`.location`    — a group's position from its phones' GPS; sites.
* :mod:`.weather`     — the temperature there and then (Open-Meteo archive).
* :mod:`.groundTruth` — the rides the phones' barometers agree on, walked
  over the floors.
* :mod:`.store`       — where it is all kept (the workspace).
* :mod:`.pipeline`    — the steps over the groups, and what the agents
  read and write.

Run it with ``uv run python -m pyramidElevatorApp.data.experimentGroups
<step>`` (``--help``). The agents' tasks are the skills in
``.claude/skills/`` (``exp-groups-pipeline`` first). Nothing here writes
to Supabase or Firebase: the GT goes in as each recording's local GT edit.
"""
from .grouping import ExperimentGroup, Member, groupRecordings
from .store import Building, GroupRecord, allGroups, groupOf, loadGroup

__all__ = [
    "ExperimentGroup", "Member", "groupRecordings",
    "GroupRecord", "Building", "allGroups", "groupOf", "loadGroup",
]
