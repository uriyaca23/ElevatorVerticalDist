"""The experiment groups' command line.

    uv run python -m pyramidElevatorApp.data.experimentGroups <step> [options]

Steps (each can be run again; done groups are skipped unless --redo):

    group                          group the recordings (all)
    locate                         positions, neighbours, sites
    weather                        temperatures
    gt                             the GT (groups whose building's floors are extracted)
    status                         every group's steps and flags
    sites                          the sites and their groups
    site-input SITE                the locate agent's input (JSON)
    heights                        the barometer rides of --building / --group (JSON)
    levels                         each phone's floor levels (absolute altitude) around
                                   every ride of --site / --group: tells elevators apart (JSON)
    skip-ride HH:MM:SS             leave a ride of --group out of the GT (--reason: stairs,
                                   another building, ...); run gt --redo after
    split-ride AT_MS               cut a ride of --group in two at a stop every phone's
                                   segmentor merged: AT_MS is the stop's middle (epoch ms) on
                                   recording --experiment's clock, --stop its length in s
                                   (default 4), --reason why; run gt --redo after
    start-floor FLOOR              give --group's start floor by hand (--reason; "" clears
                                   it); run gt --redo after
    check-floors [FILE]            how the floors (FILE: an extraction JSON, else the
                                   building's stored one) fit the rides of --building (JSON)
    save-building FILE             store a building JSON (the agents' output)
    save-extraction FILE           store a plan's floors JSON (--building B)
    runlog                         the run log's last lines
    push                           WRITES TO THE CLOUD: every walk, building, plan PDF
                                   and its floors to Supabase / Firebase (the Shaft Lab
                                   web app's shaft_groups tables); updates rows already
                                   there. The GT goes separately (the UI's Push).

--group G / --site S / --building B limit a step to those groups.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from . import pipeline, store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experimentGroups", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step")
    parser.add_argument("file", nargs="?")
    parser.add_argument("--group")
    parser.add_argument("--site")
    parser.add_argument("--building")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--relative", action="store_true",
                        help="gt: also groups without floors (heights not snapped)")
    parser.add_argument("--tail", type=int, default=40)
    parser.add_argument("--reason", help="skip-ride / split-ride / start-floor: why")
    parser.add_argument("--experiment", type=int, help="split-ride: the recording AT_MS is on")
    parser.add_argument("--stop", type=float, default=4.0, help="split-ride: the stop's length (s)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 60)

    if args.step == "group":
        records = pipeline.runGroup()
        sizes = pd.Series([len(r.group.members) for r in records]).value_counts().sort_index()
        print(f"{len(records)} groups; phones per group: {sizes.to_dict()}")
        return 0

    records = store.allGroups()
    if not records:
        print("no groups yet: run the group step first", file=sys.stderr)
        return 1
    chosen = pipeline.select(records, group=args.group, site=args.site, building=args.building)

    if args.step == "locate":
        pipeline.runLocate(records if not (args.group or args.site or args.building) else chosen,
                           redo=args.redo)
        table = pipeline.statusTable(store.allGroups())
        print(table["locate"].value_counts().to_string())
        print(f"{table['site'].nunique()} sites")
    elif args.step == "weather":
        pipeline.runWeather(chosen, redo=args.redo, all_=records)
        print(pipeline.statusTable(store.allGroups())["weather"].value_counts().to_string())
    elif args.step == "gt":
        pipeline.runGt(chosen, redo=args.redo, relative=args.relative)
        for r in pipeline.select(store.allGroups(), group=args.group, site=args.site,
                                 building=args.building):
            print(r.id, r.status.get("gt"), "|", r.log[-1] if r.log else "")
    elif args.step == "status":
        print(pipeline.statusTable(chosen).to_string(index=False))
    elif args.step == "sites":
        sites = store.loadSites()
        rows = [{"site": k, "lat": v["lat"], "lon": v["lon"], "groups": len(v["groups"]),
                 "first": min(v["groups"])[1:9], "last": max(v["groups"])[1:9]}
                for k, v in sites.items()]
        print(pd.DataFrame(rows).sort_values("groups", ascending=False).to_string(index=False))
    elif args.step == "site-input":
        print(json.dumps(pipeline.siteInput(args.file, records), ensure_ascii=False, indent=1))
    elif args.step == "heights":
        print(json.dumps(pipeline.rideHeights(chosen), ensure_ascii=False, indent=1))
    elif args.step == "skip-ride":
        if not args.group or not args.file or not args.reason:
            parser.error("skip-ride HH:MM:SS --group G --reason TEXT")
        record = pipeline.addSkipRide(args.group, args.file, args.reason)
        print(f"{record.id}: the GT leaves out " +
              "; ".join(f"{k.at} ({k.reason})" for k in record.skip_rides))
    elif args.step == "split-ride":
        if not args.group or not args.file or args.experiment is None or not args.reason:
            parser.error("split-ride AT_MS --group G --experiment E --reason TEXT [--stop S]")
        record = pipeline.addSplitRide(args.group, int(args.file), args.experiment,
                                       args.reason, args.stop)
        print(f"{record.id}: the GT splits " +
              "; ".join(f"{k.at} ({k.reason})" for k in record.split_rides))
    elif args.step == "start-floor":
        if not args.group or args.file is None or not args.reason:
            parser.error('start-floor FLOOR --group G --reason TEXT  (FLOOR "" clears it)')
        record = pipeline.setStartFloor(args.group, args.file, args.reason)
        print(f"{record.id}: start floor {record.start_floor or '(inferred)'}")
    elif args.step == "levels":
        print(json.dumps(pipeline.elevatorLevels(chosen), ensure_ascii=False, indent=1))
    elif args.step == "check-floors":
        from pyramidElevatorApp.data.uiData.gramushka import Extraction, loadExtraction
        if args.file:
            with open(args.file, encoding="utf-8") as f:
                extraction = Extraction.model_validate(json.load(f))
        else:
            building = store.loadBuilding(args.building or "")
            extraction = loadExtraction(building.plan) if building and building.plan else None
            if extraction is None:
                parser.error("no floors: give an extraction FILE, or --building with stored floors")
        print(json.dumps(pipeline.checkFloors(chosen, extraction), ensure_ascii=False, indent=1))
    elif args.step == "save-building":
        with open(args.file, encoding="utf-8") as f:
            building = pipeline.saveBuildingJson(json.load(f))
        print(f"stored building {building.id} ({len(building.groups)} groups)")
    elif args.step == "save-extraction":
        with open(args.file, encoding="utf-8") as f:
            extraction = pipeline.saveExtractionJson(json.load(f), args.building)
        print(f"stored {len(extraction.floors)} floors of {extraction.pdf}")
    elif args.step == "push":
        from .push import pushAll
        counts = pushAll(records, store.allBuildings())
        print(json.dumps(counts))
    elif args.step == "runlog":
        for line in store.readRunLog()[-args.tail:]:
            print(json.dumps(line, ensure_ascii=False))
    else:
        parser.error(f"unknown step {args.step!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
