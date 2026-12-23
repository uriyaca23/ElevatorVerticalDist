# CLAUDE.md — the data

## Where the experiments live

- **Supabase**: `shaft_sessions` (one row per experiment,
  with its `files` paths and `recording_settings`), `shaft_labels` (the GT
  rides: `start_ms`, `end_ms`, `type`, `height_diff_m`) and
  `shaft_session_review` (web-app approval / soft-delete). The old lab
  experiments were imported there too (`recording_settings.source ==
  "legacy_import"`, with their old `exp_name`).
- **Firebase Storage**, bucket `kepler-data-collection-skydex`: the sensor files.

## `dbFetching/` — where the data comes from

Two separate sources, each in its own folder:

- `dbFetchingExperiment/` — the experiments, for the visualizer (see,
  analyse and understand a recording, edit its GT). Supabase + Firebase,
  cached locally. Details below.
- `dbFetchProd/` — production: a real user's data, to run the app on.
  `api.py` has `fetchGps(userId, startMs, endMs)` and
  `fetchSensorData(userId, startMs, endMs)`, the only place production
  runs get data from. **Dummy for now**: experiment 529 (read through
  `dbFetchingExperiment`) for every user. To connect the real source,
  replace the two bodies, set `IS_DUMMY = False`, delete the dummy section;
  its keys go in a git-ignored `dbFetchProd/config.py`.
- `sensorData.py` — `SensorData` (a session's streams), used by both.

Import the source you mean (`from pyramidElevatorApp.data.dbFetching
import dbFetchingExperiment, dbFetchProd`); `dbFetching` itself only
exports `SensorData`.

### `dbFetchingExperiment/`

`remote.py` fetches (no cache), `storage.py` is the local storage (paths,
read, write; swap it with `setStorage`), `api.py` has the cache-or-fetch
getters (`getExperiments`, `getMetadata`, `getGt`, `getSensors` for
accelerometer / gyroscope / magnetometer / barometer, `getGps`, `getNmea`,
`getSensorData` for all six; all with `forceUpdate`), `loader.py` the
`for metaData, gt, sensorData in ExperimentLoader(): ...` loop;
`getGramushka` is the building's plan (a PDF in the bucket under
`web-assets/gramushka/`: one uploaded for the experiment in the web app,
else `recording_settings.gramushka_path`, shared by the building's
experiments and stored once). Local
copies go to `pyramidElevatorApp/data/localData/` (git-ignored;
`~/.pyramidElevatorApp/localData` when the package is installed;
`$ELEVATOR_LOCAL_DATA_DIR` moves it).

`isStoredLocally(id)` says whether an experiment's sensors are cached, and
`pushGt` writes an edited GT back to `shaft_labels`.

`config.py` hard-codes the keys (Supabase service-role key, Firebase service
account) and is **git-ignored: the repo is public, never commit it.** Being
git-ignored also keeps it out of the wheel. Only without it (an installed
package) does `remote.py` read `ELEVATOR_SUPABASE_URL`,
`ELEVATOR_SUPABASE_KEY`, `ELEVATOR_FIREBASE_BUCKET` and
`ELEVATOR_FIREBASE_SERVICE_ACCOUNT` (JSON or a path to it). The same keys are in
the Kepler Data Collection site's `.env.local` (Skydex repo, `keplerDataCollection/`).

## `uiData/` — the UI's data (what `pyramidElevatorApp/ui` shows)

Used only by `pyramidElevatorApp/ui` (and its tests in `tests/data`, `tests/ui`).

- `rides.py` — the library's session API (`analyzeSession`,
  `predictInterval`, `summarizeRides`) in epoch ms; `Ride` records.
- `sessions.py` — a session by target (an experiment, or a production
  run's entrance): its data (cached in memory), stored analyses, manual
  rides, GT suggestions, and its *segments*: the found rides with the
  user's deletes / edits applied (stored per analysis in
  `analysis/<segmentor>__<predictor>.edits.json`) plus the manual rides.
  `currentRun` gives a run's per-entrance counts from those.
- `gt.py` — local GT edits, `push` to Supabase, matching rides to the GT.
- `production/` — `runs.py` (GPS from `dbFetchProd` → `gps_stay` → house
  entrances → an analysis of each from ±20 min of `dbFetchProd` sensors;
  `findOrCreateRun` opens the stored run of the same request, and a new run
  takes the GPS / an entrance's sensors / its analysis from an earlier run
  of the user that has that window, fetching and computing only the rest —
  the same window, or one inside it for the real source; the dummy's and
  the real source's runs never share; `forceFetch` reuses nothing),
  `entranceMap.py` (the stay / movement / switch
  around each entrance for the run map, stored as `entranceMap.json`;
  worked out again for older runs), `timeline.py` (the run's stays and
  movements, what the run map shows with no entrance picked: stays by
  place, movement paths simplified; stored as `timeline.json`, worked out
  again for older runs; small however long the run, and each entrance
  keeps its own `gps.csv` window so its screen doesn't read the run's)
  and `report.py` + `reportFigures.py`
  (an entrance's Hebrew PDF report, from its segments as edited).
- `gramushka.py` — an experiment's gramushka (the section under its
  graphs): the *extraction* (the
  floors read off a plan: name, elevation, page; stored per PDF at
  `workspace/gramushka/<plan>.json`, written by the experiment-groups
  agents) and `floorWalk`, how the GT heights were made from it (from the
  start floor, the barometer's change at the temperature over each ride
  and between rides, level to level: medians of 2.5 s just outside each
  ride; snapped to the nearest floor; snaps over 1.5 m flagged).
  `experimentTemperature` is that temperature (the old lab experiments
  only; the rest have none). The old tables (`gramushka/<building>/gramushka.csv`)
  are in the iCloud backup below.
- `workspace.py` — where all of that is stored: `<local data folder>/workspace/`.

## `experimentGroups/` — one walk, several phones

Most experiments were recorded on 3–4 phones at once, so one walk is 3–4
rows of `shaft_sessions`. `experimentGroups` puts them together (different
phones overlapping by ≥ 50 % of the shorter recording) and works out, per
group:

- its position, from the phones' GPS;
- the temperature there and then, from the Open-Meteo archive;
- its building and the building's plan, found by agents;
- the plan's floors, read by agents;
- the GT for every recording.

The GT is the rides the phones' barometers agree on, walked over the floors
by `uiData.gramushka.floorWalk` (`check-floors` runs it without saving). It is saved as each recording's local GT
edit, and nothing goes to Supabase until it is pushed from the UI. Rides that
aren't the building's elevator (stairs, another building) are listed per group
with `skip-ride` and left out; two rides every phone's segmentor merged across
a short stop are listed with `split-ride` and cut in two (the `gt-review`
skill finds both); `levels` gives each phone's absolute floor
levels, to tell elevators apart.

How to run it:

- Command line: `uv run python -m pyramidElevatorApp.data.experimentGroups <step>`.
- State: `workspace/groups/`, `workspace/buildings/` and `workspace/weather/`.
- The agents' tasks are the skills in `.claude/skills/` (git-ignored, but
  `gt-review` is in the repo); start with `exp-groups-pipeline`.

`uiData.gramushka.experimentPlan` / `experimentGramushka` and the
experiments list use a group's plan, weather temperature and start floor
when there is one.

## Old backups

The pre-2026-12-01 local data (raw sensorLogs, `structuredData/`,
`gramushka/`, …) is in iCloud Drive:

```
/Users/eyal/Library/Mobile Documents/com~apple~CloudDocs/data research/ElevatorVerticalDist/
```

Nothing reads that layout any more. The real-data regression tests
(`tests/test_segmentor.py`, `tests/test_prediction.py`,
`tests/test_api_resampling.py`) read experiment 8 (the old
`RoyTurgeman_Haari3_SamsungGalaxyZFlip6_10-4-2026`) through `dbFetchingExperiment`
and skip when it can't be fetched.
