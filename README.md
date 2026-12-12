# ElevatorVerticalDist — Codebase Map

This document is the single source of truth for where things live in this
repository. It exists so that an LLM (or a human) dropped into any corner of
the codebase can orient quickly: what problem we're solving, which folder owns
which stage, and where to look for deeper context.

> **Project idea.** Estimate the vertical distance travelled by a passenger
> during an elevator ride using only the sensors on their phone
> (accelerometer always; barometer when available). The pipeline runs in two
> stages: **(1) segmentation** — slice a full sensor session into discrete
> `up` / `down` / `outside` ride intervals; **(2) prediction** — for each
> detected ride, predict the signed Δh (meters) with a calibrated 90 %
> confidence interval.

## Phase 3: kinematics estimator (merged from `main`)

We have recently added a **Kinematics-Based Estimator** that uses velocity-domain S-curve template matching. This represents a significant upgrade over the previous ZUPT-integration approach:
- **Sub-floor accuracy**: 0.15m median error on accepted rides.
- **Robustness**: 10x SNR boost via velocity-domain optimization.
- **Academic Grade**: Model-based confidence intervals (Cramer-Rao Bound).

Code: `src/algorithms/kinematics_estimator.py` + `src/algorithms/scurve_model.py`
(outside the `pyramidElevatorDist` package), evaluated by
`scripts/run_kinematics_evaluation.py`.
👉 **[READ THE KINEMATICS GUIDE HERE](docs/KINEMATICS_GUIDE.md)**

---

## Top-level layout

```
ElevatorVerticalDist/
├── pyramidElevatorDist/      # THE pip-installable algorithm library (self-contained)
├── pyramidElevatorApp/       # the app on top of it: the data layer + the Dash UI (same wheel)
├── src/                      # repo only: the evaluation harnesses
├── tests/                    # pytest suite (tests/package/ = synthetic, package-only)
├── web_data_collection/      # Shaft Lab: Next.js (Vercel) app to browse/label Skydex recordings (see web_data_collection/README.md)
├── docs/                     # LaTeX report + figures + reference PDFs
├── papers/                   # reference papers (elevator motion profiles, etc.)
├── pyproject.toml            # packaging config (+ the [all] / [gps] extras) + uv groups
├── uv.lock                   # exact pinned versions for the dev env (`uv sync`)
├── .python-version           # dev interpreter: Python 3.10
├── README.md                 # ← you are here
└── CLAUDE.md                 # LLM onboarding notes (project idea + setup)
```

**The dependency rule of this repo (one-way):** everything algorithmic lives
in `pyramidElevatorDist/` and never imports `pyramidElevatorApp` or `src.*`;
the app (`pyramidElevatorApp/`: the data layer and the UI) and the
evaluation harnesses (`src/`) import FROM the package.
`tests/package/test_no_src_leak.py` proves the package runs without either.

### Installing

`uv build --wheel` builds one wheel (hatchling) holding both packages; `src/`,
the tests and the docs stay in the repo.

| Command | Gets |
|---|---|
| `pip install pyramidElevatorDist` | the library + numpy, pandas, scipy, pydantic, pyyaml. The app's code is in the wheel too, but the UI needs `[all]`. |
| `pip install "pyramidElevatorDist[all]"` | + the app's libraries (dash, dash-ag-grid, plotly, matplotlib, python-bidi, reportlab, requests, google-cloud-storage) and the `pyramid-elevator-ui` command |
| `pip install "pyramidElevatorDist[all,gps]"` | + `gps-stay` from its git URL, which the production runs need. Its repo is private, so only with access to it. |

It isn't on PyPI, so the name comes with a source, e.g.
`pip install "pyramidElevatorDist[all] @ git+https://github.com/uriyaca23/ElevatorVerticalDist.git"`
or a built wheel's path.

Installed, the app keeps its local data in `~/.pyramidElevatorApp/localData`
(`$ELEVATOR_LOCAL_DATA_DIR` moves it) and reads the Supabase / Firebase keys
from `ELEVATOR_SUPABASE_URL`, `ELEVATOR_SUPABASE_KEY`,
`ELEVATOR_FIREBASE_BUCKET` and `ELEVATOR_FIREBASE_SERVICE_ACCOUNT` (the
service-account JSON or a path to it). Only fetching from and pushing to
Supabase / Firebase needs them. The wheel never holds the keys or the
local data: hatchling leaves out what git ignores, and
`tests/package/test_wheel.py` builds the wheel and checks.

In the repo, `uv sync --group ui` installs the same as `[all,gps]`, taking
`gps-stay` from the sibling checkout `../gps_stay`.

---

## `pyramidElevatorDist/` — the algorithm library

```
pyramidElevatorDist/
├── __init__.py            # public API (factories + configs + typed models + schemas + exceptions)
├── session.py             # analyzeSession (every ride + Δh + net height / floors),
│                          #   predictInterval (one marked interval, direction worked
│                          #   out when not given), summarizeRides, sessionOrigin
├── prediction/
│   └── algorithms/        # PredictionAlgorithm base + factory (the dispatcher),
│                          #   configTypes, barometer_only/, zupt_accel/,
│                          #   trapezoid_accel/ (each: hyperparameters.yaml; the
│                          #   accelerometer ones also calibration.json)
├── signal.py              # reconstructedSignal / displaySeries / barometricAltitude
├── metrics/               # IntervalPredictionMetrics, SegmentationMetrics (evaluation)
├── exceptions.py          # PyramidElevatorDistError taxonomy (actionable messages)
├── schemas.py             # FrameSchema + ACC/GYRO/MAG/PRS/… DataFrame schemas
├── _validation.py         # wrapper-entry validation helpers
├── types/                 # pydantic models: segmentation.py (SegmentorInput,
│                          #   SegmentorOutput), prediction.py (PredictionInput,
│                          #   PredictionOutput), session.py (RidePrediction,
│                          #   RideSummary, SessionAnalysis), common.py (base, Direction)
├── utils/                 # pure numpy/scipy helpers (accelerometer_utils, conformal,
│                          #   sensor_noise, signal_processing, trapezoid_template,
│                          #   trapezoid_fast, resampling, windows, hyperparameters,
│                          #   findPossibleHouseEntrance)
├── physics/               # barometric.py (ISA inversion) + reconstruct_az/ (accel+gyro
│                          #   world-frame a_z filters: Complementary, Mahony, Madgwick,
│                          #   Valenti, ESKF)
└── segmentation/
    └── algorithms/        # SegmentationAlgorithm base + factory (the dispatcher),
                           #   configTypes, barometer_only/ (pressure filter),
                           #   template_match/ (segmenter.py + check_grid_across_signal/
                           #   + pure fit_elevator_parameters primitives); each
                           #   algorithm has its own hyperparameters.yaml
```

**Public API — build, then call.** Each stage is an object built through its
factory from a config, then called:

```python
from pyramidElevatorDist import (
    SEGMENT_ALGORITHM_CONFIG, SegmentationAlgorithmFactory,
    PREDICT_ALGORITHM_CONFIG, PredictionAlgorithmFactory, PredictionInput,
)

segmentor = SegmentationAlgorithmFactory.from_config(
    SEGMENT_ALGORITHM_CONFIG(algorithm="acc_template_match"))
predictor = PredictionAlgorithmFactory.from_config(
    PREDICT_ALGORITHM_CONFIG(algorithm="trapezoid_accel"))

rides = segmentor.findSegmentsInData({"accelerometer": acc})
ride = segmentor.findSegmentInGivenInterval({"accelerometer": acc}, 12.0, 20.5)
out = predictor.predictSegment(PredictionInput(
    accelerometer=acc, start_time=rides[0].start_time,
    end_time=rides[0].end_time, direction=rides[0].direction))
```

Both stages take the **raw** sensor streams (any, even variable, sample
rate). How an algorithm prepares them — `resample_hz`, the orientation
`reconstruct` method, the `input_signal` it scores — is part of its own
`hyperparameters.yaml`, which holds the *deployed* settings (template match +
trapezoid: `a_mag_minus_g`, 50 Hz, no reconstruction). `overrides` on the
config replaces values for one build, e.g.
`overrides={"reconstruct": "Mahony"}`. The evaluation harnesses run the
research setup (`a_vert` at the native rate) through
`src/evaluation/research_settings.py`.

The methods accept typed input models (or mappings of their fields) holding
schema-validated DataFrames and return **typed pydantic models — never plain
dicts**. Malformed input raises a specific `pyramidElevatorDist.exceptions`
subclass whose message names the function, the parameter, the problem, and
the fix. The `hyperparameters.yaml` files and the committed conformal
`calibration.json` files travel inside the wheel and are resolved via
`Path(__file__).with_name(...)`.

---

## `pyramidElevatorApp/` and `src/` — the application layer

```
pyramidElevatorApp/    # in the wheel; its libraries come with the [all] extra
├── pipeline.py        # script: dbFetchingExperiment.getSensors → analyzeSession → print
│                      #   (parameters hard-coded at the top)
├── data/
│   ├── dbFetching/    # where the data comes from — two separate sources:
│   │   ├── dbFetchingExperiment/  # the experiments (the visualizer: see, analyse,
│   │   │                          #   edit the GT): Supabase + Firebase, cached in
│   │   │                          #   pyramidElevatorApp/data/localData/ (git-ignored)
│   │   ├── dbFetchProd/           # production: a real user's GPS + sensors
│   │   │                          #   (api.py: DUMMY for now, to be filled)
│   │   └── sensorData.py          # SensorData, a session's streams (both use it)
│   └── uiData/        # what the UI shows (used only by pyramidElevatorApp/ui):
│       ├── production/  # production runs: runs.py (dbFetchProd GPS →
│       │                #   house entrances → analysis of each), entranceMap.py
│       │                #   (the GPS around each entrance), timeline.py (the
│       │                #   run's stays and movements, for its map), report.py +
│       │                #   reportFigures.py (an entrance's Hebrew PDF)
│       ├── rides.py     # the library's session API in epoch ms (Ride records)
│       ├── sessions.py  # a session by target (experiment / entrance): data,
│       │                #   cached analyses, segments (found rides as edited
│       │                #   + manual ones), GT suggestions
│       ├── gt.py        # local GT edits, push to Supabase, matching rides to GT
│       ├── gramushka.py # the floors read off a building's plan (the extraction)
│       │                #   and the GT rides walked over them
│       └── workspace.py # the local store of runs / edits / analyses
└── ui/                # the Dash app (UI only): experiments + production runs → analysis screen

src/                   # repo only
├── evaluation/
│   ├── segmentation/  # stage-1 evaluation harness
│   ├── prediction/    # stage-2 evaluation & reporting
│   └── research_settings.py  # the a_vert / native-rate overrides every
│                             #   harness builds its algorithms with
```

The algorithm stages themselves (both stages' algorithms, `utils`,
`physics`) live in the `pyramidElevatorDist` package — see the section
above; the app and `src/` import them from the package. (The Tk prediction
editor, the pipeline-level evaluation and the segmentation research tooling
were removed; `pyramidElevatorApp/ui/` replaces the editors.) The evaluation harnesses read the dataset
through the old `src.data.loader`, so they won't run until the new data
layer exists.

### `pyramidElevatorApp/data/dbFetching/` — where the data comes from

Two separate sources, each in its own folder; import the one you mean
(`from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment,
dbFetchProd`). `sensorData.py` holds `SensorData`, which both use.

#### `dbFetchingExperiment/` — the experiments

What the experiment screens read: the UI is a visualizer there (see,
analyse, edit the GT). The experiments live in Supabase (`shaft_sessions`,
GT in `shaft_labels`) and their sensor files in the Firebase bucket
`nahori-shaft`.

- **`remote.py`** — fetch from Supabase / Firebase (no caching):
  `fetchExperiments`, `fetchGt`, `fetchSensors` (accelerometer, gyroscope,
  magnetometer, barometer), `fetchGps`, `fetchNmea`, `fetchGramushka` (the
  building's plan, a PDF: one uploaded for the experiment in the web app,
  else `recording_settings.gramushka_path`).
- **`storage.py`** — the local storage: paths (`experimentsKey`, `gtKey`,
  `sensorKey`, `gramushkaKey`), `read`, `write` (tables), `readBytes`,
  `writeBytes` (the PDFs). `LocalStorage` keeps CSVs under
  `pyramidElevatorApp/data/localData/` (`~/.pyramidElevatorApp/localData`
  when installed); another backend (S3, …) is a `Storage` subclass
  installed with `setStorage`.
- **`api.py`** — the getters: local copy if there is one, else fetch, store
  and return; `forceUpdate=True` refetches. `getExperiments`, `getMetadata`,
  `getGt`, `getSensors` (the four above), `getGps`, `getNmea`,
  `getSensorData` (all six in one `SensorData`), and `getGramushka` (the
  PDF, stored once per building).
- **`loader.py`** — `for metaData, gt, sensorData in ExperimentLoader(): ...`
- **`config.py`** — the Supabase / Firebase keys and table names,
  hard-coded. It is git-ignored (the repo is public) and never in the wheel,
  so a fresh clone needs a copy of it; only without it does `remote.py`
  read the `ELEVATOR_*` environment variables (`remote.KEY_ENV`).

The old loader and GT editor were deleted on 2026-12-01; the old local data
is backed up in iCloud (see `pyramidElevatorApp/data/CLAUDE.md`).

#### `dbFetchProd/` — production

What production runs read: a real user's data, to run the app on.
`api.py` has the contract — `fetchGps(userId, startMs, endMs)` (GPS fixes:
`timestamp_ms`, `latitude`, `longitude`, `accuracy`) and
`fetchSensorData(userId, startMs, endMs)` (a `SegmentorInput` of the four
phone sensors) — plus `sourceNote()` for the UI. Both are **dummies** for
now: they return experiment 529 (read through `dbFetchingExperiment`)
whatever the user. To connect the real source, replace their bodies, set
`IS_DUMMY = False` and delete the dummy section; keys go in a git-ignored
`dbFetchProd/config.py` (`pyramidElevatorApp/data/dbFetching/*/config.py`
is ignored and never in the wheel).

### `pyramidElevatorApp/ui/` — the Dash app

`uv run --group ui pyramid-elevator-ui` (or `python -m pyramidElevatorApp.ui`;
port 8050). The `ui` group is the `[all,gps]` extras: Dash, dash-ag-grid,
plotly, the PDF libraries, and `gps-stay`, an editable path dependency on the
sibling repo `../gps_stay` (it must be checked out there for `uv lock` /
`uv sync`; `pyramidElevatorApp/data/uiData/production` uses it).

`pyramidElevatorApp/ui/` is only the UI. Every result comes from
`pyramidElevatorApp/data/uiData/` (sessions, GT,
production runs, the workspace), which gets the algorithms from the
library (`analyzeSession`, `predictInterval`, `summarizeRides`, …).

- **Experiments** (`/experiments/<id>`) and **production runs**
  (`/production/<run>/<entrance>`) open the same analysis screen: the GPS map
  and the found / manual rides, GT and GT suggestions on the left; on the
  right the graphs picked with the chips above them (vertical acceleration,
  barometric altitude, accelerometer, gyroscope, magnetometer; the pick is
  remembered in the browser) on one time axis, one y axis each, the
  segments shaded and, once zoomed in, labelled with their Δh. Clicking a
  row zooms the graphs to the ride and the map to ±3 min, and fills **Ride
  detail** under the graphs: the template-match R² heatmaps over (W, f) of
  both lobes, the trapezoid fit over the vertical acceleration, and the
  best template R² along the trace (`pyramidElevatorApp.data.uiData.rides.rideDetail`). The graph
  bar picks what dragging does (Zoom / Pan / Mark segment) and moves and
  zooms time (◀ ▶ − +) and every y axis (− + Fit); scrolling zooms. In
  Mark segment a drag across the graphs marks an interval and opens a
  popup to approve it: its start and end can be typed there (a time of
  day, HH:MM:SS.mmm; Enter shows it on the graphs), then "Add segment"
  adds it as a manual segment with its Δh (direction auto / up / down),
  "Add to ground truth" (experiments) adds it to the GT table, "Cancel"
  drops it. **Segments** can be deleted (several at once with
  ctrl / cmd-click) and edited: "Edit" opens the popup with the segment's
  start and end, and "Save changes" predicts its Δh again. A found
  ride that was edited shows as `edited`; "Restore found" undoes
  every delete and edit of the found rides. The edits are kept per
  analysis (segmentor + predictor) next to it in the workspace. On a
  production entrance, "Download PDF report" builds its Hebrew report in
  the old Streamlit report's style (ReportLab, in `[all]`) from what
  the screen shows — the segmentor / predictor picked, with the deletes,
  edits and manual segments: a cover (details, tiles, the GPS around the
  entrance), the signal with the rides, a page per ride (every predictor's
  Δh, the template R², the trapezoid fit, the ZUPT trajectory).
- **Gramushka** (experiments, under the graphs): the building's plan (the
  PDF, served by the app at `/gramushka/<id>.pdf`) next to the floors read
  off it — name, elevation, page; clicking a floor opens its page — and the
  experiment's GT rides walked over them the way the GT heights were made:
  from the start floor, the barometer's change (at the experiment's
  temperature) over each ride and between rides, snapped to the nearest
  floor, far snaps flagged (`pyramidElevatorApp.data.uiData.gramushka`); a
  ride clicked there is shown on the graphs. It is walked again when the GT
  is saved. The floors are to be extracted again; until a building's
  extraction is stored (`workspace/gramushka/<plan>.json`), it shows the PDF
  and the GT rides from 0 m. The temperature recorded with an experiment
  (`recording_settings.temperature_c`, the old lab experiments only) is in
  the experiments list (°C) and, large, under its screen's Ground truth
  title; the altitude graph, the
  barometer predictor and the suggestions still assume 15 °C.
- **GT editing** (experiments only) is saved locally first; "Push to
  Supabase" replaces the experiment's rows in `shaft_labels`
  (`dbFetchingExperiment.pushGt`, refused once the experiment is approved). The
  suggestions are `pressure_filter` rides the GT lacks.
- **Production** — "+" takes a user id, a time span and an optional centre:
  GPS → `gps_stay` stays → `findPossibleHouseEntrance` → for each entrance,
  sensors ±20 min → `analyzeSession`. The fetch functions are in
  `pyramidElevatorApp/data/dbFetching/dbFetchProd/api.py` and are **dummies** (experiment 529 for
  every user). A run stores its data and results, and they are used before
  anything is fetched or computed again: "+" with the same request (user,
  times, centre) opens the stored run, and a new run takes the GPS, an
  entrance's sensors and its analysis from an earlier run of the user that
  has that window (`runs.findOrCreateRun`); "fetch and analyse again" in
  the popup makes a fresh run. The runs list (`/production`) searches by user id (any
  part of it, any case). A fetch can come back empty: each entrance keeps
  which streams its window got nothing of (`missing`, and `fetch_failed`;
  an older run gets them worked out from its stored files on load), and
  the UI tags it — "no sensor data" / "fetch failed" / "no accelerometer"
  in red (nothing can be found there), "no barometer" / "no gyroscope" /
  "no magnetometer" / "no GPS" in amber — on the run's entrance table, its
  map pins, the entrance screen and, counted, the runs list. A run's page (`/production/<run>`) lists its house entrances
  (arrival / departure) with how many elevator rides each has (as edited)
  and shows them on the map, over the run's stays and movements: every
  place it stayed at is a circle sized by the time spent there, every
  movement its simplified path coloured by time (light however long the
  run: no map layer draws more than `MAX_MAP_POINTS` points). A row or a
  pin shows only that entrance, like the gps_stay UI's entrance tab (the
  movement into / out of it, the stay's fixes and hull, the switch point;
  each layer can be turned off). "only
  entrances with elevator rides" hides the rest; "Open analysis" (or a
  double-click) opens the entrance's analysis screen, where its PDF report
  is.
- **Files:** `layout.py` (pages), `callbacks.py` (what each click does),
  `figures.py` (sensor, ride-detail and floor-walk graphs), `assets/graphControls.js` (the graph bar buttons), `get_real_world_map.py` (only `get_real_world_map`: where the map comes from — swap the map source there), `mapDrawing.py` (`addPoints` / `addLines` / `clickedPoints`: drawing on the map and reading its clicks), `mapLayers.py` (what the maps show, drawn only through those two),
  `tables.py` (table rows), `times.py` (local time), `configTypes.py`
  (display settings). Runs, analyses, manual rides and GT edits are stored
  under `<local data folder>/workspace/`.

### `pyramidElevatorDist/physics/`

- **`barometric.py`** — ISA pressure → altitude inversion (`pressure_to_altitude`).
  Used by the barometer-only segmenter and predictor.
- **`reconstruct_az/`** — accel+gyro orientation-fusion filters producing the
  world-frame vertical acceleration (`reconstruct_az`, `RECONSTRUCT_CHOICES`).

### `pyramidElevatorDist/utils/` — reusable, stage-agnostic helpers

Plain-numpy utilities that segmentation, prediction, and dataset-cleanup
share. If it has no dependency on either stage's data types, it lives here.

- **`accelerometer_utils.py`** — gravity estimation
  (`estimate_gravity_stationary`), vertical-accel projection
  (`vertical_accel_projected`, `vertical_accel_magnitude`) and ZUPT
  double-integration (`zupt_integrate`).
- **`signal_processing.py`** — general-purpose `butter_lowpass` (filtfilt,
  order-2, 3 Hz default).
- **`conformal.py`** — `ConformalCalibrator`: split-conformal multiplier on
  `|err|/σ` scores; used by the accelerometer predictors to calibrate their
  theoretical σ into a 90 %-coverage CI.
- **`sensor_noise.py`** — `accel_noise_sigma(fs_hz)`: the generic
  accelerometer white-noise σ the prediction noise models use (one value
  for every phone).
- **`trapezoid_template.py` / `trapezoid_fast.py`** — trapezoid kernel +
  matched-filter primitives (single-template, and the (W, f) bank scored at
  sparse peak indices).
- **`resampling.py`** — gap-aware resampler onto a uniform rate
  (`resample_frame`).
- **`windows.py`** — cut a ride window and its stationary pre/post windows
  out of a timestamped frame (`slice_window`, `stationary_windows`).
- **`hyperparameters.py`** — read and validate the YAML hyperparameter
  files (`read_hyperparameters`, `load_hyperparameters`).
- **`findPossibleHouseEntrance.py`** — parses the output of GPS stay
  detection into the stay↔movement switch timestamps, optionally only those
  within a radius of one lat/lon. Candidate moments the user entered or left
  a building, so the elevator pipeline can run around them instead of
  continuously. Reads the segmentation structurally: nothing here imports or
  depends on the GPS stay package.

### Segmentation — stage 1

Algorithm core — `pyramidElevatorDist/segmentation/algorithms/`:

```
segmentation/algorithms/
├── configTypes.py        # Pydantic configs: SEGMENT_ALGORITHM_CONFIG,
│                         # SegmentAlgorithm enum, PressureFilterConfig,
│                         # TemplateMatchConfig (fields only, no defaults)
├── base.py               # SegmentationAlgorithm interface (verifyInput,
│                         # findSegmentsInData, findSegmentInGivenInterval,
│                         # detect)
├── factory.py            # SegmentationAlgorithmFactory (register / get /
│                         # create / from_config) — the stage's dispatcher
├── barometer_only/
│   ├── pressure_filter.py        # PressureFilterSegmenter (raw prs → ISA altitude)
│   ├── height_segmentation.py    # HeightSegmenter (the velocity filter)
│   └── hyperparameters.yaml
└── accelerometer_only/
    └── template_match/           # the trapezoid pulse-pair detector
        ├── segmenter.py          # TemplateMatchSegmenter (resample, reconstruct,
        │                         # detect, interval fit, graph data)
        ├── hyperparameters.yaml
        ├── fit_elevator_parameters/common.py  # pure fit primitives
        └── check_grid_across_signal/
            ├── detect.py         # stage 1–4: R² + |A| peak-pick,
            │                     # same-sign NMS — THIS is the active
            │                     # detector.
            └── pair_filter.py    # stage 5–6: shared-shape joint fit,
                                  # greedy pair resolver
```

Each algorithm subclasses `SegmentationAlgorithm`, registers itself with
`@SegmentationAlgorithmFactory.register(SegmentAlgorithm.X)`, and loads its
`hyperparameters.yaml`. The pressure filter cannot fit a hand-marked
interval (`findSegmentInGivenInterval` raises `NotImplementedError`).

The evaluation metrics live in `pyramidElevatorDist/metrics/`.
Application side: `src/evaluation/segmentation/` (evaluator, plots,
`python -m src.evaluation.segmentation ...` CLI).

**Research API**: `segmentor.detect(data)` → DataFrame with
`start_ci`, `end_ci`, `duration`, `type`, `probability_ci` (exit-validated
against `SEGMENTS_TABLE_SCHEMA`). The `data` frame depends on the
algorithm: the raw accelerometer for template match, an altitude series for
the pressure filter (see each algorithm's `_detect`).

### Prediction — stage 2

Algorithm core — `pyramidElevatorDist/prediction/algorithms/`:

```
prediction/algorithms/
├── configTypes.py        # PREDICT_ALGORITHM_CONFIG, PredictAlgorithm,
│                         # BarometerHeightDiffConfig, ZuptAccelConfig,
│                         # TrapezoidAccelConfig (fields only, no defaults)
├── base.py               # PredictionAlgorithm interface (verifyInput,
│                         # predictSegment, predictWindow), CalibrationSample
├── factory.py            # PredictionAlgorithmFactory (register / get /
│                         # create / from_config) — the stage's dispatcher
├── barometer_only/
│   ├── height_difference.py  # BarometerHeightDiffEstimator
│   └── hyperparameters.yaml
└── accelerometer_only/
    ├── zupt_accel/
    │   ├── estimator.py     # ZuptAccelEstimator (+ calibration.json)
    │   ├── hyperparameters.yaml
    │   ├── quality.py       # quality filter (gravity drift, peaks, ...)
    │   └── theoretical_ci.py  # σ_pos = σ_a · dt² · √(N³/12) noise model
    └── trapezoid_accel/
        ├── estimator.py     # TrapezoidAccelEstimator (+ calibration.json)
        ├── hyperparameters.yaml
        ├── pulse_pair.py    # shared-shape trapezoid pulse-pair fitter
        └── quality.py
```

Each algorithm subclasses `PredictionAlgorithm`, registers itself with
`@PredictionAlgorithmFactory.register(PredictAlgorithm.X)`, and loads its
`hyperparameters.yaml` (validated against its config model). A new algorithm
is a new enum value, a new module with the decorated class, a YAML file next
to it, and an import in `prediction/algorithms/__init__.py`.

Application side: `src/evaluation/prediction/` — per-experiment inference
loop (`runner.py`), GT dataset iterator (`dataset.py`), metrics, figures,
report assembly, and the `python -m src.evaluation.prediction.evaluateOnData`
CLI (with `--calibrate` to refresh the committed conformal calibrations).

**Research API**:
`PredictionAlgorithmFactory.from_config(config).predictWindow(ride, pre=, post=)`
→ `PredictionOutput` with `direction`, `height_m`, `ci_m`, `score`,
`accepted`, `reject_reason`, `sigma_m`, `additional_graph_data`.
Accelerometer algorithms need `pre`/`post` (stationary windows around the
ride) for gravity calibration; the barometer algorithm ignores them. The
typed `predictor.predictSegment(PredictionInput)` cuts those windows itself
from the whole session; a failure inside the algorithm comes back as a
rejected output (`accepted=False`), while bad input raises.

---

## Conventions worth knowing

### Config modules are named `configTypes.py`

`segmentation/algorithms/configTypes.py` and
`prediction/algorithms/configTypes.py` hold the Pydantic config models
(was previously `class.py`, renamed because `class` is a reserved keyword
and forced `importlib.import_module` hacks). Each stage has one top-level
config (`SEGMENT_ALGORITHM_CONFIG` / `PREDICT_ALGORITHM_CONFIG`) that
selects an algorithm enum and holds hyperparameter overrides merged on top
of that algorithm's `hyperparameters.yaml` — nothing else. The config models
declare the fields but carry no defaults: the YAML in each algorithm's
folder is the single source of the values, including how it prepares its
raw input.

### Dispatcher pattern

Each stage has one factory that reads its config's `algorithm` enum and
builds the right algorithm implementation:
- `pyramidElevatorDist/segmentation/algorithms/factory.py` →
  `SegmentationAlgorithmFactory.from_config(config)`; call its
  `findSegmentsInData(...)` / `findSegmentInGivenInterval(...)` / `detect(...)`.
- `pyramidElevatorDist/prediction/algorithms/factory.py` →
  `PredictionAlgorithmFactory.from_config(config)`; call its
  `predictSegment(...)` / `predictWindow(...)`.

Callers never instantiate algorithm classes directly.

### Algorithm-specific vs. reusable

Inside each stage, algorithms are grouped by the sensor modality they
depend on: `barometer_only/` for pressure-based algorithms,
`accelerometer_only/` for accelerometer-based ones. Anything that *isn't*
specific to one algorithm — signal processing, gravity math, conformal
calibration, accelerometer noise — lives in `pyramidElevatorDist/utils/`.

### One-way imports

`pyramidElevatorDist` never imports `pyramidElevatorApp` or `src.*` —
enforced by `tests/package/test_no_src_leak.py`. The app and `src/` freely
import the package.

### Outputs are CI-valued

Segmentation emits `(lo, hi)` tuples for `start_ci`, `end_ci`,
`probability_ci`. Prediction emits a scalar `height_m` plus a scalar
`ci_m` (half-width). When the algorithm is deterministic, the CIs collapse to
zero-width tuples — downstream code must not assume the interval is
non-empty.

---

## Entry points cheat-sheet

| Need to… | Use |
|---|---|
| Detect rides (public API) | `SegmentationAlgorithmFactory.from_config(SEGMENT_ALGORITHM_CONFIG(algorithm=...)).findSegmentsInData({"accelerometer": acc})` |
| Fit a hand-marked interval | `segmentor.findSegmentInGivenInterval(data, start_time, end_time)` |
| Experiments, GT, sensor data | `pyramidElevatorApp.data.dbFetching.dbFetchingExperiment`: `getExperiments()`, `getGt(id)`, `getSensors(id)` (the four phone sensors, ready for the library), `getSensorData(id)`, `ExperimentLoader()` |
| A production user's data | `pyramidElevatorApp.data.dbFetching.dbFetchProd`: `fetchGps(userId, startMs, endMs)`, `fetchSensorData(userId, startMs, endMs)` (dummy for now) |
| Browse / analyse / label in a UI | `uv run --group ui pyramid-elevator-ui` (installed: `pyramid-elevator-ui`) → http://127.0.0.1:8050 |
| Fetch → segment → predict → print | edit the parameters at the top of `pyramidElevatorApp/pipeline.py`, then `python -m pyramidElevatorApp.pipeline` |
| Every ride of a session + net Δh / floors | `analyzeSession(data, segmentor, predictor)` (built algorithms) |
| Δh of a hand-marked interval | `predictInterval(data, start_time, end_time, predictor, direction=None)` |
| Predict Δh of a ride (public API) | `PredictionAlgorithmFactory.from_config(PREDICT_ALGORITHM_CONFIG(algorithm=...)).predictSegment(PredictionInput(...))` |
| Segment a session (research table) | `segmentor.detect(data)` |
| Predict Δh of a cut window (research) | `predictor.predictWindow(ride, pre=pre, post=post)` |
| Sweep segmentation hyperparams | `src.evaluation.segmentation.sweep_hyperparameters(...)` (needs the new data layer) |
| Evaluate a segmentation config | `src.evaluation.segmentation.evaluate_algorithm(...)` (needs the new data layer) |
| Run the prediction evaluation | `python -m src.evaluation.prediction.evaluateOnData` (needs the new data layer) |
| Build the wheel | `uv build --wheel` (library + app; see [Installing](#installing)) |

---

## Where to look for deeper docs

- `pyramidElevatorDist/segmentation/algorithms/accelerometer_only/template_match/check_grid_across_signal/README.md`
  — the active detector's state-dict schema.
- `pyramidElevatorDist/metrics/METRICS.md` — metric definitions.

---

## Triangle vs Trapezoid rides — the short-ride extension

The shared-shape pair-fit described above covers long rides, where the
cabin reaches `v_max` and the acceleration trace has two clearly
separated lobes. Short rides (typically `|Δh| ≲ 3 m`) never reach
`v_max`, so the velocity profile is triangular and the two acceleration
lobes **touch** at the peak-velocity instant. Fitting those rides with
the unconstrained pair-fit is ill-posed (the centre-to-centre spacing
`Δt_c` becomes degenerate at `Δt_c = 2W`), which historically showed up
as either silent under-coverage in the 0-3 m bin or a blanket
`lobes_overlapping` rejection that threw away legitimate data.

### The fix: dual fit with a joined-pulse branch

For every segment we run both of

1. the **pair fit** (`fit_shared_shape_pair`, 5 free parameters,
   `Δt_c` free),
2. the **joined-pulse fit** (`fit_joined_pulse`, 4 free parameters,
   `Δt_c = 2W` forced, bipolar template of width `4W`).

and pick between them on joint R² with an Occam tiebreak in the
overlap regime (`Δt_c / 2W < 1.15`). The joined regime has a
constraint-aware height formula and σ — see
[`trapezoid_accel/pulse_pair.py`](pyramidElevatorDist/prediction/algorithms/accelerometer_only/trapezoid_accel/pulse_pair.py):

```
Δh = 2·s·A·W²·(1+f)

σ_Δh² = (2W²(1+f))²·σ_A² + (4AW(1+f))²·σ_W² + (2AW²)²·σ_f²

σ_A² = σ_a_eff² / ⟨τ_joined, τ_joined⟩   where ⟨τ_joined, τ_joined⟩ = 2·⟨τ, τ⟩
```

The time-of-arrival parameter `t_mid` drops out of the σ sum because
`Δh` is shift-invariant in the joined model. No drift multiplier, no
`k_rel|Δh|` term — same design decisions as the unconstrained pair
σ model (see the "Why the trapezoid CI is not the ZUPT CI"
subsection in the paper).

When both fits end up with R² below `zupt_fallback_r2 = 0.20`, the
estimator falls back to an inline ZUPT double-integration
displacement with a `zupt_fallback_both_fits_failed` reject label —
the segment is recorded but excluded from conformal calibration.

Result on the 0-3 m bin: from 7 → **23 accepted segments at 100 %
coverage** on train (18 of them fit via the joined branch). Test-set
median CI half-width on filter-accepted segments drops from ±3.14 m
to **±1.16 m**. See
[`docs/latex/figures/triangle_vs_trapezoid.png`](docs/latex/figures/triangle_vs_trapezoid.png)
for a juxtaposed pair of real rides; the per-segment dumps live in
[`docs/examples/triangles/`](docs/examples/triangles/) and
[`docs/examples/trapezoids/`](docs/examples/trapezoids/).

### Generalising the distinction

**Detection.** The whole-signal detector currently scans a single-lobe
template bank and uses a pair-filter to assemble rides from detected
lobes. A short-ride produces either zero or two noisy lobe hits that
the pair-filter has to rescue. Extending the bank with a second
family — the joined bipolar template
`τ_{W,f}(t-W) − τ_{W,f}(t+W)` (already shipping as `joined_kernel`
in `pulse_pair.py`) — lets the detector emit each short ride as a
single candidate that doesn't need pair filtering. The two banks
share the `(W,f)` grid, so runtime cost is one extra convolution
per template pair; expected recall gain on short rides is significant.

**Segmentation.** On sessions without a barometer, the segmenter has
no notion of ride shape today. Running both a pair-fit score and a
joined-fit score per candidate segment, and labelling each segment
with its regime, gives

* a physically-grounded duration floor `T_ride ≥ 4·W_min_physical`
  for triangle rides (replacing the hand-tuned `min_duration_sec`),
* a binary regime label that the prediction stage consumes directly
  instead of re-deciding.

The two-stage pipeline becomes regime-aware end-to-end rather than
only at the prediction stage.

All the code, derivations, evaluation numbers, and visual examples
live alongside the main pipeline — no separate extension module.
