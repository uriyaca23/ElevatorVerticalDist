# CLAUDE.md — Working notes for the assistant

## Read this first

The canonical codebase map is **[README.md](./README.md)** at the project
root. Consult it before suggesting any file-layout change or writing new
code. Sub-directories have their own READMEs (listed at the bottom of the
root README); prefer those when you need deep context on one stage.

## What this project is

This is a research codebase for **estimating how far an elevator travelled
vertically during a ride, using only the sensors on a passenger's phone**.
End-to-end it is two stages:

1. **Segmentation** (`pyramidElevatorDist/segmentation/`) — take a
   continuous sensor session and slice it into discrete ride intervals
   tagged `up` / `down` / `outside`. The active detector is a
   matched-filter over trapezoid pulse-pair templates (accelerometer-only).
   A pressure-filter fallback runs on phones with a barometer, mostly as a
   ground-truth source.
2. **Prediction** (`pyramidElevatorDist/prediction/`) — for each detected
   ride, predict the signed Δh in meters with a calibrated 90 % confidence
   interval. Three algorithms: barometric-height-difference (ISA
   inversion), ZUPT double-integration, and a trapezoid-pulse-pair
   accelerometer fit.

Both stages share the same shape: a Pydantic config
(`SEGMENT_ALGORITHM_CONFIG` / `PREDICT_ALGORITHM_CONFIG`: an `algorithm` plus
`overrides`) selects one of several algorithms, and the stage's factory
builds it — `SegmentationAlgorithmFactory.from_config(config)` /
`PredictionAlgorithmFactory.from_config(config)`. Each algorithm's
hyperparameter values live in a `hyperparameters.yaml` next to it (the
config models declare the fields, with no defaults), including how it
prepares the raw data: `input_signal`, `resample_hz` and the orientation
`reconstruct` method. The YAMLs hold the deployed settings; the evaluation
harnesses override them with the research setup (`a_vert`, native rate) via
`src/evaluation/research_settings.py`. Reusable, stage-agnostic helpers live
in `pyramidElevatorDist/utils/`; the evaluation metrics live in
`pyramidElevatorDist/metrics/`.

The public API is the built objects' methods: `segmentor.findSegmentsInData`
/ `segmentor.findSegmentInGivenInterval` (`SegmentorInput` →
`SegmentorOutput`) and `predictor.predictSegment` (`PredictionInput` →
`PredictionOutput`). Both take the raw sensor streams. The research
methods are `segmentor.detect` (ride table) and `predictor.predictWindow`
(pre-cut windows). On top of them, `pyramidElevatorDist/session.py` has
`analyzeSession` (every ride + Δh + net height / floors), `predictInterval`
(one marked interval; works out the direction when not given),
`summarizeRides` and `sessionOrigin`. The library reads no data itself:
the sensor data comes from the app's `pyramidElevatorApp/data/dbFetching/`,
which has two separate sources: `dbFetchingExperiment/` (the experiments,
for the visualizer: see, analyse, edit the GT; `getSensors(experimentId)`)
and `dbFetchProd/` (a real production user's data; `fetchGps` /
`fetchSensorData`, dummy for now). `pyramidElevatorApp/pipeline.py` chains
`dbFetchingExperiment.getSensors` → `analyzeSession` → print.

**Layout rule (one-way imports):** all algorithm code lives in the
pip-installable `pyramidElevatorDist/` package, which must never import
`pyramidElevatorApp` or `src.*`. The app `pyramidElevatorApp/` (the data
layer in `pyramidElevatorApp/data/`, the Dash UI in `pyramidElevatorApp/ui/`)
and the evaluation harnesses in `src/evaluation/` import FROM the package.
`pyramidElevatorApp/ui/` holds UI code only: its data comes from
`pyramidElevatorApp/data/` and its algorithms from the package's API — no
logic in the UI. `tests/package/test_no_src_leak.py` verifies the package
runs without either.

**Packaging:** the root `pyproject.toml` (hatchling) builds one wheel with
both packages (`uv build --wheel`); `src/`, tests and docs stay repo-only.
`pip install pyramidElevatorDist` brings the library's 5 dependencies;
`[all]` adds the app's (dash, plotly, matplotlib, reportlab, requests,
google-cloud-storage, …) and the `pyramid-elevator-ui` command; `[gps]` adds
`gps-stay` from its private git repo. The uv `ui` group is `[all,gps]`, with
`gps-stay` from `../gps_stay`. Hatchling leaves out everything git ignores,
so the keys (`pyramidElevatorApp/data/dbFetching/*/config.py`) and the local
data never go into a wheel; `tests/package/test_wheel.py` builds it and
checks. Keep it that way: a secret or data file must be git-ignored.

Ground truth comes from the barometer when the phone has one (PRS sensor →
ISA altitude → labelled ride intervals). Experiments without a barometer
use hand-labelled intervals. The experiments live in Supabase
(`shaft_sessions`, GT rides in `shaft_labels`) and the Firebase bucket
`kepler-data-collection-skydex`; `pyramidElevatorApp/data/dbFetching/dbFetchingExperiment/` fetches them and
caches them in `pyramidElevatorApp/data/localData/` (see
`pyramidElevatorApp/data/CLAUDE.md`). The evaluation harnesses read the
experiments through `src/evaluation/experiments.py`, an adapter on
`dbFetchingExperiment`; `--deployed` runs each algorithm with its
`hyperparameters.yaml` instead of the research settings.

## Setup

The environment is managed by [uv](https://docs.astral.sh/uv/) and runs on
**Python 3.10** (pinned in `.python-version`). `uv.lock` pins the exact
version of every dependency.

```bash
uv sync                      # create/update .venv/ from uv.lock
uv run <command>             # run inside .venv without activating it
source .venv/bin/activate    # …or activate it the usual way
```

`venv-old-apple-py39/` is an archived Python 3.9 environment kept for
reference — do not use it.

Dependencies are declared in `pyproject.toml`. `[project.dependencies]` is
the package runtime (`numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`,
`pydantic>=2.0`); the package itself supports any Python >= 3.10. Everything
else the repo uses is in the `dev` dependency group, which `uv sync`
installs by default. After changing either, run `uv lock` and commit
`uv.lock`. On 3.10 the lock resolves numpy 2.2.x, pandas 2.3.x, scipy 1.15.x
and scikit-learn 1.7.x, because newer releases need Python 3.11+.

The main dev-group dependencies:

- `matplotlib>=3.7` — plotting (always `matplotlib.use("Agg")` in headless
  paths; see `src/evaluation/segmentation/plots.py` for the pattern).
  Deliberately NOT a package dependency — nothing in
  `pyramidElevatorDist/` imports it.
- `pydantic>=2.0` — config models in both `configTypes.py` modules and the
  public typed API. Use `model_copy(update={...})` to clone a config with
  overrides (this is what `sweep_hyperparameters` does).
- `scikit-learn>=1.3` — only used for small bits inside the pipelines.
- `openpyxl>=3.1` — reading/writing the legacy Excel GT caches.
- `python-docx>=1.0` — report generation.
- `pytest>=7.0` — test runner.
- `build>=1.0` — wheel build (`python -m build`; `uv build --wheel` does the same).

## How to run things

All commands assume `cwd = project root` and `source .venv/bin/activate`
(or prefix them with `uv run`).

| Task | Command |
|---|---|
| Run segmentation evaluation | `python -m src.evaluation.segmentation --algorithm pressure_filter --out-dir elevator_reports/seg_eval` |
| Sweep segmentation hyperparams | `python -m src.evaluation.segmentation --sweep grid.json --out-csv sweep.csv` |
| Prediction evaluation | `python -m src.evaluation.prediction.evaluateOnData` |
| Fetch → segment → predict one experiment | `python -m pyramidElevatorApp.pipeline` (parameters hard-coded at the top of the file) |
| Run the Dash UI (`pyramidElevatorApp/ui/`) | `uv run --group ui pyramid-elevator-ui` (needs `../gps_stay`) |
| Run the test suite | `pytest` (the real-data tests read experiment 8 through `dbFetchingExperiment`, from the local copy or else Supabase / Firebase, and skip when it can't be fetched) |
| Build the wheel | `uv build --wheel` (library + app; `tests/package/test_wheel.py` checks it) |

## House rules when editing this repo

- **Never import `pyramidElevatorApp` or `src.*` from inside
  `pyramidElevatorDist/`.** The package must stay self-contained
  (`tests/package/test_no_src_leak.py` asserts it). The app and `src/` may
  import the package freely.
- **Never put reusable signal processing in a stage folder.** If something
  works on bare numpy arrays and has no dependency on prediction/segmentation
  types, it belongs in `pyramidElevatorDist/utils/`.
- **Respect the dispatcher pattern.** New algorithms get a new enum value
  in the stage's `configTypes.py` + a new implementation module, wired
  through `SegmentationAlgorithmFactory` / `PredictionAlgorithmFactory`. An
  algorithm subclasses its stage's base (`SegmentationAlgorithm` in
  `segmentation/algorithms/base.py`, `PredictionAlgorithm` in
  `prediction/algorithms/base.py`), registers with
  `@<Stage>AlgorithmFactory.register(...)`, and ships a
  `hyperparameters.yaml` next to its code. Callers build algorithms through
  the factory and should not import algorithm classes directly unless
  they're writing stage-internal code.
- **Config files are `configTypes.py`, not `class.py`.** `class` is a
  reserved keyword and forced `importlib.import_module` hacks; the rename
  is intentional.
- **Algorithm-specific data types stay with the algorithm.** For example
  `CalibrationSample` stays in
  `pyramidElevatorDist/prediction/algorithms/base.py`. The input/output
  contract models live in `pyramidElevatorDist/types/`: `SegmentorInput` /
  `SegmentorOutput` in `segmentation.py`, `PredictionInput` /
  `PredictionOutput` in `prediction.py`, shared pieces in `common.py`.
  `ConformalCalibrator` does *not* — split conformal is general statistics
  and lives in `pyramidElevatorDist/utils/`.
- **The public methods are hard-typed.** `findSegmentsInData` /
  `findSegmentInGivenInterval` / `predictSegment` validate their DataFrame
  inputs against `pyramidElevatorDist.schemas` and return pydantic models
  from `pyramidElevatorDist.types` — never plain dicts or unvalidated frames.
  New public outputs need a model + tests in `tests/package/`.
- **Do not write docs that aren't asked for.** This project already has
  several sub-READMEs and a LaTeX report under `docs/`. Don't add new
  markdown files unless the user explicitly asks.
- **`pre` and `post` on `predictWindow` are stationary windows around
  a ride** (not padding). They are used to calibrate the phone's gravity
  vector; without them the accelerometer algorithms fall back to noisy
  magnitude-based estimates. Never pass ride samples there.
