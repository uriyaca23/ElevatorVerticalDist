---
name: gt-review
description: Review the barometer-derived elevator GT of one experiment group (one walk, 3-4 phones) or one recording - decide for every GT ride whether it is really an elevator ride, whether it is two (or more) rides the barometer segmentor merged across a short stop, and whether its window is on the ride. Use when checking / cleaning the GT built by experimentGroups (gtEdit.csv) or the GT in shaft_labels, or when the user asks to remove non-elevator segments or split merged segments.
---

# GT review: is it an elevator ride, and is it one ride?

The GT rides of an experiment come from the phones' **barometers**
(`pyramidElevatorApp/data/experimentGroups/groundTruth.py`: each phone's
pressure-filter segmentor -> rides the phones agree on -> walked over the
building's floors). Two things go wrong:

1. **Not an elevator.** Anything that changes pressure by > 1.5-2 m over
   > 3 s becomes a "ride": stairs, a ramp or escalator, a car in a parking
   ramp, a walk up a hill, a door / HVAC pressure jump, weather drift.
2. **Merged rides.** The segmentor (`pyramidElevatorDist/segmentation/
   algorithms/barometer_only/`, `hyperparameters.yaml`) low-passes height
   over **8 s**, smooths speed over **3 s**, thresholds speed at
   **0.15 m/s** and joins same-direction runs closer than **6 s**. A stop of
   up to ~10-15 s (doors open, nobody gets in) disappears: two rides in the
   same direction become one. `groundTruth._splitMerged` only fixes it when
   at least one phone saw the rides apart; when every phone merged them the
   merged ride goes into the GT.

You review; you do **not** change the GT. Your output is a decisions file
that the orchestrator applies (`skip-ride` / `split-ride`, see the end).

## Setup (once per machine)

- Keys: `web_data_collection/.env.local` (read by the git-ignored
  `pyramidElevatorApp/data/dbFetching/dbFetchingExperiment/config.py`).
- Environment: `uv sync` (needs the sibling `../gps_stay` checkout).
- Data: sensors are cached in `pyramidElevatorApp/data/localData/`.
- GT: since 2026-12-08 the experiment-groups GT of every recording is in
  Supabase `shaft_labels` (`labeled_by = experiment-groups`, description
  `experiment-groups <group> · barometer Δh, not snapped · k/n phones`), and
  the local GT copy (`experiments/<id>/gt.csv`) was refreshed from it. A
  local edit `workspace/experiments/<id>/gtEdit.csv` wins when there is one.
- Groups: a `workspace/groups/<group>.json` record when there is one, else
  `$WS/gt_review/groups_from_supabase.json` (group -> recordings, built from
  the labels' descriptions); `review_gt.py --group` reads either.

## Procedure for one group

Paths below: `WS = $(uv run python -c "from pyramidElevatorApp.data.uiData import workspace; print(workspace.root())")`.

1. **Run the evidence tool** (it writes figures + numbers, changes nothing):

   ```bash
   uv run python .claude/skills/gt-review/scripts/review_gt.py --group <GROUP> --out "$WS/gt_review"
   ```

   (single recordings: `review_gt.py <EXP_ID> ... --out DIR`, output under
   `DIR/<EXP_ID>/`, no group files). It prints one
   line per GT ride with every phone's barometer Δh and the strong flags, and
   writes under `$WS/gt_review/<GROUP>/`:
   - `group_ride_NN.png` - ride NN on every phone, each on its own clock
     (top: height from the level before; bottom: accelerometer |a|-g).
   - `<exp>/overview.png` - one phone's whole session, GT rides shaded and
     numbered (orange ok, purple MERGED?, red NOT_ELEVATOR?).
   - `<exp>/ride_NN.png` - one phone's ride in detail: height (raw grey,
     smoothed blue), barometer vertical speed, accelerometer low-passed with
     its lobes (+/-) and the walking band; red spans = stops that would split
     the ride, purple dashed line = deep speed dip.
   - `<exp>/features.json` - `{experiment, baro_lag_*, baro_unreliable,
     rides: [...]}`; per ride: `dh_m`, `cruise_v`, `lobe_seq`, `walk_share`,
     `stops[]` (`from_s/to_s` seconds into the ride, `stop_from_ms/
     stop_to_ms/at_epoch_ms` epoch ms on this recording's clock,
     `leg1_m/leg2_m`, `split_candidate`), `dip`, `flags`.
   - `group_summary.json` - every phone's numbers per ride.

2. **Read the header lines first.** Per recording the tool reports how far
   its barometer is off the GT's clock and whether it shifted it
   (`BAROMETER SHIFTED`), or `BAROMETER UNRELIABLE`. A shifted or unreliable
   barometer is a property of that phone's data, **not a GT error** (see the
   problem log). Judge those phones by the accelerometer and the other phones.

3. **Look at every `overview.png`** (at least one per phone model) to get
   the walk: where the rides are, floors visited, quiet stretches, long
   slow drifts.

4. **Look at `group_ride_NN.png` for every ride with a strong flag**
   (strong = `MERGED?`, `NOT_ELEVATOR?`, `WRONG_SIGN`, `SMALL`, `LONG`;
   `HEIGHT_MISMATCH` goes to the report; `note:` lines are context only) and
   for a sample of unflagged ones (at least 5, spread over the walk) (the flags miss things). Open the per-phone
   `ride_NN.png` when the group figure is not enough.

5. **Decide each flagged ride** with the rules below. Default: **keep**.
   Act only on clear evidence, ideally from more than one phone and more
   than one sensor.

6. **Write the decisions file** (schema below) and finish with a short report:
   counts, every non-keep decision with its one-line evidence, and anything
   new you learnt (a pattern not in the problem log).

## What an elevator ride looks like

- **Barometer**: a smooth S-shaped height change. Speed rises, holds a
  **plateau** (cruise), falls. Cruise ~0.5-1 m/s for a 1-2 floor hop (it
  never reaches full speed), 1-2.5 m/s for longer rides (up to ~6 m/s in
  high-rises). Duration ~ |Δh|/v + 4-6 s. Height a multiple of the floor
  height (~3-3.5 m; lobbies / parking floors can be 4-6 m).
- **Accelerometer** (|a|-g, low-passed): one **pulse pair** - a broad lobe
  (0.8-3 s, 0.2-1.2 m/s²) at the start and an opposite one at the end:
  **up = + then -**, **down = - then +**. Quiet between them (constant
  speed). The barometer's motion sits between the two lobes (it lags
  ~0.5-1.5 s through smoothing).
- **All phones of the group** see it at the same moment with the same Δh
  (within ~0.5 m).
- **No walking during it**, GPS (if any) does not move.

## Rules: not an elevator -> `remove`

Remove when the ride is clearly one of these (give the evidence):

| What | Barometer | Accelerometer | Other |
|---|---|---|---|
| Stairs | slow 0.1-0.4 m/s, ~10-20 s per floor, ragged | walking band high the whole time (steps ~2 Hz), no clean pulse pair | often between two rides in a building with a lift |
| Ramp / escalator / hill walk | slow steady drift, long | walking or vehicle vibration, no pulse pair | GPS may move |
| Car (parking ramp, road) | slow-moderate, long, wavy | vehicle vibration, irregular lobes | GPS moving ≥ 25 m |
| Door / HVAC / pressurisation jump | a step in 1-2 s with no S-shape, or spike-and-return | nothing | the same on all phones at the same time |
| Weather / slow drift | < 0.2 m/s for minutes | nothing | |

Do **not** remove a ride just because the accelerometer is messy: phone
handling (taking it out, typing) makes big short spikes - if the barometer
shows a clean S at elevator speed on the phones, it is an elevator ride.

## Rules: merged -> `split`

Split when one GT ride contains a **stop**: two separate moving legs in
the same direction with a pause between them. Evidence, strongest first:

1. The barometer height has a **plateau inside the ride** (red span on
   `ride_NN.png`) or the speed **dips deep** between two cruise phases
   (purple line; `dip.ratio` < 0.4), with **each leg ≥ 1.5 m and moving
   ≥ 2.5 s** - on **most phones**, at the same moment.
2. The accelerometer shows **two pulse pairs** (`+-+-` for up, `-+-+` for
   down), the second start lobe after the first end lobe.
3. The legs' heights each fit the floors (e.g. -3 and -9 m, not -1.2 and
   -10.8).

Split time: the middle of the stop. Use `stops[].at_epoch_ms` (or
`dip.at_epoch_ms`) from that phone's `features.json` and give **that
recording's id** (each phone has its own clock). Give **one split entry per
recording of the group that has the ride**: from its own stop/dip when it
has one, else derived from another phone's (`at_ms` of that phone + this
phone's ride `start_ms` - that phone's ride `start_ms`; add `"derived": true`). Stop length `stop_s` =
`(stop_to_ms - stop_from_ms) / 1000`; default 4 s for a dip without a
plateau.
Three legs -> two splits.

Not a merge: one clean pulse pair while the barometer wobbles (pressure
transient when the doors open; the tool already downgrades this to a note),
or a long ride that only *slows* (express elevators slow before stopping).

## Other findings -> report, don't fix

- `HEIGHT_MISMATCH`: GT height vs barometer Δh > 1.5 m **and** > 10 %.
  Usually floor snapping (`floorWalk`) or the gramushka; report it with the
  phones' Δh. A GT a few % above / below every phone's Δh is the
  temperature (problem log 8): not a report item.
- `WRONG_SIGN` / window off the ride on all phones: the GT window is not on
  the ride - report with times.
- A ride all phones clearly made that is **missing** from the GT: report with
  the time and the phones' Δh.
- Rides on one phone only, recordings with different ride counts: report.

## Decisions file

Write `$WS/gt_review/decisions/<GROUP>.json`:

```json
{
  "group": "g20261122-1437-412",
  "reviewed_by": "gt-review agent",
  "recordings": [412, 413, 414],
  "rides_reviewed": 18,
  "decisions": [
    {"ride": 5, "clock": "14:52:10", "type": "up", "action": "remove",
     "at": "14:52:15", "reason": "stairs: 0.25 m/s for 24 s, walking on all phones, no pulse pair",
     "confidence": "high"},
    {"ride": 9, "clock": "14:58:31", "type": "down", "action": "split",
     "splits": [{"experiment": 413, "at_ms": 1795859921400, "stop_s": 6.0}],
     "reason": "plateau 8-14 s on 3/3 phones, legs -3.1 / -9.2 m, accelerometer -+-+",
     "confidence": "high"}
  ],
  "report": ["ride 12: HEIGHT_MISMATCH GT +6.0 vs baro +2.9 on all phones"],
  "new_patterns": ["..."]
}
```

`action` ∈ `keep` (list only rides with a strong flag that you kept, with
why; note-only rides need no entry), `remove`,
`split`. `at` for remove = a local HH:MM:SS **inside** the ride.
`confidence` ∈ `high`, `medium`, `low`; the orchestrator applies `high`
only and asks the user about the rest.

## Applying (orchestrator only)

With a workspace group record:

```bash
uv run python -m pyramidElevatorApp.data.experimentGroups skip-ride HH:MM:SS --group G --reason "gt-review: ..."
uv run python -m pyramidElevatorApp.data.experimentGroups split-ride AT_MS --group G --experiment E --stop S --reason "gt-review: ..."
uv run python -m pyramidElevatorApp.data.experimentGroups gt --redo --group G   # rebuild the group's GT (local gtEdit.csv)
```

Both are stored on the group record (`skip_rides`, `split_rides`), so every
later `gt --redo` keeps them. Note: `skip-ride` matches any ride within 20 s
of `at`, so skipping one leg of a split also skips a neighbour that close.

Without one (GT straight from Supabase):
`scripts/apply_decisions.py DECISIONS.json [--dry-run]` edits each
recording's GT directly and saves it as the local edit (`uiData.gt.saveLocal`):
`remove` drops the ride containing `at` on every recording (matched by
the ride's index and clock), `split` cuts each listed recording's ride at
`at_ms ± stop_s/2`; the ride's GT height is shared between the legs in the ratio of that phone's barometer Δh (so they still sum to it).

Either way, rerun `review_gt.py --group G` to verify (the split legs should
have sensible heights). Nothing reaches Supabase until it is pushed (UI Push
button / `uiData.gt.push`) - only with the user's OK.

## Problem log (append every new pattern: where seen, symptom, how solved)

Keep entries short. When a pattern keeps recurring, turn it into a rule or a
flag in `review_gt.py` and say so here.

1. **Merged rides across a short stop** - exp 8 ride 37 (00:14:43, down
   -11.5 m in 26.8 s): plateau 8-12 s into the ride (4.4 s long), legs ≈ -3 / -9 m, accelerometer
   `-+-+`. Cause: segmentor smoothing (8 s) + 6 s merge gap. Solved: `split`
   at the stop's middle; `split-ride` added to experimentGroups so the split
   survives `gt --redo`. Tool: `stops`, `dip`, `moving_legs`.
2. **Barometer on another clock than the GT / accelerometer** - old lab
   imports whose barometer came from a second device: exp 21 (SM-A235F,
   barometer 8 s early), exp 18 (SM-A235F, 13 s late - a whole ride off, so
   every ride's Δh looked like the previous ride's, and rides looked
   "flat"/"wrong sign"). The GT was right (it follows the accelerometer's
   pulse pairs). Solved in the tool: it cross-correlates the barometer's
   speed with the GT and shifts the barometer when that fits clearly better
   (`BAROMETER SHIFTED`). Lesson: never remove rides because one phone's
   barometer disagrees - compare phones first (`group_ride_NN.png`); a Δh
   sequence equal to the others' shifted by one ride = clock offset. A
   per-ride accelerometer/barometer offset estimate aliases to the
   neighbouring ride when rides are ~15-20 s apart - don't use it.
3. **Door / pressure transient looks like a stop** - exp 17/18 ride 13: a
   1-2 s pressure spike-and-return just after arrival made a fake "stop"
   with a fake second leg. The accelerometer had one clean pulse pair on all
   phones. Solved in the tool: legs must move ≥ 2.5 s, and a barometer-only
   merge on a quiet phone with exactly one pulse pair is downgraded to a note.
4. **Phone handling fakes accelerometer lobes** - exp 8 ride 0: short
   spikes (< 0.8 s) counted as lobes gave "2 pulse pairs". Solved: lobes
   must last ≥ 0.8 s; accelerometer pulse pairs alone are only a note, a
   merge needs the barometer.
5. **Short hops cruise slowly** - 3 m rides peak at only ~0.5 m/s (exp 8),
   so a 0.5 m/s threshold called real rides "slow". Solved: slow =
   < 0.35 m/s, and walking / missing pulses only count with slowness.
6. **GT height vs barometer** - legacy GT heights come from the gramushka
   (exp 8 ride 24: GT +6.0, barometer +2.9 with heavy handling). Not a
   segmentation error: report, don't fix.
7. **Handling spikes in the raw barometer** - exp 8 rides 24/28/38 (pilot
   agent): taking the phone out at a ride's start puts metre-size spikes in
   the raw (grey) height; the smoothed (blue) S-shape is fine. Judge on the
   smoothed curve and the level before/after, not on raw spikes; keep.
8. **GT height a few % off every phone's barometer** - first round (groups
   -1320-17, -1506-14, -1243-41, -1939-9 ...): GT ±49.3 vs barometer 47.0-47.4,
   +40.4 vs +38.2, always ~4 % larger, on all phones. Not snapping: the
   experiment-groups GT converts pressure at the day's weather temperature,
   the tool at 15 C ISA (ΔH scales with T in K: 27 C -> +4 %). Solved in
   the tool: `HEIGHT_MISMATCH` only beyond max(1.5 m, 10 %). Don't report
   these.
9. **Stop-at-every-floor walks** - g20260415-1320-17 (rides 4, 6, 7, 15, 18)
   and g20260415-1438-12 (ride 11): one GT ride holds 2-4 legs separated by
   ~10-12 s stops (longer than the ~4 s of entry 1; the segmentor still
   merged them). Plateaus on all phones + one pulse pair per leg. Solved:
   `split` with one entry per stop per recording (n legs -> n-1 splits),
   `stop_s` from that phone's `stops[]`.
10. **One phone's window longer / shifted on one ride** - g20261107-2117-60
   ride 2: recording 66's GT window 21.7 s vs ~15.4 s on the others, motion
   4-5 s later inside it; Δh agrees. Report only (window, not ride, issue).
11. **Wrong barometer shift on experiment-groups GT** - g20261113-0946-164,
   -1027-167, -1113-170 (single phone, regular ride spacing): the lag search
   shifted the barometer +45-60 s onto a neighbouring ride, so early rides
   had no barometer (Δh None, false `NOT_ELEVATOR?` "slow 0.0 m/s") and a
   false 50 % `HEIGHT_MISMATCH`. But that GT is cut from the phone's own
   barometer, so its lag is 0 by construction. Solved in the tool: no lag
   search when every GT row is `experiment-groups` (only old hand-labelled
   GT gets one). Lesson: `NOT_ELEVATOR?` with Δh None / speed 0.0 is missing
   data, never evidence - judge by the accelerometer.
12. **Δh None at the session edge / between close rides** - g20261113-0943-166,
   -1025-169, -1026-168: the level window (2.5 s outside the ride) falls
   off the recording or into the next ride, so `dh_m` is None. Not a GT
   problem; read the height off the figure.

13. **Barometer starts after the GT rides** - g20261113-0946-164, -1027-167,
   -1113-170 (single phones): the barometer file begins ~1 min after the
   accelerometer, so the first rides have `dh_m` None and a `NOT_ELEVATOR?`
   "slow 0.0 m/s" flag. Missing data, not evidence: judge by the
   accelerometer pulse pairs, keep, and report the height as unverifiable.
14. **Recordings with different ride counts** - g20261122-1706-383:
   recording 392 has no GT ride for the stairs flight the others have, so
   matching by ride index pairs its rides with the wrong ones (sign flips
   +20 / -20). Match by clock time (`apply_decisions.py` does); report it.
   Also g20261109-1601-101 (105 not on the stairs).
15. **Phone-model quirks, not GT errors** - `BAROMETER UNRELIABLE` on
   Pixel 10 / 22101320I while the curve matches the other phones
   (g20260415-1149-16), an accelerometer whose lobes sit ~8 s off the
   others on every ride (SM-A235F, g20260415-1357-20), a flat / offset
   accelerometer (22101320I, g20260415-1506-14), a recording that fails to
   parse (477, CSV ParserError) or has no sensors cached (59, 404). Judge
   by the other phones; report only.
16. **Rides missing from the GT** - g20261114-1852-176 (~28 rides before
   the GT starts), g20261115-1358-179 (a +14 / -14 m pair ~9.5 min in).
   The review can't add rides: report them with times for a human to label.
