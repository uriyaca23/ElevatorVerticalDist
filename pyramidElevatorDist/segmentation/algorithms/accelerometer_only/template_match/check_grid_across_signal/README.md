# `check_grid_across_signal/` — whole-signal trapezoid detector

* `detect.py` — detector algorithm (pure library — no I/O).
* `pair_filter.py` — the pair stage (shared-shape joint fit + resolver).

It runs inside the registered `acc_template_match` segmentor
(`../segmenter.py`, `TemplateMatchSegmenter`).

---

## 1. How the detector works (`detect.py`)

Six-stage pipeline, all in-memory. The entire (W, f) grid = 30 × 15 = 450
trapezoid templates, reused at every stage from
`../fit_elevator_parameters/common.py`.

### Stage 1 — Preprocess
* `a_vert` = gravity-projected vertical accel (uses the session's estimated
  gravity vector).
* `a_smooth` = 0.4 s rolling mean of `a_vert` (`SMOOTH_SEC`).

### Stage 2 — Whole-signal matched-filter sweep
For every `(W, f)` on the grid run `match_one_template` over the full
`a_smooth`. It returns per-sample:
* `r2_local[i]`  — how well that template explains the signal around
  sample `i`,
* `A_hat[i]`     — LS-optimal signed amplitude for the fit.

Reduce across the grid to per-sample arrays. Four pairs of arrays:

| array | meaning |
|-------|---------|
| `best_r2`, `best_A`, `best_W_idx`, `best_f_idx` | unsigned argmax across the grid |
| `best_pos_r2`, `best_pos_A` | argmax restricted to templates with `A_hat > 0` |
| `best_neg_r2`, `best_neg_A` | argmax restricted to templates with `A_hat < 0` |

The per-sign arrays are what the UI's signed-R² panel plots (stage-4-and-5
diagnostic).

### Stage 3 — Peak-pick candidates
On `best_r2` gated by `|best_A| >= MIN_PEAK_ABS_A`:
* strict local maxima above `R2_PEAK_THRESH`,
* NMS of `NMS_RADIUS_S` (dedup duplicate peaks from the same physical
  pulse).

Each survivor carries its sign = `np.sign(best_A[i])`.

### Stage 4 — Same-sign NMS
Within each sign separately, two candidates must be at least
`SAME_SIGN_MIN_GAP_S` apart. Greedy by R² desc — highest-R² same-sign
candidate wins its window. Real physics doesn't put two same-sign
elevator pulses closer together.

Output: `final_peaks` — the candidate lobes handed to the pair stage.

### Stage 5 — Pair filter (shared-shape joint fit)
For every `(+candidate, −candidate)` pair with gap in
`[MIN_RIDE_S, MAX_RIDE_S]`:

For each `(W, f)` on the grid, closed-form LS:
```
|A|*   = (s₁·inner₁ + s₂·inner₂) / (2·norm_t)
R²ₖ   = 1 − (Pₖ − 2·|A|*·sₖ·innerₖ + |A|*²·norm_t) / Pₖ
score = mean(R²₁, R²₂)
```
Take the argmax `(W*, f*)` across the grid for that pair.

Accept the pair if `score ≥ JOINT_R2_THRESH` **and**
`|A|* ≥ MIN_PAIR_ABS_A`.

### Stage 6 — Greedy conflict resolution
Sort accepted pairs by `score` desc. Walk the list, accepting a pair
only if both are true:
* neither lobe is already committed,
* the pair's time interval `[t_start, t_end]` does not intersect any
  already-accepted interval.

Emit one dict per accepted pair (schema mirrors
`fit_elevator_parameters.common.RideFit` — same `lobe1` / `lobe2` /
`joint_r2_mean` fields) so existing tooling works unchanged.

### Tunables (top of `detect.py`)

| constant | default | role |
|----------|---------|------|
| `MIN_PEAK_ABS_A` | 0.5 | amplitude floor for a peak candidate |
| `R2_PEAK_THRESH` | 0.80 | min unsigned R² at peak-pick |
| `NMS_RADIUS_S`   | 0.5 | small NMS dedup radius |
| `SAME_SIGN_MIN_GAP_S` | 20.0 | min gap between same-sign candidates |
| `MIN_RIDE_S`     | 0.0  | min pair gap (set 0 to accept back-to-back) |
| `MAX_RIDE_S`     | 30.0 | max pair gap |
| `JOINT_R2_THRESH`| 0.85 | pair-stage joint R² threshold |
| `MIN_PAIR_ABS_A` | 0.5 | pair-stage shared |A| threshold |


### Public API
* `compute_predictions(acc_df) -> list[dict]` — pure function.
* `preprocess_and_sweep(acc_df) -> dict` — stage 1+2 output (every array
  the UI needs).
* `diagnose_window(state, t_lo, t_hi, ride_type)` — for a time window,
  walks every threshold and returns a human-readable verdict.
