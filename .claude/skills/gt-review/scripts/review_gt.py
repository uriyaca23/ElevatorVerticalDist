"""GT review: per-ride evidence for "is this an elevator ride?" and "is this two
rides merged into one?".

    uv run python .claude/skills/gt-review/scripts/review_gt.py EXP_ID [EXP_ID ...] \
        --out DIR [--context 30]
    uv run python .claude/skills/gt-review/scripts/review_gt.py --group GROUP_ID --out DIR

With --group, every recording of the experiment group (one walk, 3-4 phones)
goes under ``DIR/<group>/<exp id>/`` and each GT ride also gets
``DIR/<group>/group_ride_NN.png`` (all phones overlaid) and
``DIR/<group>/group_summary.json``.

For every recording it writes, under ``DIR/<exp id>/``:

    overview.png      the whole session's barometer height, GT rides shaded + numbered
    ride_NN.png       one ride in detail (height, vertical speed, accelerometer)
    features.json     the numbers behind the figures + the automatic flags

and prints a one-line-per-ride table. The GT is the experiment's local GT edit
(``workspace/experiments/<id>/gtEdit.csv``) when there is one, else Supabase's
``shaft_labels``. Sensors come from the local cache (fetched when missing).

The flags are *suggestions*: the reviewer looks at the figures and decides.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pyramidElevatorDist.physics.barometric import pressure_to_altitude  # noqa: E402
from pyramidElevatorDist.utils.signal_processing import butter_lowpass  # noqa: E402

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Thresholds (documented in SKILL.md; change them there too)
# ----------------------------------------------------------------------------
BARO_HZ = 10.0            # barometer resampled to this
ACC_HZ = 50.0             # accelerometer resampled to this
LEVEL_S = 2.5             # level = median height over this, just outside the ride
STOP_V = 0.15             # m/s: below this the car is stopped (or nearly)
STOP_V_SHARE = 0.25       # ... or below this share of the ride's peak speed
STOP_MIN_S = 2.0          # a stop inside a ride lasts at least this
LEG_MIN_M = 1.5           # each leg of a split must move at least this
DIP_RATIO = 0.4           # speed dip below this share of peak between two fast phases
LEG_RUN_S = 2.5           # a moving leg lasts at least this (door pressure spikes are shorter)
LOBE_THR = 0.10           # m/s²: accelerometer lobe threshold (|a|-g, low-passed)
LOBE_MIN_S = 0.8          # a lobe lasts at least this (handling spikes are shorter)
HEIGHT_MISMATCH_M = 1.5   # GT height vs this phone's barometer dh (15 C ISA) ...
HEIGHT_MISMATCH_REL = 0.10  # ... and beyond 10 %: the GT uses the day's temperature (~±9 %)
LAG_SEARCH_S = 60.0       # barometer-vs-GT clock offset searched up to this
LAG_MIN_S = 1.5           # ... applied only when at least this large,
LAG_MIN_CORR = 0.5        # ... the fit is good,
LAG_MIN_GAIN = 0.05       # ... and clearly better than no shift
WALK_STD = 0.6            # m/s²: 1–3 Hz band std above this in a 2 s window = walking
SLOW_V = 0.35             # m/s: an elevator cruises faster (a 3 m hop peaks ~0.5; stairs ~0.1–0.3)
GPS_ACC_M = 15.0          # GPS fixes at least this accurate are considered
GPS_MOVED_M = 25.0        # ... and moving this far during a ride means outdoors


def _uniform(t_ms: np.ndarray, values: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    t = t_ms / 1000.0
    order = np.argsort(t)
    t, values = t[order], values[order]
    keep = np.isfinite(values)
    t, values = t[keep], values[keep]
    grid = np.arange(t[0], t[-1], 1.0 / hz)
    return grid, np.interp(grid, t, values)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True."""
    if not mask.size:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


class Session:
    """One recording's signals on uniform grids (times in epoch seconds)."""

    def __init__(self, barometer: pd.DataFrame | None, accel: pd.DataFrame | None,
                 gps: pd.DataFrame | None):
        self.has_baro = barometer is not None and len(barometer) > 20
        self.has_acc = accel is not None and len(accel) > 200
        if self.has_baro:
            p = barometer["pressure"].to_numpy(dtype=float)
            h = np.asarray(pressure_to_altitude(p), dtype=float)
            self.tb, self.h_raw = _uniform(barometer["timestamp_ms"].to_numpy(float), h, BARO_HZ)
            s = pd.Series(self.h_raw)
            med = s.rolling(int(BARO_HZ * 1.0), center=True, min_periods=1).median()
            self.h = med.rolling(int(BARO_HZ * 2.0), center=True, min_periods=1).mean().to_numpy()
            v = np.gradient(self.h, 1.0 / BARO_HZ)
            self.v = pd.Series(v).rolling(int(BARO_HZ * 1.5), center=True,
                                          min_periods=1).mean().to_numpy()
        if self.has_acc:
            mag = np.linalg.norm(accel[["x", "y", "z"]].to_numpy(float), axis=1)
            self.ta, m = _uniform(accel["timestamp_ms"].to_numpy(float), mag, ACC_HZ)
            g = float(np.median(m))
            self.a_lp = butter_lowpass(m - g, ACC_HZ, cutoff=0.8)
            band = m - butter_lowpass(m, ACC_HZ, cutoff=1.0)
            band = butter_lowpass(band, ACC_HZ, cutoff=3.0)
            self.walk = pd.Series(band).rolling(int(ACC_HZ * 2), center=True,
                                                min_periods=1).std().to_numpy()
        self.gps = None
        if gps is not None and len(gps) and {"latitude", "longitude", "accuracy"} <= set(gps):
            g = gps[gps["accuracy"] <= GPS_ACC_M]
            self.gps = g if len(g) else None
        # set by estimate_baro_lag (needs the GT rides)
        self.baro_lag_s, self.baro_lag_raw_s, self.baro_lag_corr, self.baro_lag_corr0 = 0.0, None, None, None

    def estimate_baro_lag(self, gt: pd.DataFrame) -> None:
        """How many seconds this phone's barometer runs *ahead* of its GT:
        cross-correlate the barometer's vertical speed with the GT drawn as a
        speed trace (each ride's height spread over its duration), over
        +-LAG_SEARCH_S. A barometer copied from another device (old lab
        imports) is seconds off -- even a whole ride off -- while the GT
        follows the accelerometer. Applied when it fits clearly better than
        no shift; then the barometer is moved onto the GT's clock."""
        vg = np.zeros_like(self.tb)
        for r in gt.to_dict("records"):
            a, b = r["start_ms"] / 1000.0, r["end_ms"] / 1000.0
            h = r.get("height_diff_m")
            if h is None or pd.isna(h):
                h = 3.0 if r["type"] == "up" else -3.0
            m = (self.tb >= a + 1.0) & (self.tb <= b - 1.0)
            if m.any():
                vg[m] = float(h) / max(b - a - 2.0, 1.0)
        x, y = self.v - self.v.mean(), vg - vg.mean()
        n = len(x)
        if n < BARO_HZ * 60 or not np.any(y):
            return
        def corr(k: int) -> float:
            xs, ys = (x[:n - k], y[k:]) if k >= 0 else (x[-k:], y[:n + k])
            sx, sy = np.std(xs), np.std(ys)
            return float(np.mean((xs - xs.mean()) * (ys - ys.mean())) / (sx * sy)) if sx and sy else -1.0
        lags = range(-int(LAG_SEARCH_S * BARO_HZ), int(LAG_SEARCH_S * BARO_HZ) + 1)
        best = max(lags, key=corr)
        c_best, c_zero = corr(best), corr(0)
        self.baro_lag_raw_s = round(best / BARO_HZ, 1)
        self.baro_lag_corr = round(c_best, 2)
        self.baro_lag_corr0 = round(c_zero, 2)
        if (abs(self.baro_lag_raw_s) >= LAG_MIN_S and c_best >= LAG_MIN_CORR
                and c_best - c_zero >= LAG_MIN_GAIN):
            self.baro_lag_s = self.baro_lag_raw_s
            self.tb = self.tb + self.baro_lag_s   # put the barometer on the GT's clock

    # -- barometer -----------------------------------------------------------
    def level(self, a: float, b: float) -> float | None:
        sel = (self.tb >= a) & (self.tb < b)
        return float(np.median(self.h_raw[sel])) if sel.any() else None

    def baro_features(self, t0: float, t1: float, direction: str) -> dict:
        sign = 1.0 if direction == "up" else -1.0
        before, after = self.level(t0 - LEVEL_S, t0), self.level(t1, t1 + LEVEL_S)
        dh = (after - before) if before is not None and after is not None else None
        sel = (self.tb >= t0) & (self.tb <= t1)
        v = self.v[sel] * sign
        t = self.tb[sel]
        if v.size < 5:
            return {"dh_m": dh}
        peak = float(np.percentile(v, 95))
        moving = v > max(STOP_V, 0.3 * peak)
        cruise = float(np.median(v[moving])) if moving.any() else 0.0
        # moving legs: runs of clear motion in the ride's direction, long
        # enough to be a car moving (a door's pressure spike is ~1-2 s)
        legs = [(float(t[a]), float(t[b - 1])) for a, b in _runs(moving)
                if (b - a) / BARO_HZ >= LEG_RUN_S]

        def between_legs(x0: float, x1: float) -> bool:
            return (any(e <= x0 + 0.5 for _, e in legs)
                    and any(b >= x1 - 0.5 for b, _ in legs))
        # stops inside the ride (not in its first/last 2 s, which are padding)
        inner = (t >= t0 + 2.0) & (t <= t1 - 2.0)
        low = inner & (v < max(STOP_V, STOP_V_SHARE * peak))
        stops = []
        for a, b in _runs(low):
            if (b - a) / BARO_HZ < STOP_MIN_S:
                continue
            sa, sb = float(t[a]), float(t[b - 1])
            lev_in = self.level(sa, sb + 1e-6)
            if lev_in is None or before is None or after is None:
                continue
            leg1, leg2 = (lev_in - before) * sign, (after - lev_in) * sign
            stops.append({"from_s": round(sa - t0, 1), "to_s": round(sb - t0, 1),
                          "at_epoch_ms": int(round((sa + sb) / 2 * 1000)),
                          "stop_from_ms": int(round(sa * 1000)), "stop_to_ms": int(round(sb * 1000)),
                          "leg1_m": round(leg1, 2), "leg2_m": round(leg2, 2),
                          "split_candidate": bool(leg1 >= LEG_MIN_M and leg2 >= LEG_MIN_M
                                                  and between_legs(sa, sb))})
        # speed dip: between the first and last moments at >= 60 % of peak
        # speed, the slowest point. One ride cruises flat (dip ~1); two rides
        # with a short stop dip deep even when smoothing keeps v above 0.
        dip = None
        fast = np.where(v >= 0.6 * peak)[0] if peak > 0 else np.array([], int)
        if fast.size and (fast[-1] - fast[0]) / BARO_HZ >= 2.0:
            k = fast[0] + int(np.argmin(v[fast[0]:fast[-1] + 1]))
            tk = float(t[k])
            lev = self.level(tk - 0.5, tk + 0.5)
            if lev is not None and before is not None and after is not None:
                l1, l2 = (lev - before) * sign, (after - lev) * sign
                dip = {"at_s": round(tk - t0, 1), "at_epoch_ms": int(round(tk * 1000)),
                       "ratio": round(float(v[k] / peak), 2),
                       "leg1_m": round(l1, 2), "leg2_m": round(l2, 2),
                       "split_candidate": bool(v[k] / peak < DIP_RATIO
                                               and l1 >= LEG_MIN_M and l2 >= LEG_MIN_M
                                               and between_legs(tk, tk))}
        return {"dh_m": None if dh is None else round(dh, 2),
                "peak_v": round(peak, 2), "cruise_v": round(cruise, 2),
                "moving_legs": len(legs), "stops": stops, "dip": dip,
                "wrong_way_v": round(float(-np.percentile(v, 5)), 2)}

    # -- accelerometer -------------------------------------------------------
    def lobes(self, t0: float, t1: float) -> list[dict]:
        sel = (self.ta >= t0) & (self.ta <= t1)
        a, t = self.a_lp[sel], self.ta[sel]
        out = []
        for sgn in (1, -1):
            for i, j in _runs(a * sgn > LOBE_THR):
                if (j - i) / ACC_HZ >= LOBE_MIN_S:
                    k = i + int(np.argmax(np.abs(a[i:j])))
                    out.append({"t": float(t[k]), "sign": "+" if sgn > 0 else "-",
                                "peak": round(float(a[k]), 2),
                                "dur_s": round((j - i) / ACC_HZ, 2)})
        return sorted(out, key=lambda x: x["t"])

    def acc_features(self, t0: float, t1: float, direction: str) -> dict:
        lob = self.lobes(t0 - 3.0, t1 + 3.0)
        # pulse pairs: a start lobe (+ for up, - for down) followed later by an
        # end lobe of the opposite sign
        start_sign = "+" if direction == "up" else "-"
        seq = "".join(x["sign"] for x in lob)
        pairs, want = 0, start_sign
        for s in seq:
            if s == want:
                if want != start_sign:
                    pairs += 1
                want = "-" if want == "+" else "+"
        sel = (self.ta >= t0) & (self.ta <= t1)
        walk = self.walk[sel]
        return {"lobes": [{**x, "t_s": round(x["t"] - t0, 1)} for x in lob],
                "lobe_seq": seq, "pulse_pairs": pairs,
                "walk_share": round(float(np.mean(walk > WALK_STD)), 2) if walk.size else None,
                "walk_std_med": round(float(np.median(walk)), 2) if walk.size else None}

    def gps_features(self, t0: float, t1: float) -> dict:
        if self.gps is None:
            return {"gps_fixes": 0}
        t = self.gps["timestamp_ms"].to_numpy(float) / 1000.0
        g = self.gps[(t >= t0) & (t <= t1)]
        if len(g) < 2:
            return {"gps_fixes": int(len(g))}
        lat, lon = np.radians(g["latitude"].to_numpy(float)), np.radians(g["longitude"].to_numpy(float))
        x = 6371000 * (lon - lon.mean()) * math.cos(lat.mean())
        y = 6371000 * (lat - lat.mean())
        span = float(np.hypot(x.max() - x.min(), y.max() - y.min()))
        return {"gps_fixes": int(len(g)), "gps_moved_m": round(span, 1)}


def flags(f: dict) -> list[str]:
    out = []
    dur = f["end_s"] - f["start_s"]
    baro_merge = False
    if any(s["split_candidate"] for s in f.get("stops", [])):
        out.append("MERGED?: stop inside the ride, both legs move")
        baro_merge = True
    dip = f.get("dip") or {}
    if dip.get("split_candidate") and not baro_merge:
        out.append(f"MERGED?: speed dips to {int(100 * dip['ratio'])}% of peak at "
                   f"{dip['at_s']} s, legs {dip['leg1_m']} / {dip['leg2_m']} m")
        baro_merge = True
    if f.get("moving_legs", 0) >= 2:
        out.append(f"MERGED?: {f['moving_legs']} separate moving legs in the barometer")
        baro_merge = True
    if f.get("pulse_pairs", 0) >= 2:
        # accelerometer alone is weak evidence (phone handling makes lobes)
        out.append(f"{'MERGED?' if baro_merge else 'note'}: {f['pulse_pairs']} accelerometer pulse pairs")
    elif (baro_merge and f.get("pulse_pairs") == 1 and len(f.get("lobe_seq") or "") == 2
          and (f.get("walk_share") or 0) < 0.2):
        # one clean pulse pair on a quiet phone: the barometer's "stop" is a
        # pressure transient (doors, HVAC), not a stop between two rides
        out[:] = [x for x in out if not x.startswith("MERGED")]
        out.append("note: the barometer shows a stop but the accelerometer one clean pulse pair "
                   "(pressure transient?)")
    gth = f.get("gt_height_m")
    if (f.get("dh_m") is not None and gth is not None and not pd.isna(gth)
            and abs(float(gth) - f["dh_m"]) > max(HEIGHT_MISMATCH_M, HEIGHT_MISMATCH_REL * abs(f["dh_m"]))):
        out.append(f"HEIGHT_MISMATCH: GT {float(gth):+.1f} m vs baro {f['dh_m']:+.1f} m")
    cruise = f.get("cruise_v")
    slow = cruise is not None and cruise < SLOW_V
    walking = (f.get("walk_share") or 0) > 0.4
    if slow:
        out.append(f"NOT_ELEVATOR?: slow ({cruise} m/s; stairs/ramp/escalator/drift)")
    if walking:
        out.append(f"{'NOT_ELEVATOR?' if slow else 'note'}: walking/handling during "
                   f"{int(100 * f['walk_share'])}% of the ride")
    if f.get("pulse_pairs", 0) == 0 and f.get("lobe_seq") is not None:
        out.append(f"{'NOT_ELEVATOR?' if slow or walking else 'note'}: "
                   f"no accelerometer start/stop pulse pair")
    if (f.get("gps_moved_m") or 0) >= GPS_MOVED_M:
        out.append(f"NOT_ELEVATOR?: GPS moved {f['gps_moved_m']} m (outdoors)")
    dh = f.get("dh_m")
    if dh is not None and abs(dh) < 2.0:
        out.append(f"SMALL: |dh| {abs(dh):.1f} m")
    if dh is not None and (dh > 0) != (f["type"] == "up"):
        out.append("WRONG_SIGN: dh against the GT's direction")
    if dh is not None and abs(dh) > 0 and dur > abs(dh) / 0.6 + 15:
        out.append(f"LONG: {dur:.0f} s for {abs(dh):.1f} m")
    return out


def _plot_ride(sess: Session, f: dict, path: Path, context: float, title: str) -> None:
    t0, t1 = f["start_epoch_s"], f["end_epoch_s"]
    a, b = t0 - context, t1 + context
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    if sess.has_baro:
        sel = (sess.tb >= a) & (sess.tb <= b)
        x = sess.tb[sel] - t0
        axes[0].plot(x, sess.h_raw[sel], color="0.75", lw=0.6, label="raw")
        axes[0].plot(x, sess.h[sel], color="C0", lw=1.4, label="smoothed")
        axes[0].set_ylabel("height (m)")
        axes[1].plot(x, sess.v[sel], color="C0", lw=1.2, label="baro vertical speed")
        for y in (STOP_V, -STOP_V):
            axes[1].axhline(y, color="0.6", lw=0.6, ls="--")
        axes[1].axhline(0, color="k", lw=0.5)
        axes[1].set_ylabel("v (m/s)")
    if sess.has_acc:
        sel = (sess.ta >= a) & (sess.ta <= b)
        x = sess.ta[sel] - t0
        axes[2].plot(x, sess.a_lp[sel], color="C3", lw=1.0, label="|a|-g low-passed 0.8 Hz")
        axes[2].plot(x, sess.walk[sel], color="C2", lw=0.8, alpha=0.7, label="step band std (walking)")
        for y in (LOBE_THR, -LOBE_THR):
            axes[2].axhline(y, color="0.6", lw=0.6, ls="--")
        axes[2].axhline(WALK_STD, color="C2", lw=0.6, ls=":")
        axes[2].set_ylim(-1.5, 1.5)
        axes[2].set_ylabel("m/s²")
        for lobe in f.get("lobes", []):
            axes[2].annotate(lobe["sign"], (lobe["t"] - t0, lobe["peak"]), color="C3",
                             fontsize=11, ha="center", va="bottom" if lobe["sign"] == "+" else "top")
    for ax in axes:
        ax.axvspan(0, t1 - t0, color="C1", alpha=0.12)
        for s in f.get("stops", []):
            ax.axvspan(s["from_s"], s["to_s"], color="red" if s["split_candidate"] else "0.5",
                       alpha=0.25)
        dip = f.get("dip") or {}
        if dip.get("split_candidate"):
            ax.axvline(dip["at_s"], color="purple", lw=1.2, ls="--")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=7)
    axes[2].set_xlabel("seconds from the GT ride's start (orange = GT ride, red = stop → split candidate)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _plot_overview(sess: Session, feats: list[dict], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    if sess.has_baro:
        t_ref = sess.tb[0]
        ax.plot((sess.tb - t_ref) / 60, sess.h, color="C0", lw=0.9)
        for f in feats:
            color = ("red" if any(x.startswith("NOT_ELEVATOR") for x in f["flags"])
                     else "purple" if any(x.startswith("MERGED") for x in f["flags"]) else "C1")
            x0, x1 = (f["start_epoch_s"] - t_ref) / 60, (f["end_epoch_s"] - t_ref) / 60
            ax.axvspan(x0, x1, color=color, alpha=0.25)
            ax.text((x0 + x1) / 2, ax.get_ylim()[1], str(f["ride"]), ha="center", va="top", fontsize=7)
    ax.set_xlabel("minutes from recording start  (orange ok, purple MERGED?, red NOT_ELEVATOR?)")
    ax.set_ylabel("height (m)")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def load(eid: int):
    from pyramidElevatorApp.data.dbFetching import dbFetchingExperiment as d
    from pyramidElevatorApp.data.uiData import gt as uiGt
    gt = uiGt.loadGt(eid)
    source = "local gtEdit.csv" if uiGt.isEdited(eid) else "supabase shaft_labels"
    s = d.getSensors(eid, sensors=("barometer", "accelerometer"))
    gps = d.getGps(eid)
    meta = d.getMetadata(eid)
    return gt, source, s["barometer"], s["accelerometer"], gps, meta


SESSIONS: dict[int, Session] = {}


def review(eid: int, out: Path, context: float) -> list[dict]:
    gt, source, baro, acc, gps, meta = load(eid)
    sess = Session(baro, acc, gps)
    SESSIONS[eid] = sess
    # The experiment-groups GT is cut from this phone's own barometer, on its
    # own clock: no lag to find (a search aliases onto a neighbouring ride,
    # problem log 11). Only other GT (old hand labels) may sit off the barometer.
    own_baro_gt = len(gt) and gt["description"].fillna("").astype(str) \
        .str.startswith("experiment-groups").all()
    if sess.has_baro and len(gt) and not own_baro_gt:
        sess.estimate_baro_lag(gt)
    folder = out / str(eid)
    folder.mkdir(parents=True, exist_ok=True)
    who = (f"exp {eid} · {meta.get('username')} · {meta.get('device_model')} · GT: {source}"
           + (f" · BAROMETER SHIFTED {sess.baro_lag_s:+.1f} s onto the GT clock"
              if sess.baro_lag_s else ""))
    feats = []
    for i, row in enumerate(gt.sort_values("start_ms").to_dict("records")):
        t0, t1 = row["start_ms"] / 1000.0, row["end_ms"] / 1000.0
        f = {"ride": i, "type": row["type"], "start_ms": int(row["start_ms"]),
             "end_ms": int(row["end_ms"]),
             "start_clock": pd.Timestamp(row["start_ms"], unit="ms", tz="UTC")
                .tz_convert("Asia/Jerusalem").strftime("%H:%M:%S"),
             "start_epoch_s": t0, "end_epoch_s": t1, "start_s": 0.0, "end_s": round(t1 - t0, 1),
             "gt_height_m": row.get("height_diff_m"), "description": row.get("description")}
        if sess.has_baro:
            f.update(sess.baro_features(t0, t1, row["type"]))
        if sess.has_acc:
            f.update(sess.acc_features(t0, t1, row["type"]))
        f.update(sess.gps_features(t0, t1))
        if i > 0:
            f["gap_before_s"] = round(t0 - feats[-1]["end_epoch_s"], 1)
        f["flags"] = flags(f)
        _plot_ride(sess, f, folder / f"ride_{i:02d}.png", context,
                   f"{who}\nride {i} {f['start_clock']} {row['type']}  GT {row.get('height_diff_m')} m  "
                   f"baro dh {f.get('dh_m')} m  dur {f['end_s']} s  cruise {f.get('cruise_v')} m/s  "
                   f"lobes {f.get('lobe_seq')}\n" + " | ".join(f["flags"]))
        feats.append(f)
    wrong = sum(any(x.startswith("WRONG_SIGN") for x in f["flags"]) for f in feats)
    baro_unreliable = bool(sess.has_baro and sess.has_acc and (
        (sess.baro_lag_corr is not None and sess.baro_lag_corr < LAG_MIN_CORR)
        or (feats and wrong >= max(2, 0.1 * len(feats)))))
    if baro_unreliable:
        who += " · BAROMETER UNRELIABLE (does not follow the accelerometer): judge by accelerometer + the group's other phones"
    if sess.has_baro:
        _plot_overview(sess, feats, folder / "overview.png", who)
    clean = [{k: v for k, v in f.items() if k not in ("start_epoch_s", "end_epoch_s")}
             for f in feats]
    for f in clean:
        for lobe in f.get("lobes", []):
            lobe.pop("t", None)
    (folder / "features.json").write_text(json.dumps(
        {"experiment": eid, "username": meta.get("username"), "device": meta.get("device_model"),
         "gt_source": source, "has_barometer": sess.has_baro, "has_accelerometer": sess.has_acc,
         "baro_lag_applied_s": sess.baro_lag_s, "baro_lag_estimate_s": sess.baro_lag_raw_s,
         "baro_lag_corr": sess.baro_lag_corr, "baro_lag_corr_at_zero": sess.baro_lag_corr0,
         "baro_unreliable": baro_unreliable,
         "rides": clean}, indent=1, default=str))
    return clean


def group_members(group_id: str) -> list[int]:
    from pyramidElevatorApp.data.experimentGroups import store
    record = store.loadGroup(group_id)
    if record is not None:
        return [int(i) for i in record.group.ids]
    # No workspace record: the groups named in shaft_labels' descriptions
    # ("experiment-groups g... ·"), indexed in gt_review/groups_from_supabase.json.
    from pyramidElevatorApp.data.uiData import workspace
    index = workspace.root() / "gt_review" / "groups_from_supabase.json"
    if index.exists():
        groups = json.loads(index.read_text())
        if group_id in groups:
            return [int(i) for i in groups[group_id]["sessions"]]
    raise SystemExit(f"no group {group_id!r} in the workspace or {index}")


def _plot_group_ride(group_id: str, per: dict[int, dict], path: Path, context: float) -> None:
    """One GT ride on every phone of the group, each on its own clock
    (x = seconds from that phone's GT start; heights from the level before)."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for k, (eid, f) in enumerate(sorted(per.items())):
        sess = SESSIONS[eid]
        t0, t1 = f["start_ms"] / 1000.0, f["end_ms"] / 1000.0
        color = f"C{k % 10}"
        if sess.has_baro:
            sel = (sess.tb >= t0 - context) & (sess.tb <= t1 + context)
            base = sess.level(t0 - LEVEL_S, t0) or 0.0
            axes[0].plot(sess.tb[sel] - t0, sess.h[sel] - base, color=color, lw=1.2,
                         label=f"{eid} dh {f.get('dh_m')} m, {f['end_s']} s")
            axes[0].axvline(t1 - t0, color=color, lw=0.6, ls=":")
        if sess.has_acc:
            sel = (sess.ta >= t0 - context) & (sess.ta <= t1 + context)
            axes[1].plot(sess.ta[sel] - t0, sess.a_lp[sel], color=color, lw=0.9, label=str(eid))
    axes[0].axvline(0, color="k", lw=0.6)
    axes[0].set_ylabel("height from the level before (m)")
    axes[1].set_ylabel("|a|-g low-passed (m/s²)")
    axes[1].set_ylim(-1.5, 1.5)
    axes[1].set_xlabel("seconds from each phone's GT ride start (dotted: each phone's GT end)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    any_f = next(iter(per.values()))
    flags = sorted({x.split(":")[0] for f in per.values() for x in f["flags"]
                    if not x.startswith("note")})
    fig.suptitle(f"group {group_id} · ride {any_f['ride']} {any_f['start_clock']} {any_f['type']} "
                 f"GT {any_f.get('gt_height_m')} m · flags on some phone: {', '.join(flags) or '-'}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def review_group(group_id: str, out: Path, context: float) -> None:
    ids = group_members(group_id)
    folder = out / group_id
    folder.mkdir(parents=True, exist_ok=True)
    rides: dict[int, list[dict]] = {}
    for eid in ids:
        try:
            rides[eid] = review(eid, folder, context)
        except Exception as e:  # noqa: BLE001 — one broken recording shouldn't stop the group
            print(f"  recording {eid}: {type(e).__name__}: {e}")
    counts = {eid: len(r) for eid, r in rides.items()}
    print(f"== group {group_id}: recordings {ids}; GT rides per recording {counts}")
    n = max(counts.values(), default=0)
    if len(set(counts.values())) > 1:
        print("  !! the recordings have different numbers of GT rides: match rides by clock time, "
              "not by index")
    summary = []
    for i in range(n):
        per = {eid: r[i] for eid, r in rides.items() if i < len(r)}
        _plot_group_ride(group_id, per, folder / f"group_ride_{i:02d}.png", context)
        row = {"ride": i, "clock": next(iter(per.values()))["start_clock"],
               "type": next(iter(per.values()))["type"],
               "gt_height_m": next(iter(per.values())).get("gt_height_m"),
               "phones": {str(eid): {"dh_m": f.get("dh_m"), "dur_s": f["end_s"],
                                     "cruise_v": f.get("cruise_v"), "lobes": f.get("lobe_seq"),
                                     "flags": f["flags"]} for eid, f in per.items()}}
        summary.append(row)
        strong = sorted({x.split(":")[0] for f in per.values() for x in f["flags"]
                         if x.startswith(("MERGED", "NOT_ELEVATOR", "WRONG_SIGN", "SMALL"))})
        dhs = " ".join(f"{eid}:{f.get('dh_m')}" for eid, f in sorted(per.items()))
        print(f"  {i:2d} {row['clock']} {row['type']:4s} GT {row['gt_height_m']!s:>6}  dh {dhs}  "
              f"{'  <-- ' + ', '.join(strong) if strong else ''}")
    (folder / "group_summary.json").write_text(json.dumps(
        {"group": group_id, "recordings": ids, "rides": summary}, indent=1, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--group", help="an experiment group id: review all its recordings together")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--context", type=float, default=30.0, help="seconds shown around each ride")
    args = ap.parse_args(argv)
    if args.group:
        review_group(args.group, args.out, args.context)
        return 0
    if not args.ids:
        ap.error("give experiment ids or --group")
    for eid in args.ids:
        rides = review(eid, args.out, args.context)
        info = json.loads((args.out / str(eid) / "features.json").read_text())
        print(f"== experiment {eid}: {len(rides)} GT rides -> {args.out / str(eid)}  "
              f"barometer ahead of GT by {info['baro_lag_estimate_s']} s "
              f"(corr {info['baro_lag_corr']} vs {info['baro_lag_corr_at_zero']} unshifted, "
              f"applied {info['baro_lag_applied_s']} s)"
              + ("  ** BAROMETER UNRELIABLE **" if info["baro_unreliable"] else ""))
        for f in rides:
            print(f"  {f['ride']:2d} {f['start_clock']} {f['type']:4s} GT {f.get('gt_height_m')!s:>6} "
                  f"dh {f.get('dh_m')!s:>6} dur {f['end_s']:5.1f}s cruise {f.get('cruise_v')!s:>5} "
                  f"lobes {f.get('lobe_seq', '')!s:8s} walk {f.get('walk_share')!s:>4} "
                  f"gap {f.get('gap_before_s', '')!s:>6}  {'; '.join(f['flags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
