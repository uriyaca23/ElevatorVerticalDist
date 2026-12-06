"""Vectorized matched-filter primitives for the trapezoid template bank.

Drop-in replacements for the per-(W, f) Python loops that dominate
segmentation and prediction runtime:

* :func:`build_template_bank` — pre-build the (W, F) trapezoid kernel
  bank once (zero-padded to ``K_max``).
* :func:`gather_inner_at_peaks` — gather matched-filter inner products
  at a sparse list of sample indices, batched across (W, F). Replaces
  the per-(W, f, pair) kernel-build inside ``pair_filter.joint_pair_score``.
* :func:`score_pair_at_peaks` — closed-form shared-shape joint R²
  cube for a (i1, i2) pair across all (W, F).

All routines are bare numpy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .trapezoid_template import trapezoid_kernel


__all__ = [
    "TemplateBank", "build_template_bank",
    "gather_inner_at_peaks",
    "score_pair_at_peaks",
]


@dataclass
class TemplateBank:
    """Pre-built (W, F) template bank.

    ``tpls[w, f]`` is the unit-amplitude trapezoid kernel for ``W=grid_W[w]``
    and ``f=grid_F[f]``. Each row is zero-padded out to ``K_max`` so the
    whole bank can be FFT-convolved in one batched call. ``K_arr[w]`` is
    the actual support length per W, ``norm_t[w, f]`` the precomputed
    self-norm.
    """
    grid_W: np.ndarray   # [n_W]
    grid_F: np.ndarray   # [n_F]
    K_arr: np.ndarray    # [n_W] int — odd kernel length per W
    K_max: int
    half_max: int
    tpls: np.ndarray     # [n_W, n_F, K_max] float64 — zero-padded kernels
    norm_t: np.ndarray   # [n_W, n_F] float64
    dt: float


def build_template_bank(
    grid_W: np.ndarray, grid_F: np.ndarray, dt: float,
) -> TemplateBank:
    """Pre-compute the (W, F) trapezoid template bank for sample step ``dt``.

    Mirrors the ``K = max(3, round(2*W/dt)) | 1`` (force odd) kernel-size
    convention of :func:`pyramidElevatorDist.utils.trapezoid_template.match_one_template`.
    """
    grid_W = np.ascontiguousarray(grid_W, dtype=np.float64)
    grid_F = np.ascontiguousarray(grid_F, dtype=np.float64)
    n_W = grid_W.size
    n_F = grid_F.size
    K_arr = np.maximum(3, np.round(2.0 * grid_W / dt).astype(int))
    K_arr = np.where(K_arr % 2 == 0, K_arr + 1, K_arr)
    K_max = int(K_arr.max())
    half_max = K_max // 2

    tpls = np.zeros((n_W, n_F, K_max), dtype=np.float64)
    for wi in range(n_W):
        K = int(K_arr[wi])
        half = K // 2
        offset = half_max - half
        t_k = (np.arange(K) - half) * dt
        for fi in range(n_F):
            tpls[wi, fi, offset:offset + K] = trapezoid_kernel(
                t_k, 0.0, float(grid_W[wi]), float(grid_F[fi]),
            )
    norm_t = np.sum(tpls * tpls, axis=-1)
    return TemplateBank(
        grid_W=grid_W, grid_F=grid_F, K_arr=K_arr,
        K_max=K_max, half_max=half_max, tpls=tpls, norm_t=norm_t, dt=dt,
    )


# ---------------------------------------------------------------------------
# Pair scoring — gather inner / power at sparse peak indices
# ---------------------------------------------------------------------------

def gather_inner_at_peaks(
    a: np.ndarray, bank: TemplateBank, peaks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute inner / power / valid only at the requested peak indices.

    Returns ``(inner, power, valid)`` shaped ``(n_W, n_F, K_peaks)``,
    ``(n_W, K_peaks)``, ``(n_W, K_peaks)`` respectively. For each W,
    one matrix multiply gives all F templates' inner products at the
    requested centres -- essentially the exact same computation
    ``joint_pair_score`` was doing in a Python loop, but vectorized.
    """
    n = a.size
    K_peaks = peaks.size
    n_W, n_F, _ = bank.tpls.shape
    K_arr = bank.K_arr
    K_max = bank.K_max
    half_max = K_max // 2

    inner = np.full((n_W, n_F, K_peaks), np.nan)
    power = np.full((n_W, K_peaks), np.nan)
    valid = np.zeros((n_W, K_peaks), dtype=bool)
    if K_peaks == 0 or n == 0:
        return inner, power, valid

    a2 = a * a
    csum = np.concatenate(([0.0], np.cumsum(a2)))

    for wi in range(n_W):
        K = int(K_arr[wi])
        half = K // 2
        if K >= n:
            continue
        # Which peaks have a fully-contained ±half window?
        ok = (peaks >= half) & (peaks < n - half)
        if not ok.any():
            continue
        idx_ok = np.where(ok)[0]
        peaks_ok = peaks[idx_ok]
        # Build (K_ok, K) windows by fancy indexing.
        offsets = np.arange(-half, half + 1)
        win_idx = peaks_ok[:, None] + offsets[None, :]
        windows = a[win_idx]  # [K_ok, K]
        # Templates: tpls[wi, :, half_max-half : half_max+half+1] is [n_F, K]
        offset = half_max - half
        tpls_w = bank.tpls[wi, :, offset:offset + K]  # [n_F, K]
        # Inner product: (n_F, K) @ (K, K_ok) = (n_F, K_ok)
        # errstate only mutes warnings (values are unchanged): numpy 2.2 on
        # macOS/Accelerate raises spurious overflow/invalid/divide FP flags
        # here even though every input and output is finite.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            u_ok = tpls_w @ windows.T
        inner[wi, :, idx_ok] = u_ok.T  # idx assignment with axis=2 trick
        # Local power at each peak: cumsum range
        power[wi, idx_ok] = (
            csum[peaks_ok + half + 1] - csum[peaks_ok - half]
        )
        valid[wi, idx_ok] = power[wi, idx_ok] > 1e-9
    return inner, power, valid


def score_pair_at_peaks(
    inner: np.ndarray, power: np.ndarray, valid: np.ndarray,
    norm_t: np.ndarray,
    k1: int, k2: int, s1: float, s2: float,
) -> Optional[tuple[float, int, int, float, float, float, float]]:
    """Vectorized closed-form joint shared-shape (W, F) optimum for one pair.

    ``inner`` / ``power`` / ``valid`` come from :func:`gather_inner_at_peaks`.
    ``k1``/``k2`` are the column indices into those arrays; ``s1``/``s2``
    are the expected ±1 signs at the two lobes.

    Returns ``(score, wi*, fi*, A_abs, r2_1, r2_2, heatmap_energy)`` or
    ``None`` if no (W, F) cell satisfies the sign constraint.
    """
    n_W, n_F = norm_t.shape
    # Gather lobe vectors — (n_W, n_F)
    u1 = s1 * inner[:, :, k1]
    u2 = s2 * inner[:, :, k2]
    p1 = power[:, k1][:, None]                 # broadcast over F
    p2 = power[:, k2][:, None]
    valid_w = valid[:, k1] & valid[:, k2]      # [n_W]
    valid_grid = (valid_w[:, None]
                  & np.isfinite(u1) & np.isfinite(u2)
                  & (norm_t > 1e-9))
    sign_ok = (u1 > 0.0) & (u2 > 0.0)
    A_abs = (u1 + u2) / np.where(norm_t > 1e-9, 2.0 * norm_t, np.nan)
    A2 = A_abs * A_abs
    ss_1 = p1 - 2.0 * A_abs * u1 + A2 * norm_t
    ss_2 = p2 - 2.0 * A_abs * u2 + A2 * norm_t
    r2_1 = 1.0 - ss_1 / np.where(p1 > 1e-9, p1, np.nan)
    r2_2 = 1.0 - ss_2 / np.where(p2 > 1e-9, p2, np.nan)
    score = 0.5 * (r2_1 + r2_2)

    # Mask scoring cells: must be valid + sign-ok + A_abs > 0.
    grid_eligible = valid_grid & sign_ok & (A_abs > 0.0)
    score_masked = np.where(grid_eligible, score, -np.inf)

    if not np.isfinite(score_masked).any():
        return None

    flat_argmax = int(np.argmax(score_masked))
    wi_star, fi_star = np.unravel_index(flat_argmax, score_masked.shape)
    best_score = float(score_masked[wi_star, fi_star])
    if not np.isfinite(best_score):
        return None

    # Heatmap energy: mean of clamped joint R² across all valid cells
    # (matches the original semantics — sign-failing cells contribute 0,
    # invalid windows are dropped from the count).
    valid_for_energy = valid_grid  # contains both valid windows + finite norms
    contrib = np.where(grid_eligible & (score > 0.0), score, 0.0)
    contrib = np.where(valid_for_energy, contrib, 0.0)
    grid_cell_count = int(valid_for_energy.sum())
    heatmap_energy = float(contrib.sum() / max(grid_cell_count, 1))

    return (
        best_score,
        int(wi_star), int(fi_star),
        float(A_abs[wi_star, fi_star]),
        float(r2_1[wi_star, fi_star]),
        float(r2_2[wi_star, fi_star]),
        heatmap_energy,
    )
