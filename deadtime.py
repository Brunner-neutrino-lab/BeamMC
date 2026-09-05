"""
deadtime.py
-----------
Fast non-paralyzable dead-time filter for the time-resolved SiPM Monte Carlo.

Physics
-------
Each microcell is an independent SPAD. When a detected photon triggers an
avalanche the cell is blind for a recovery time `t_reset`; photons arriving in
that window are lost and, in a non-paralyzable model, do NOT extend the dead
time. The cell becomes live again exactly `t_reset` after the avalanche that
started the dead period.

Crucially, each cell keeps its own clock. That is what makes this simulation a
genuine test of the analytic model, which assumes all cells reset on a common
clock (see the synchronised-reset assumption in the manuscript).

Algorithm
---------
The reference implementation, kept here as `count_avalanches_reference`, walks
the time-ordered photon list and for each surviving photon scans the ENTIRE
list for same-cell photons inside its dead window. That is O(N^2): at
N = 10^5 it performs ~10^10 element operations.

The fast implementation sorts photons by (cell, time) once — O(N log N) — and
then makes a single linear pass, carrying the last avalanche time within the
current cell. Because the sort groups each cell's photons contiguously and in
time order, the greedy non-paralyzable rule reduces to one comparison per
photon:

    if the photon starts a new cell            -> it fires
    elif t - last_fire_in_this_cell >= t_reset -> it fires
    else                                       -> it is lost to pile-up

The two implementations are exercised against each other in `test_deadtime.py`.

`numba` is used to compile the scan when available, but is optional; the pure
Python fallback is a few times slower and still vastly faster than O(N^2).

Note on simultaneous photons
----------------------------
The original implementation used a strict `time_difference > 0` test, so two
photons striking the same cell at *exactly* the same instant would both be
counted as separate avalanches. That is unphysical — one cell produces one
avalanche — and this implementation counts it once. For continuously
distributed arrival times the case has probability zero and the two agree.
"""

import numpy as np

__all__ = [
    "assign_cells",
    "count_avalanches",
    "count_avalanches_reference",
    "arrival_times_steady",
    "arrival_times_decay",
]

# --------------------------------------------------------------------------
# Optional numba acceleration
# --------------------------------------------------------------------------

def _deadtime_scan_py(cell_sorted, t_sorted, t_reset, fires):
    """Single linear pass over (cell, time)-sorted photons."""
    n = cell_sorted.shape[0]
    if n == 0:
        return
    current_cell = cell_sorted[0]
    last_fire = t_sorted[0]
    fires[0] = True
    for i in range(1, n):
        c = cell_sorted[i]
        ti = t_sorted[i]
        if c != current_cell:
            current_cell = c
            last_fire = ti
            fires[i] = True
        elif ti - last_fire >= t_reset:
            last_fire = ti
            fires[i] = True
        # otherwise the cell is still dead and the photon is lost


try:                                          # pragma: no cover
    from numba import njit
    _deadtime_scan = njit(cache=True, fastmath=False)(_deadtime_scan_py)
    HAVE_NUMBA = True
except Exception:                             # pragma: no cover
    _deadtime_scan = _deadtime_scan_py
    HAVE_NUMBA = False


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def assign_cells(x, y, pitch, xlim, ylim):
    """
    Map photon positions to a flat microcell index.

    The device spans [-xlim/2, xlim/2] x [-ylim/2, ylim/2] and is tiled by
    square cells of side `pitch`.  `pitch` is the TILING PERIOD (the repeating
    unit cell), not the photosensitive dimension — the fill factor belongs in
    the PDE, not the geometry.

    Photons landing outside the device are flagged rather than wrapped. The
    previous implementation computed an index for them anyway, using a row
    stride derived from the x extent, which could alias off-device photons onto
    real cells whenever ylim > xlim.

    Returns
    -------
    cell   : int64 array, flat index (meaningless where `inside` is False)
    inside : bool array, True for photons that landed on the device
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    n_x = int(round(xlim / pitch))
    n_y = int(round(ylim / pitch))

    ix = np.floor((x + 0.5 * xlim) / pitch).astype(np.int64)
    iy = np.floor((y + 0.5 * ylim) / pitch).astype(np.int64)

    inside = (ix >= 0) & (ix < n_x) & (iy >= 0) & (iy < n_y)
    cell = ix * n_y + iy          # row stride from the y extent, not the x one
    return cell, inside


# --------------------------------------------------------------------------
# Dead-time filters
# --------------------------------------------------------------------------

def count_avalanches(x, y, t, t_reset, pitch, xlim, ylim, return_mask=False):
    """
    Apply per-cell non-paralyzable dead time. O(N log N).

    Parameters
    ----------
    x, y     : photon positions (m), same length
    t        : photon arrival times (s), any order
    t_reset  : microcell recovery time (s)
    pitch    : microcell tiling period (m)
    xlim, ylim : device extent (m)
    return_mask : also return the per-photon avalanche mask

    Returns
    -------
    n_avalanches (int), or (n_avalanches, mask) if `return_mask`.
    `mask` is in the caller's original photon order and is False for photons
    that missed the device.
    """
    t = np.asarray(t, dtype=np.float64)
    cell, inside = assign_cells(x, y, pitch, xlim, ylim)

    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return (0, np.zeros(t.shape, dtype=bool)) if return_mask else 0

    cell_in, t_in = cell[idx], t[idx]

    # Sort by cell first, then by time within the cell. np.lexsort((t, cell))
    # gives exactly this order but is slow beyond ~10^6 photons (its second
    # pass walks the first key indirectly). The same order follows exactly
    # from ONE integer key, cell * N + rank, where rank is the photon's
    # position in time order; two quicksorts, no indirection. Photons with
    # identical times in one cell get an arbitrary relative order, which
    # cannot change the count (they are interchangeable).
    n_in = idx.size
    if int(cell_in.max()) * n_in + n_in < np.iinfo(np.int64).max:
        rank = np.empty(n_in, dtype=np.int64)
        rank[np.argsort(t_in, kind='quicksort')] = np.arange(n_in, dtype=np.int64)
        order = np.argsort(cell_in * n_in + rank, kind='quicksort')
        del rank
    else:                                         # pragma: no cover
        order = np.lexsort((t_in, cell_in))
    fires_sorted = np.zeros(order.size, dtype=bool)
    _deadtime_scan(np.ascontiguousarray(cell_in[order]),
                   np.ascontiguousarray(t_in[order]),
                   float(t_reset), fires_sorted)

    mask = np.zeros(t.shape, dtype=bool)
    mask[idx[order]] = fires_sorted
    n = int(fires_sorted.sum())
    return (n, mask) if return_mask else n


def count_avalanches_reference(x, y, t, t_reset, pitch, xlim, ylim,
                               return_mask=False):
    """
    O(N^2) reference implementation, kept for validation only.

    Reproduces the logic of the original `simulate_laser_pulse_optimized`:
    walk the time-ordered photons and, for each one that has not already been
    swallowed by an earlier dead period, mark every same-cell photon inside its
    recovery window.

    Do not use for production runs — see `count_avalanches`.
    """
    t = np.asarray(t, dtype=np.float64)
    cell, inside = assign_cells(x, y, pitch, xlim, ylim)

    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return (0, np.zeros(t.shape, dtype=bool)) if return_mask else 0

    order = idx[np.argsort(t[idx], kind='stable')]
    c_s, t_s = cell[order], t[order]

    lost = np.zeros(order.size, dtype=bool)
    for i in range(order.size):
        if lost[i]:
            continue
        dt = t_s - t_s[i]
        lost |= (dt > 0) & (dt < t_reset) & (c_s == c_s[i])

    mask = np.zeros(t.shape, dtype=bool)
    mask[order] = ~lost
    n = int((~lost).sum())
    return (n, mask) if return_mask else n


# --------------------------------------------------------------------------
# Temporal profiles
# --------------------------------------------------------------------------

def arrival_times_steady(n, rate, rng=None):
    """
    Homogeneous Poisson arrivals at a constant rate (steady illumination).

    Built as the cumulative sum of exponential inter-arrival times, so the
    exposure duration is n/rate on average.
    """
    rng = np.random.default_rng() if rng is None else rng
    return np.cumsum(rng.exponential(1.0 / rate, size=n))


def arrival_times_decay(n, tau_s, rng=None):
    """
    Arrivals from an exponentially decaying pulse of time constant `tau_s`
    — the scintillation case.

    Sampling arrival times DIRECTLY from Exp(tau_s), rather than accumulating
    inter-arrival times, gives an inhomogeneous Poisson process whose rate
    falls as exp(-t/tau_s).  That is the distinction between this and
    `arrival_times_steady`, and it is the run that probes the analytic model's
    synchronised-reset assumption as tau_s approaches t_reset.
    """
    rng = np.random.default_rng() if rng is None else rng
    return rng.exponential(tau_s, size=n)
