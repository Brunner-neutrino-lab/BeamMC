"""
test_deadtime.py
----------------
Correctness and performance checks for the fast dead-time filter.

Run:  python test_deadtime.py
"""

import time
import numpy as np

import deadtime as dt


def _random_photons(n, sigma, xlim, ylim, rate, rng):
    x = rng.normal(0.0, sigma, size=n)
    y = rng.normal(0.0, sigma, size=n)
    t = dt.arrival_times_steady(n, rate, rng)
    return x, y, t


def test_matches_reference():
    """Fast and O(N^2) reference must agree photon-for-photon."""
    rng = np.random.default_rng(12345)
    pitch, xlim, ylim = 40.655e-6, 6.07e-3, 6.07e-3
    cases = 0
    for n in (1, 2, 50, 500, 3000):
        for sigma in (0.05e-3, 0.5e-3, 3.0e-3):     # tight, typical, overfilling
            for t_reset, rate in ((50e-9, 1e9), (200e-9, 1e11), (5e-9, 1e8)):
                x, y, t = _random_photons(n, sigma, xlim, ylim, rate, rng)
                n_fast, m_fast = dt.count_avalanches(
                    x, y, t, t_reset, pitch, xlim, ylim, return_mask=True)
                n_ref, m_ref = dt.count_avalanches_reference(
                    x, y, t, t_reset, pitch, xlim, ylim, return_mask=True)
                assert n_fast == n_ref, (
                    f"count mismatch n={n} sigma={sigma} t_reset={t_reset}: "
                    f"{n_fast} != {n_ref}")
                assert np.array_equal(m_fast, m_ref), "mask mismatch"
                cases += 1
    print(f"  matches reference on {cases} random configurations")


def test_hand_cases():
    """Explicit dead-time sequences in a single cell."""
    pitch, xlim, ylim = 1e-3, 10e-3, 10e-3
    tr = 1.0
    zeros = np.zeros(4)

    # all four photons in the same cell at 0, 0.5, 1.2, 1.4 (units of t_reset)
    t = np.array([0.0, 0.5, 1.2, 1.4])
    n, m = dt.count_avalanches(zeros, zeros, t, tr, pitch, xlim, ylim,
                               return_mask=True)
    assert list(m) == [True, False, True, False], m
    assert n == 2

    # exactly at the boundary: t = t_reset must fire (cell is live again)
    t = np.array([0.0, 1.0, 1.5, 2.0])
    n, m = dt.count_avalanches(zeros, zeros, t, tr, pitch, xlim, ylim,
                               return_mask=True)
    assert list(m) == [True, True, False, True], m

    # unsorted input must give the same answer as sorted
    t = np.array([1.4, 0.0, 1.2, 0.5])
    n2 = dt.count_avalanches(zeros, zeros, t, tr, pitch, xlim, ylim)
    assert n2 == 2, n2
    print("  hand-checked dead-time sequences OK")


def test_separate_cells_independent():
    """Cells must not block one another."""
    pitch, xlim, ylim = 1e-3, 10e-3, 10e-3
    x = np.array([0.0, 2.0e-3, 0.0, 2.0e-3])
    y = np.zeros(4)
    t = np.array([0.0, 0.1, 0.2, 0.3])          # all within one dead time
    n = dt.count_avalanches(x, y, t, 1.0, pitch, xlim, ylim)
    assert n == 2, f"expected one avalanche per cell, got {n}"
    print("  cells recover independently OK")


def test_off_device_discarded():
    """Photons outside the active area must not produce avalanches."""
    pitch, xlim, ylim = 1e-3, 10e-3, 10e-3
    x = np.array([0.0, 50e-3, -50e-3])
    y = np.array([0.0, 0.0, 0.0])
    t = np.array([0.0, 1e3, 2e3])
    n, m = dt.count_avalanches(x, y, t, 1e-9, pitch, xlim, ylim,
                               return_mask=True)
    assert n == 1 and m[0] and not m[1] and not m[2], (n, m)

    # a non-square device must not alias off-device photons onto real cells
    cell, inside = dt.assign_cells(np.array([0.0]), np.array([4.9e-3]),
                                   1e-3, 10e-3, 6e-3)
    assert not inside[0], "photon beyond ylim/2 should be outside"
    print("  off-device photons discarded OK")


def test_limits():
    """Physical limits: no dead time -> all fire; huge dead time -> one per cell."""
    rng = np.random.default_rng(7)
    pitch, xlim, ylim = 40.655e-6, 6.07e-3, 6.07e-3
    x, y, t = _random_photons(5000, 0.5e-3, xlim, ylim, 1e10, rng)
    _, inside = dt.assign_cells(x, y, pitch, xlim, ylim)

    n0 = dt.count_avalanches(x, y, t, 0.0, pitch, xlim, ylim)
    assert n0 == inside.sum(), (n0, inside.sum())

    n_inf = dt.count_avalanches(x, y, t, 1e9, pitch, xlim, ylim)
    cell, _ = dt.assign_cells(x, y, pitch, xlim, ylim)
    assert n_inf == len(np.unique(cell[inside])), (n_inf,)
    print("  zero / infinite dead-time limits OK")


def test_decay_sampler():
    """The decaying-pulse sampler must have the right mean and a falling rate."""
    rng = np.random.default_rng(3)
    tau_s = 200e-9
    t = dt.arrival_times_decay(200000, tau_s, rng)
    assert abs(t.mean() / tau_s - 1.0) < 0.02, t.mean() / tau_s
    early = np.sum(t < tau_s)
    late = np.sum((t >= tau_s) & (t < 2 * tau_s))
    assert early > 2 * late, (early, late)      # rate falls by e per tau_s
    print(f"  decaying-pulse sampler OK (mean/tau_s = {t.mean()/tau_s:.4f})")


def benchmark():
    print("\n  benchmark (Gaussian beam, sigma = 0.5 mm, t_reset = 50 ns):")
    print(f"    numba active: {dt.HAVE_NUMBA}")
    rng = np.random.default_rng(1)
    pitch, xlim, ylim = 40.655e-6, 6.07e-3, 6.07e-3

    # warm up the JIT so it is not charged to the first timing
    xw, yw, tw = _random_photons(100, 0.5e-3, xlim, ylim, 1e10, rng)
    dt.count_avalanches(xw, yw, tw, 50e-9, pitch, xlim, ylim)

    print(f"    {'N':>9} {'fast (s)':>10} {'reference (s)':>14} {'speed-up':>10}")
    for n in (1000, 5000, 20000, 100000, 1000000, 5000000):
        x, y, t = _random_photons(n, 0.5e-3, xlim, ylim, 1e10, rng)

        t0 = time.perf_counter()
        n_fast = dt.count_avalanches(x, y, t, 50e-9, pitch, xlim, ylim)
        t_fast = time.perf_counter() - t0

        if n <= 20000:
            t0 = time.perf_counter()
            n_ref = dt.count_avalanches_reference(x, y, t, 50e-9, pitch, xlim, ylim)
            t_ref = time.perf_counter() - t0
            assert n_fast == n_ref
            print(f"    {n:>9d} {t_fast:>10.4f} {t_ref:>14.4f} "
                  f"{t_ref/t_fast:>9.1f}x")
        else:
            print(f"    {n:>9d} {t_fast:>10.4f} {'(skipped)':>14} "
                  f"{'--':>10}")


if __name__ == '__main__':
    print("deadtime.py checks")
    test_hand_cases()
    test_separate_cells_independent()
    test_off_device_discarded()
    test_limits()
    test_decay_sampler()
    test_matches_reference()
    benchmark()
    print("\nALL TESTS PASSED")
