"""
dynamic_mc.py
-------------
Time-resolved SiPM saturation Monte Carlo, built on the fast dead-time kernel
in `deadtime.py`.

This replaces the O(N^2) loop in `legacy/dynamicMC*.py` and fixes three things
that biased the earlier results.

1.  SPEED.  The dead-time filter is O(N log N); see `test_deadtime.py`.
    Exposures that were previously impossible now run in seconds, which
    matters because the two remaining fixes both need long exposures.

2.  POISSON THINNING.  Photons are sampled directly at the DETECTED rate
    PDE * R_gamma rather than generating every incident photon and discarding
    (1 - PDE) of them. Thinning a Poisson process yields a Poisson process, so
    this is exact, and it cuts both memory and runtime by 1/PDE.

3.  THE FRESH-START TRANSIENT.  At t = 0 every cell is live, so the first few
    recovery times of an exposure produce more avalanches than steady state.
    The earlier runs used exposures of only 2-20 recovery times, biasing the
    saturated end HIGH by of order 10%. Here a burn-in window is discarded and
    the rate is measured over the remainder only.

    Measured convergence at 10^12 photons/s, as a fraction of steady state:
    1.09 at 2 recovery times, 1.04 at 5, 1.008 at 10, 1.000 by 50.

Any spatial profile from `profiles.py` can be used:

    import profiles, dynamic_mc
    rows = dynamic_mc.sweep(rates, pde=0.36, beam=profiles.airy(150e-6))
"""

import argparse
import json
import os
import time

import numpy as np

import deadtime as dt
import devices
import profiles

DEVICE = devices.MICROFJ_60035
DEVICE_VUV4 = devices.VUV4_S13370


def measure_rate(rate_gamma, pde, tau, pitch, xlim, ylim, beam, rng,
                 n_target=2_000_000, min_windows=25, burn_windows=5,
                 max_photons=60_000_000, stagger=False):
    """
    Steady-state avalanche rate for a beam of incident photon rate `rate_gamma`.

    `beam` is a callable (n, rng) -> (x, y) in metres; see `profiles.py`.

    The exposure is made long enough both for statistics (`n_target` detected
    photons) and to outrun the fresh-start transient (`min_windows` recovery
    times), and the first `burn_windows` recovery times are discarded.

    `stagger` lets every cell see the light from its own random moment, the sum
    of three uniform random times of up to tau each. Without it all cells start
    ready at t = 0, and at high occupancy they keep firing nearly in step for
    many recovery times (the spread per cycle is only tau/u), which a burn-in
    does not remove. The sum of three spreads the cells smoothly over the cycle
    tau (1 + 1/u) without using its length; one uniform time leaves a bias of
    order 1e-3 at high occupancy. Use burn_windows >= 6 with it.

    Returns (rate, n_detected, duration, n_avalanches).
    """
    rate_det = pde * rate_gamma                    # Poisson thinning
    duration = max(n_target / rate_det, min_windows * tau)
    n_det = int(rate_det * duration)

    if n_det > max_photons:                        # trade statistics, not bias
        duration = max_photons / rate_det
        if duration < min_windows * tau:
            raise MemoryError(
                "rate %.1e/s needs %s photons for a %d-window exposure, above "
                "the %s cap; raise max_photons or accept the transient"
                % (rate_gamma, format(int(rate_det * min_windows * tau), ","),
                   min_windows, format(max_photons, ",")))
        n_det = max_photons

    t = np.sort(rng.random(n_det) * duration)      # homogeneous Poisson on [0,T]
    x, y = beam(n_det, rng)

    if stagger:
        cell, inside = dt.assign_cells(x, y, pitch, xlim, ylim)
        n_cells = int(round(xlim / pitch)) * int(round(ylim / pitch))
        start = rng.random((3, n_cells)).sum(axis=0) * tau
        keep = inside.copy()
        keep[inside] = t[inside] >= start[cell[inside]]
        x, y, t = x[keep], y[keep], t[keep]

    _, mask = dt.count_avalanches(x, y, t, tau, pitch, xlim, ylim,
                                  return_mask=True)
    t_burn = burn_windows * tau
    n_av = int(np.sum(mask & (t > t_burn)))
    return n_av / (duration - t_burn), n_det, duration, n_av


def sweep(rates, pde=0.30, beam=None, sigma=0.25e-3, device=None,
          seed=20260809, verbose=True, **kw):
    """
    Measure the avalanche rate at each incident rate in `rates`.

    `beam` is a `profiles` sampler; if None, a symmetric Gaussian of width
    `sigma` is used. Returns a list of dicts, one per rate.
    """
    device = device or DEVICE
    beam = beam or profiles.gaussian(sigma)
    rng = np.random.default_rng(seed)
    out = []
    for r in rates:
        t0 = time.perf_counter()
        rate, n_det, dur, n_av = measure_rate(
            r, pde, device['tau'], device['pitch'], device['xlim'],
            device['ylim'], beam, rng, **kw)
        out.append(dict(rate_gamma=float(r), rate_avalanche=float(rate),
                        n_detected=n_det, duration_s=float(dur),
                        n_avalanches=n_av, wall_s=time.perf_counter() - t0))
        if verbose:
            d = out[-1]
            print("  %9.1e -> %12.5e /s   (%12s photons, T = %7.1f tau, %6.2f s)"
                  % (r, rate, format(n_det, ","), dur / device['tau'], d['wall_s']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', choices=('microfj', 'vuv4'), default='microfj')
    p.add_argument('--pde', type=float, default=0.30)
    p.add_argument('--profile', choices=('gaussian', 'uniform', 'airy', 'point'),
                   default='gaussian')
    p.add_argument('--sigma', type=float, default=0.25e-3,
                   help='Gaussian beam sigma (m)')
    p.add_argument('--airy-scale', type=float, default=0.15e-3,
                   help='Airy scale a (m); first zero at 3.83 a')
    p.add_argument('--height', type=float, default=1e-3,
                   help='height of a point source above the device (m)')
    p.add_argument('--lo', type=float, default=6, help='log10 lowest photon rate')
    p.add_argument('--hi', type=float, default=13, help='log10 highest photon rate')
    p.add_argument('--points', type=int, default=None,
                   help='number of rates (default: one per decade)')
    p.add_argument('--n-target', type=int, default=2_000_000)
    p.add_argument('--out', default='dynamic_mc_results.json')
    a = p.parse_args()

    device = DEVICE if a.device == 'microfj' else DEVICE_VUV4
    n_pts = a.points or int(a.hi - a.lo) + 1
    rates = np.logspace(a.lo, a.hi, n_pts)

    if a.profile == 'gaussian':
        beam = profiles.gaussian(a.sigma)
    elif a.profile == 'uniform':
        beam = profiles.uniform(device['xlim'], device['ylim'])
    elif a.profile == 'point':
        beam = profiles.point_source(a.height)
    else:
        beam = profiles.airy(a.airy_scale)

    print("device : %s" % devices.describe(device))
    print("beam   : %s   PDE = %g" % (beam.label, a.pde))
    print("numba  : %s\n" % dt.HAVE_NUMBA)

    t0 = time.perf_counter()
    rows = sweep(rates, pde=a.pde, beam=beam, device=device, n_target=a.n_target,
                 stagger=True, burn_windows=6)
    print("\nsweep complete in %.1f s" % (time.perf_counter() - t0))

    with open(a.out, 'w') as fh:
        json.dump({'device': device['name'], 'pde': a.pde, 'beam': beam.label,
                   'results': rows}, fh, indent=2)
    print("written: %s" % os.path.abspath(a.out))


if __name__ == '__main__':
    main()
