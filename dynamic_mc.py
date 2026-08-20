"""
dynamic_mc.py
-------------
Time-resolved SiPM saturation Monte Carlo, built on the fast dead-time kernel
in `deadtime.py`.

This replaces the O(N^2) loop in `dynamicMC.py` / `dynamicMC_batch.py` and
fixes three things that biased the earlier results.

1.  SPEED.  The dead-time filter is O(N log N); see `test_deadtime.py` for the
    benchmark.  Exposures that were previously impossible now run in seconds,
    which matters because the two remaining fixes both need long exposures.

2.  POISSON THINNING.  Photons are sampled directly at the DETECTED rate
    PDE * R_gamma rather than generating every incident photon and discarding
    (1 - PDE) of them.  Thinning a Poisson process yields a Poisson process, so
    this is exact, and it cuts both memory and runtime by 1/PDE.

3.  THE FRESH-START TRANSIENT.  At t = 0 every cell is live, so the first few
    recovery times of an exposure produce more avalanches than steady state.
    The earlier runs used exposures of only 2-20 recovery times (the batch
    version split each exposure into ten pieces of duration/10), which biased
    the saturated end HIGH by of order 10%.  Here a burn-in window is discarded
    and the rate is measured over the remainder only.

    Measured convergence at 10^12 photons/s, as a fraction of the steady-state
    value: 1.09 at 2 recovery times, 1.04 at 5, 1.008 at 10, 1.000 by 50.
"""

import argparse
import json
import os
import time

import numpy as np

import deadtime as dt
import devices

DEVICE = devices.MICROFJ_60035
DEVICE_VUV4 = devices.VUV4_S13370


def gaussian_beam(n, sigma_x, sigma_y, rng):
    return rng.normal(0.0, sigma_x, n), rng.normal(0.0, sigma_y, n)


def measure_rate(rate_gamma, pde, tau, pitch, xlim, ylim, sigma_x, sigma_y,
                 rng, n_target=2_000_000, min_windows=25, burn_windows=5,
                 max_photons=60_000_000, beam=gaussian_beam):
    """
    Steady-state avalanche rate for a beam of incident photon rate `rate_gamma`.

    The exposure is made long enough both for statistics (`n_target` detected
    photons) and to outrun the fresh-start transient (`min_windows` recovery
    times), and the first `burn_windows` recovery times are discarded.

    Returns (rate, n_detected, duration, n_avalanches).
    """
    rate_det = pde * rate_gamma                    # Poisson thinning
    duration = max(n_target / rate_det, min_windows * tau)
    n_det = int(rate_det * duration)

    if n_det > max_photons:                        # trade statistics, not bias
        duration = max_photons / rate_det
        if duration < min_windows * tau:
            raise MemoryError(
                f"rate {rate_gamma:.1e}/s needs {int(rate_det*min_windows*tau):,} "
                f"photons for a {min_windows}-window exposure, above the "
                f"{max_photons:,} cap; raise max_photons or accept the transient")
        n_det = max_photons

    t = np.sort(rng.random(n_det) * duration)      # homogeneous Poisson on [0,T]
    x, y = beam(n_det, sigma_x, sigma_y, rng)

    _, mask = dt.count_avalanches(x, y, t, tau, pitch, xlim, ylim,
                                  return_mask=True)
    t_burn = burn_windows * tau
    n_av = int(np.sum(mask & (t > t_burn)))
    return n_av / (duration - t_burn), n_det, duration, n_av


def sweep(rates, pde=0.30, sigma=0.25e-3, device=None, seed=20260809, **kw):
    device = device or DEVICE
    rng = np.random.default_rng(seed)
    out = []
    for r in rates:
        t0 = time.perf_counter()
        rate, n_det, dur, n_av = measure_rate(
            r, pde, device['tau'], device['pitch'], device['xlim'],
            device['ylim'], sigma, sigma, rng, **kw)
        out.append(dict(rate_gamma=float(r), rate_avalanche=float(rate),
                        n_detected=n_det, duration_s=float(dur),
                        n_avalanches=n_av, wall_s=time.perf_counter() - t0))
        d = out[-1]
        print(f"  {r:>9.1e} -> {rate:>12.5e} /s   "
              f"({n_det:>10,} photons, T = {dur/device['tau']:7.1f} tau, "
              f"{d['wall_s']:6.2f} s)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', choices=('microfj', 'vuv4'), default='microfj')
    p.add_argument('--pde', type=float, default=0.30)
    p.add_argument('--sigma', type=float, default=0.25e-3, help='beam sigma (m)')
    p.add_argument('--lo', type=float, default=6, help='log10 lowest photon rate')
    p.add_argument('--hi', type=float, default=13, help='log10 highest photon rate')
    p.add_argument('--n-target', type=int, default=2_000_000)
    p.add_argument('--out', default='dynamic_mc_results.json')
    a = p.parse_args()

    device = DEVICE if a.device == 'microfj' else DEVICE_VUV4
    rates = np.logspace(a.lo, a.hi, int(a.hi - a.lo) + 1)

    print(f"device : {device['name']}  pitch {device['pitch']*1e6:.3f} um  "
          f"{device['xlim']*1e3:.2f} x {device['ylim']*1e3:.2f} mm")
    print(f"beam   : Gaussian sigma = {a.sigma*1e6:.1f} um   PDE = {a.pde}")
    print(f"numba  : {dt.HAVE_NUMBA}\n")

    t0 = time.perf_counter()
    rows = sweep(rates, pde=a.pde, sigma=a.sigma, device=device,
                 n_target=a.n_target)
    print(f"\nsweep complete in {time.perf_counter()-t0:.1f} s")

    with open(a.out, 'w') as fh:
        json.dump({'device': {k: (v if not isinstance(v, float) else float(v))
                              for k, v in device.items()},
                   'pde': a.pde, 'sigma_m': a.sigma, 'results': rows}, fh, indent=2)
    print(f"written: {os.path.abspath(a.out)}")


if __name__ == '__main__':
    main()
