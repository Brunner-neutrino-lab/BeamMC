"""
pulse_mc.py
-----------
Monte Carlo of a SINGLE rectangular light pulse, from the short-pulse limit
(every struck cell fires once) to continuous illumination (a cell can fire
once per recovery time). Built on the dead-time kernel in `deadtime.py`.

A pulse of duration T carries `n_gamma` incident photons. The number detected
is Poisson(PDE * n_gamma) -- Poisson thinning, exactly as `dynamic_mc.py` --
arrival times are uniform on [0, T], and positions come from a `profiles`
sampler. T = 0 is a delta pulse: every photon arrives at the same instant, and
`deadtime.count_avalanches` then fires each struck cell exactly once (two
photons at the same time in the same cell are one avalanche; see its note on
simultaneous photons).

The expected count is known (`analytic.pulse_exact_lattice` for any T, and
`analytic.pulse_short_lattice` for T <= tau):

    T <= tau :  N = SUM_cells [1 - exp(-mu)]                    each struck cell fires once
    T >> tau :  N = (T/tau) SUM_cells u / (1 + u), u = mu tau/T     steady light

with mu = PDE n_gamma f_cell the mean number of detected photons in a cell and
f_cell the fraction of the beam falling on it. The first is EXACT for T <= tau:
no cell can recover before the pulse ends, so the count is the number of struck
cells whatever the arrival times.

Batching
--------
Pulses are laid end to end on one time axis, separated by gaps of 2 tau so
that every cell has recovered before the next pulse starts, and passed to the
dead-time kernel in one call. Per-pulse counts are recovered from the
avalanche mask. This keeps the O(N log N) kernel busy instead of paying Python
overhead per pulse, which matters when thousands of faint pulses are needed
for the statistics. The photons per call are capped by `max_photons`.

Statistics
----------
`simulate_pulse` runs a pilot batch of `min_repeats` pulses, estimates the
per-pulse spread, and adds pulses until the standard error of the mean is
below `rel_err` of the mean (or `max_repeats` is reached). Pass `repeats` to
run a fixed number instead.

Usage
-----
    python pulse_mc.py --profile gaussian --sigma 0.575e-3 \\
        --durations 0 0.1 1 10 100 --lo 3 --hi 6 --points 7 --out pulse.json

    import numpy as np, devices, profiles, pulse_mc
    dev = devices.MICROFJ_60035
    mean, err, n = pulse_mc.simulate_pulse(
        1e5, 100e-9, 0.36, dev['tau'], dev['pitch'], dev['xlim'], dev['ylim'],
        profiles.gaussian(0.5e-3), np.random.default_rng(0))
"""

import argparse
import json
import os
import time

import numpy as np

import deadtime as dt
import devices
import profiles

__all__ = ["run_pulses", "simulate_pulse", "sweep", "brightest_cell_mean"]

DEVICE = devices.MICROFJ_60035


def brightest_cell_mean(n_gamma, pde, pitch, beam):
    """
    Mean number of detected photons per pulse in the brightest cell,
    PDE * n_gamma * pitch^2 * max(flux). Every `profiles` beam peaks at the
    origin, so the peak flux is `beam.flux(0, 0)`. This is the natural
    fluence variable: 1 marks the onset of saturation for a delta pulse.
    """
    return pde * np.asarray(n_gamma, dtype=float) * pitch ** 2 * float(beam.flux(0.0, 0.0))


def run_pulses(n_pulses, n_gamma, duration, pde, tau, pitch, xlim, ylim, beam,
               rng, max_photons=30_000_000):
    """
    Simulate `n_pulses` independent pulses and return the avalanche count of
    each one (int64 array of length `n_pulses`).

    `beam` is a callable (n, rng) -> (x, y) in metres; see `profiles.py`.
    Pulses are batched onto one time axis with gaps of 2 tau between them,
    at most `max_photons` detected photons per kernel call.
    """
    if duration < 0:
        raise ValueError("duration must be >= 0")
    mu = pde * n_gamma                                  # detected photons per pulse
    per_call = max(1, int(max_photons // max(mu, 1.0)))
    spacing = duration + 2.0 * tau                      # > tau: all cells live again
    counts = np.zeros(n_pulses, dtype=np.int64)

    done = 0
    while done < n_pulses:
        m = min(per_call, n_pulses - done)
        n_det = rng.poisson(mu, size=m)                 # Poisson thinning
        total = int(n_det.sum())
        if total > 0:
            pulse = np.repeat(np.arange(m), n_det)
            t = pulse * spacing
            if duration > 0:
                t = t + rng.random(total) * duration    # uniform on [0, T]
            x, y = beam(total, rng)
            _, mask = dt.count_avalanches(x, y, t, tau, pitch, xlim, ylim,
                                          return_mask=True)
            counts[done:done + m] = np.bincount(pulse, weights=mask,
                                                minlength=m).astype(np.int64)
        done += m
    return counts


def simulate_pulse(n_gamma, duration, pde, tau, pitch, xlim, ylim, beam, rng,
                   repeats=None, rel_err=0.005, min_repeats=30,
                   max_repeats=2_000_000, max_photons=30_000_000,
                   pilot_photons=5_000_000):
    """
    Mean avalanche count per pulse of `n_gamma` incident photons spread
    uniformly over `duration` seconds (0 = delta pulse).

    Returns (mean, std_of_mean, n_repeats). With `repeats` given, exactly that
    many pulses are simulated; otherwise pulses are added until the standard
    error of the mean is below `rel_err` * mean, starting from a pilot of
    `min_repeats` pulses -- fewer (never below 4) when a pulse alone carries
    more than `pilot_photons` / `min_repeats` photons, since such bright
    pulses are already far inside the target -- and stopping at `max_repeats`.
    The pilot should not be too small: the spread estimated from n pulses is
    itself uncertain by ~1/sqrt(2n), and a low estimate stops the loop early
    with an error bar that is too short.
    """
    kw = dict(max_photons=max_photons)
    args = (n_gamma, duration, pde, tau, pitch, xlim, ylim, beam, rng)

    if repeats is not None:
        counts = run_pulses(int(repeats), *args, **kw)
    else:
        n_pilot = int(np.clip(np.ceil(pilot_photons / max(pde * n_gamma, 1.0)),
                              4, min_repeats))
        counts = run_pulses(n_pilot, *args, **kw)
        for _ in range(4):                              # a few rounds of refinement
            mean, std = counts.mean(), counts.std(ddof=1)
            if mean <= 0.0:
                break
            need = min(int(np.ceil((std / (mean * rel_err)) ** 2)), int(max_repeats))
            if counts.size >= need:
                break
            counts = np.concatenate([counts, run_pulses(need - counts.size, *args, **kw)])

    n = counts.size
    mean = float(counts.mean())
    err = float(counts.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, err, int(n)


def sweep(n_gammas, durations, pde=0.36, beam=None, device=None, seed=20260905,
          verbose=True, **kw):
    """
    Simulate every (n_gamma, duration) pair on the grid.

    `durations` are in seconds. `beam` is a `profiles` sampler (default: the
    device-filling uniform beam). Returns a list of dicts, one per pair, with
    n_gamma, duration_s, n_detected_mean, mean, err, n_repeats and wall_s.
    Extra keywords go to `simulate_pulse` (rel_err, min_repeats, ...).
    """
    device = device or DEVICE
    beam = beam or profiles.uniform(device['xlim'], device['ylim'])
    rng = np.random.default_rng(seed)
    out = []
    for T in durations:
        for ng in n_gammas:
            t0 = time.perf_counter()
            mean, err, n = simulate_pulse(
                ng, T, pde, device['tau'], device['pitch'], device['xlim'],
                device['ylim'], beam, rng, **kw)
            out.append(dict(n_gamma=float(ng), duration_s=float(T),
                            n_detected_mean=float(pde * ng), mean=mean, err=err,
                            n_repeats=n, wall_s=time.perf_counter() - t0))
            if verbose:
                print("  T = %7.2f tau  n_gamma = %9.3e  ->  N = %11.2f +- %8.2f  "
                      "(%7d pulses, %5.1f s)"
                      % (T / device['tau'], ng, mean, err, n, out[-1]['wall_s']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', choices=sorted(devices.DEVICES), default='microfj')
    p.add_argument('--pde', type=float, default=0.36)
    p.add_argument('--profile', choices=('uniform', 'gaussian', 'airy', 'point'),
                   default='uniform')
    p.add_argument('--sigma', type=float, default=0.575e-3,
                   help='Gaussian beam sigma (m)')
    p.add_argument('--airy-scale', type=float, default=0.15e-3,
                   help='Airy scale a (m); first zero at 3.83 a')
    p.add_argument('--height', type=float, default=1e-3,
                   help='height of a point source above the device (m)')
    p.add_argument('--durations', type=float, nargs='+',
                   default=[0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
                   help='pulse durations in units of tau (0 = delta pulse)')
    p.add_argument('--lo', type=float, default=3.0, help='log10 lowest n_gamma')
    p.add_argument('--hi', type=float, default=7.0, help='log10 highest n_gamma')
    p.add_argument('--points', type=int, default=9, help='number of n_gamma values')
    p.add_argument('--rel-err', type=float, default=0.005,
                   help='target standard error of the mean, relative')
    p.add_argument('--seed', type=int, default=20260905)
    p.add_argument('--out', default='pulse_mc_results.json')
    a = p.parse_args()

    device = devices.get(a.device)
    if a.profile == 'gaussian':
        beam = profiles.gaussian(a.sigma)
    elif a.profile == 'airy':
        beam = profiles.airy(a.airy_scale)
    elif a.profile == 'point':
        beam = profiles.point_source(a.height)
    else:
        beam = profiles.uniform(device['xlim'], device['ylim'])

    n_gammas = np.logspace(a.lo, a.hi, a.points)
    durations = np.asarray(a.durations, dtype=float) * device['tau']

    print("device : %s" % devices.describe(device))
    print("beam   : %s   PDE = %g" % (beam.label, a.pde))
    print("numba  : %s\n" % dt.HAVE_NUMBA)

    t0 = time.perf_counter()
    rows = sweep(n_gammas, durations, pde=a.pde, beam=beam, device=device,
                 seed=a.seed, rel_err=a.rel_err)
    print("\nsweep complete in %.1f s" % (time.perf_counter() - t0))

    with open(a.out, 'w') as fh:
        json.dump({'device': device['name'], 'pde': a.pde, 'beam': beam.label,
                   'tau_s': device['tau'], 'rel_err': a.rel_err, 'seed': a.seed,
                   'results': rows}, fh, indent=2)
    print("written: %s" % os.path.abspath(a.out))


if __name__ == '__main__':
    main()
