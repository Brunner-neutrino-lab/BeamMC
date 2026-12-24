"""
test_profiles.py
----------------
Checks of the beam samplers and of the point-source formulas. Runs in seconds:

    python test_profiles.py
"""
import numpy as np

import analytic
import deadtime as dt
import devices
import dynamic_mc
import profiles

DEV = devices.MICROFJ_60035
BEAMS = [profiles.uniform(DEV['xlim'], DEV['ylim']), profiles.gaussian(0.575e-3),
         profiles.airy(0.15e-3), profiles.point_source(1e-3)]


def test_sampler_matches_flux(n=2_000_000):
    """Photons per coarse tile against the integral of the flux density."""
    rng = np.random.default_rng(1)
    edges = np.linspace(-0.5 * DEV['xlim'], 0.5 * DEV['xlim'], 13)
    fine = (np.arange(12 * 60) + 0.5) / (12 * 60) * DEV['xlim'] - 0.5 * DEV['xlim']
    X, Y = np.meshgrid(fine, fine, indexing='ij')
    dA = (fine[1] - fine[0]) ** 2
    for beam in BEAMS:
        x, y = beam(n, rng)
        got = np.histogram2d(x, y, bins=(edges, edges))[0]
        want = n * beam.flux(X, Y).reshape(12, 60, 12, 60).sum(axis=(1, 3)) * dA
        keep = want > 25
        chi2 = np.sum((got[keep] - want[keep]) ** 2 / want[keep]) / keep.sum()
        assert 0.7 < chi2 < 1.35, (beam.label, chi2)
        print("sampler against flux   %-28s chi2 per tile %.2f (%d tiles)" % (beam.label, chi2, keep.sum()))


def test_point_source_closed_forms():
    """Exact formulas against direct integration over a very large plane."""
    h, pitch, tau = 1e-3, DEV['pitch'], DEV['tau']
    s = np.concatenate([np.linspace(1, 50, 400_001), np.geomspace(50, 1e9, 400_001)[1:]])   # 1 + r^2/h^2
    integrate = lambda f: np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(s))
    for u0 in (0.01, 0.3, 1.0, 10.0, 300.0):
        u = u0 * s ** -1.5
        tail = 2 * u0 / np.sqrt(s[-1])
        area = np.pi * h ** 2 / pitch ** 2
        a = analytic.point_source_pulse(u0, h, pitch) / (area * (integrate(1 - np.exp(-u)) + tail)) - 1
        b = analytic.point_source_rate_unsync(u0, h, pitch, tau) * tau / (area * (integrate(u / (1 + u)) + tail)) - 1
        assert max(abs(a), abs(b)) < 1e-5, (u0, a, b)
    print("point-source formulas  agree with the integral to 1e-5, u0 = 0.01 to 300")


def test_stagger_removes_start_up():
    """One occupancy for all cells: the rate must be u/(1+u) per cell."""
    rng = np.random.default_rng(2)
    n_cells, u = 149 ** 2, 30.0
    rate = u * DEV['xlim'] * DEV['ylim'] / DEV['pitch'] ** 2 / (0.36 * DEV['tau'])
    want = n_cells * u / (1 + u) / DEV['tau']
    for stagger in (False, True):
        got = dynamic_mc.measure_rate(rate, 0.36, DEV['tau'], DEV['pitch'], DEV['xlim'], DEV['ylim'],
                                      BEAMS[0], rng, n_target=100_000, min_windows=16, burn_windows=6, stagger=stagger)[0]
        print("start of the run       u = %g, stagger=%-5s rate / expected - 1 = %+.2e" % (u, stagger, got / want - 1))
    assert abs(got / want - 1) < 1.2e-3           # about 3.5 standard errors


if __name__ == '__main__':
    print("numba:", dt.HAVE_NUMBA)
    test_sampler_matches_flux()
    test_point_source_closed_forms()
    test_stagger_removes_start_up()
    print("all passed")
