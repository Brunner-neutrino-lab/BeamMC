"""
profiles.py
-----------
Spatial beam samplers for the Monte Carlo, and the matching flux densities for
the analytic model.

Every sampler has the signature  sampler(n, rng) -> (x, y)  in metres, centred
on the device. Build one with the factory functions below, e.g.

    beam = gaussian(sigma_x=0.5e-3, sigma_y=0.5e-3)
    x, y = beam(100000, np.random.default_rng(0))

Each factory also attaches a `.flux(x, y)` method giving the normalised flux
density (integral over the plane = 1), so the same object drives both the
simulation and the closed-form / numerical model.
"""

import numpy as np
from scipy.special import j0, j1

__all__ = ["gaussian", "uniform", "airy", "point_source"]


class _Beam:
    def __init__(self, sample, flux, label):
        self._sample, self.flux, self.label = sample, flux, label

    def __call__(self, n, rng):
        return self._sample(n, rng)

    def __repr__(self):
        return "<beam %s>" % self.label


# --------------------------------------------------------------------------

def gaussian(sigma_x, sigma_y=None):
    """Separable 2D Gaussian; level-set measure logarithmic -> Ei law."""
    sigma_y = sigma_x if sigma_y is None else sigma_y

    def sample(n, rng):
        return rng.normal(0.0, sigma_x, n), rng.normal(0.0, sigma_y, n)

    def flux(x, y):
        return (np.exp(-0.5 * (x / sigma_x) ** 2 - 0.5 * (y / sigma_y) ** 2)
                / (2.0 * np.pi * sigma_x * sigma_y))

    return _Beam(sample, flux,
                 "Gaussian sx=%.0f um sy=%.0f um" % (sigma_x * 1e6, sigma_y * 1e6))


def uniform(xlim, ylim):
    """Uniform over a rectangle; step level-set measure -> Gruber law."""
    def sample(n, rng):
        return (rng.uniform(-0.5 * xlim, 0.5 * xlim, n),
                rng.uniform(-0.5 * ylim, 0.5 * ylim, n))

    def flux(x, y):
        inside = (np.abs(x) <= 0.5 * xlim) & (np.abs(y) <= 0.5 * ylim)
        return inside / (xlim * ylim)

    return _Beam(sample, flux,
                 "uniform %.2f x %.2f mm" % (xlim * 1e3, ylim * 1e3))


def airy(a, u_max=4000.0, n_grid=200000):
    """
    Airy pattern I(r) = I0 [2 J1(r/a) / (r/a)]^2, first zero at r = 3.8317 a.

    Sampled by inverting the encircled-energy function
        E(u) = 1 - J0(u)^2 - J1(u)^2
    on a fine grid. The r^-3 envelope means 1 - E(u) ~ 2/(pi u), so the tail
    beyond u_max carries 2/(pi u_max) of the photons; for u_max = 4000 that is
    1.6e-4, and those land far off any device of interest anyway.

    Level-set measure ~ phi^(-2/3) -> 2/3 power-law saturation.
    """
    u = np.concatenate([np.linspace(0.0, 50.0, n_grid // 2),
                        np.geomspace(50.0, u_max, n_grid // 2)[1:]])
    cdf = 1.0 - j0(u) ** 2 - j1(u) ** 2
    cdf[0] = 0.0
    cdf = np.maximum.accumulate(cdf)              # guard tiny non-monotonicity
    cdf_max = cdf[-1]

    def sample(n, rng):
        p = rng.uniform(0.0, cdf_max, n)
        r = a * np.interp(p, cdf, u)
        th = rng.uniform(0.0, 2.0 * np.pi, n)
        return r * np.cos(th), r * np.sin(th)

    def flux(x, y):
        r = np.hypot(x, y)
        uu = r / a
        out = np.ones_like(uu)
        m = uu > 1e-9
        out[m] = (2.0 * j1(uu[m]) / uu[m]) ** 2
        return out / (4.0 * np.pi * a ** 2)

    return _Beam(sample, flux, "Airy a=%.0f um" % (a * 1e6))


def point_source(h):
    """
    Light emitted in all directions from a point at height h above the centre
    of the device, e.g. scintillation light from a localised energy deposit.
    Only direct light: no reflections, no refraction at the interface.

        I(r) = 1 / (2 pi h^2) (1 + r^2/h^2)^(-3/2)

    normalised to the half of the light that is emitted toward the device
    plane: n_gamma is half of the photons the source emits. The fraction of it inside a radius r is 1 - (1 + r^2/h^2)^(-1/2),
    which is inverted exactly (cos(theta) uniform on [0, 1]).

    The r^-3 tail gives the same 2/3 power-law saturation as the Airy pattern.
    """
    def sample(n, rng):
        c = 1.0 - rng.random(n)                   # cos(theta), on (0, 1]
        r = h * np.sqrt(1.0 / c ** 2 - 1.0)
        th = rng.uniform(0.0, 2.0 * np.pi, n)
        return r * np.cos(th), r * np.sin(th)

    def flux(x, y):
        return (1.0 + (np.asarray(x) ** 2 + np.asarray(y) ** 2) / h ** 2) ** -1.5 / (2.0 * np.pi * h ** 2)

    return _Beam(sample, flux, "point source h=%.0f um" % (h * 1e6))
