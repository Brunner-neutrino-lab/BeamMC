"""
analytic.py
-----------
Closed-form saturation response, for checking the Monte Carlo against.

Deliberately self-contained: BeamMC does not depend on the analysis code that
accompanies the paper, so this module duplicates a small amount of it. The two
must agree, and `examples/validate.py` is what checks that they do.

Starting from a single SPAD's Poisson response, the expected avalanche count
over a lattice of cells (dx, dy) and reset windows dt = tau is

    <N> = SUM [1 - exp(-PDE * U)]

which in the dense-lattice limit becomes an integral over the incident photon
flux density Phi. Writing kappa = PDE * dx * dy * tau and defining the
level-set measure a(phi) = area where Phi > phi, that integral is

    <N> = (kappa / dx dy) * INT_0^inf a(phi) exp(-kappa phi) dphi

so the response is kappa times the Laplace transform of a(phi). Everything
below is a special case, distinguished only by the shape of a(phi).

Note that dx*dy and tau enter only through the product dx*dy*tau: the scale
governing saturation is a cell-recovery area-time, which is why a recovery time
inferred from a saturation curve is only as good as the assumed cell pitch.
"""

import numpy as np
from scipy.special import expi

EULER_GAMMA = float(np.euler_gamma)

__all__ = ["ei_kernel", "gaussian_rate", "uniform_rate", "tail_law_exponent"]


def ei_kernel(c):
    """
    K(c) = gamma + ln(c) - Ei(-c), the kernel for any beam whose level-set
    measure is logarithmic in the flux (a 2D Gaussian, a 1D two-sided
    exponential, ...).

    Limits:  c << 1 -> c (linear);  c >> 1 -> gamma + ln c (logarithmic).
    """
    c = np.maximum(np.asarray(c, dtype=float), 1e-300)
    return EULER_GAMMA + np.log(c) - expi(-c)


def gaussian_rate(rate_gamma, tau, pde, sigma_x, sigma_y, pitch):
    """
    Avalanche rate for a static, centred 2D Gaussian beam.

        <R> = (2 pi sx sy / (pitch^2 tau)) * K(u)
        u   = PDE * R_gamma * pitch^2 * tau / (2 pi sx sy)

    u is the mean number of detected photons in the brightest cell per reset
    window, so u ~ 1 marks the onset of saturation. Assumes the device is large
    compared with the beam.
    """
    A = 2.0 * np.pi * sigma_x * sigma_y / (pitch ** 2 * tau)
    u = pde * rate_gamma * pitch ** 2 * tau / (2.0 * np.pi * sigma_x * sigma_y)
    return A * ei_kernel(u)


def uniform_rate(rate_gamma, tau, pde, n_cells):
    """
    Avalanche rate for uniform illumination -- the standard saturation law
    (Gruber et al., NIM A 737 (2014) 11), recovered here as the special case of
    a step-function level-set measure.
    """
    return (n_cells / tau) * (1.0 - np.exp(-pde * rate_gamma * tau / n_cells))


def tail_law_exponent(p):
    """
    For a beam with intensity tail Phi ~ r^-p (p > 2), the level-set measure is
    a(phi) ~ phi^(-2/p) and the deeply saturated response follows

        <N>  ~  Gamma(1 - 2/p) * (PDE N pitch^2)^(2/p)

    so the saturation exponent is fixed by the beam's tail exponent alone.
    Returns (exponent, coefficient). An Airy pattern has p = 3, giving exponent
    2/3 and coefficient Gamma(1/3) = 2.6789. A Gaussian is the p -> infinity
    limit, where the power law degenerates into a logarithm.
    """
    from scipy.special import gamma as _gamma
    if p <= 2:
        raise ValueError("tail must fall faster than r^-2 for the integral to converge")
    return 2.0 / p, float(_gamma(1.0 - 2.0 / p))
