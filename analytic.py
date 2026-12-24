"""
analytic.py
-----------
Closed-form saturation response, for checking the Monte Carlo against.

Deliberately self-contained: BeamMC does not depend on the analysis code that
accompanies the paper, so this module duplicates a small amount of it. The two
must agree, and `examples/validate.py` is what checks that they do.

Two models of steady light are in this file. The accompanying paper uses a dead
time for each cell, rate r / (1 + r tau): the functions ending in `_unsync`
and `*_exact*`, in the second half. The first half treats steady light as a
series of reset windows shared by all cells, which is up to 17% too high; it is
kept for comparison. For a pulse shorter than tau its count is exact.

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
from scipy.special import expi, gammainc

EULER_GAMMA = float(np.euler_gamma)

__all__ = ["ei_kernel", "gaussian_rate", "uniform_rate", "tail_law_exponent",
           "continuum_rate", "device_grid", "profile_rate",
           "pulse_short", "pulse_continuous", "lattice_fractions",
           "pulse_short_lattice", "pulse_continuous_lattice",
           "pulse_short_uniform", "pulse_continuous_uniform",
           "cell_count_square", "cell_count_any", "pulse_exact_lattice",
           "continuum_rate_unsync", "gaussian_rate_unsync", "uniform_rate_unsync",
           "gaussian_pulse_exact", "point_source_pulse", "point_source_rate_unsync"]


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


# --------------------------------------------------------------------------
# General case: numerical integration of the continuum model
# --------------------------------------------------------------------------

def continuum_rate(rate_gamma, tau, pde, pitch, flux, dA):
    """
    Avalanche rate for an ARBITRARY illumination profile, by direct numerical
    integration of the continuum model:

        <R> = SUM_pixels  dA / (pitch^2 tau) * [1 - exp(-PDE R_gamma phi pitch^2 tau)]

    Parameters
    ----------
    rate_gamma : incident photon rate (1/s), scalar or array
    flux       : normalised flux density on a grid (integral over the plane = 1),
                 any shape; only pixels ON the device should be included
    dA         : area of one grid pixel (m^2); must be <= pitch^2 to resolve
                 the cell scale, and fine enough to resolve the beam

    This is the paper's central claim in code: no closed form is needed. Feed
    it a measured beam image and it returns the saturation curve.
    """
    phi = np.asarray(flux, dtype=float).ravel()
    rg = np.atleast_1d(np.asarray(rate_gamma, dtype=float))
    out = np.empty_like(rg)
    k = pde * pitch ** 2 * tau
    for i, R in enumerate(rg):
        out[i] = np.sum(-np.expm1(-k * R * phi)) * dA / (pitch ** 2 * tau)
    return out if np.ndim(rate_gamma) else float(out[0])


def device_grid(dev, oversample=4):
    """
    Grid of pixel centres covering the device, `oversample` pixels per cell
    pitch along each axis. Returns (X, Y, dA).
    """
    d = dev['pitch'] / oversample
    nx = int(round(dev['xlim'] / d))
    ny = int(round(dev['ylim'] / d))
    x = (np.arange(nx) + 0.5) * d - 0.5 * dev['xlim']
    y = (np.arange(ny) + 0.5) * d - 0.5 * dev['ylim']
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, d * d


def profile_rate(rate_gamma, tau, pde, dev, beam, oversample=4):
    """Convenience: continuum_rate for a `profiles` beam on a device grid."""
    X, Y, dA = device_grid(dev, oversample)
    return continuum_rate(rate_gamma, tau, pde, dev['pitch'], beam.flux(X, Y), dA)


# --------------------------------------------------------------------------
# Single pulses: the short-pulse and continuous limits
# --------------------------------------------------------------------------
#
# A pulse of duration T carrying n_gamma incident photons has two limits.
#
# SHORT PULSE, T <= tau.  No cell can recover before the pulse ends, so each
# struck cell fires exactly once and the expected count is the lattice sum
# over one reset window,
#
#     N_short = SUM_cells [1 - exp(-PDE n_gamma f_cell)]
#
# with f_cell the fraction of the beam on that cell (f_cell ~ phi_cell pitch^2
# in the continuum). This is `continuum_rate` with tau = 1 and R_gamma =
# n_gamma: a count instead of a rate. For T <= tau it is exact, not a limit.
#
# CONTINUOUS, T >> tau.  The pulse is a steady exposure of rate n_gamma / T,
# and the synchronised-reset model gives
#
#     N_cont = T * R(n_gamma / T) = (T/tau) SUM_cells [1 - exp(-PDE n_gamma f_cell tau/T)]
#
# The two coincide at T = tau and N_cont < N_short for T < tau, so the
# transition is at T ~ tau by construction; what the Monte Carlo adds is how
# quickly, and with what deficit, independent cell clocks approach N_cont.


def pulse_short(n_gamma, pde, pitch, flux, dA):
    """
    Expected avalanches from a pulse shorter than the recovery time, on a
    flux grid (`flux`, `dA`) as for `continuum_rate`:

        N = SUM_pixels dA / pitch^2 * [1 - exp(-PDE n_gamma phi pitch^2)]

    Identical to continuum_rate(n_gamma, tau=1, ...). `n_gamma` may be an
    array.
    """
    return continuum_rate(n_gamma, 1.0, pde, pitch, flux, dA)


def pulse_continuous(n_gamma, duration, tau, pde, pitch, flux, dA):
    """
    Synchronised-reset prediction for a pulse of `duration` >> tau:
    N = duration * continuum_rate(n_gamma / duration, tau, ...).
    `n_gamma` may be an array; `duration` must be positive.
    """
    duration = float(duration)
    if duration <= 0.0:
        raise ValueError("the continuous limit needs duration > 0")
    return duration * continuum_rate(np.asarray(n_gamma, dtype=float) / duration,
                                     tau, pde, pitch, flux, dA)


def lattice_fractions(flux, pitch, xlim, ylim, oversample=4):
    """
    Fraction of the beam falling on each cell of the simulation lattice --
    the same cells `deadtime.assign_cells` uses: round(xlim/pitch) by
    round(ylim/pitch) squares of side `pitch` starting at (-xlim/2, -ylim/2).
    Each cell is integrated with `oversample`^2 sub-pixels (midpoint rule).

    Returns a flat array of length n_x * n_y. Note that the lattice may not
    tile the device exactly (`devices.GRID_NOTE`), in which case the fractions
    sum to less than the on-device fraction of the beam: photons in the
    uncovered sliver are lost in the Monte Carlo too.
    """
    n_x = int(round(xlim / pitch))
    n_y = int(round(ylim / pitch))
    d = pitch / oversample
    x = -0.5 * xlim + (np.arange(n_x * oversample) + 0.5) * d
    y = -0.5 * ylim + (np.arange(n_y * oversample) + 0.5) * d
    X, Y = np.meshgrid(x, y, indexing='ij')
    phi = np.asarray(flux(X, Y), dtype=float) * (d * d)
    return phi.reshape(n_x, oversample, n_y, oversample).sum(axis=(1, 3)).ravel()


def pulse_short_lattice(n_gamma, pde, f_cell):
    """
    Exact expectation for a delta pulse on the discrete lattice,
    N = SUM_cells [1 - exp(-PDE n_gamma f_cell)], with `f_cell` from
    `lattice_fractions`. Same as pulse_short(n_gamma, pde, pitch,
    f_cell / pitch^2, pitch^2). `n_gamma` may be an array.
    """
    ng = np.atleast_1d(np.asarray(n_gamma, dtype=float))
    f = np.asarray(f_cell, dtype=float).ravel()
    out = np.array([np.sum(-np.expm1(-pde * g * f)) for g in ng])
    return out if np.ndim(n_gamma) else float(out[0])


def pulse_continuous_lattice(n_gamma, duration, tau, pde, f_cell):
    """
    Synchronised-reset prediction on the discrete lattice,
    N = (T/tau) SUM_cells [1 - exp(-PDE n_gamma f_cell tau / T)].
    """
    duration = float(duration)
    if duration <= 0.0:
        raise ValueError("the continuous limit needs duration > 0")
    return (duration / tau) * pulse_short_lattice(
        np.asarray(n_gamma, dtype=float) * tau / duration, pde, f_cell)


def pulse_short_uniform(n_gamma, pde, n_cells):
    """Closed form for uniform illumination: n_cells [1 - exp(-PDE n_gamma / n_cells)]."""
    return n_cells * (-np.expm1(-pde * np.asarray(n_gamma, dtype=float) / n_cells))


def pulse_continuous_uniform(n_gamma, duration, tau, pde, n_cells):
    """Closed form: duration * uniform_rate(n_gamma / duration, tau, PDE, n_cells)."""
    duration = float(duration)
    if duration <= 0.0:
        raise ValueError("the continuous limit needs duration > 0")
    return duration * uniform_rate(np.asarray(n_gamma, dtype=float) / duration,
                                   tau, pde, n_cells)


# --------------------------------------------------------------------------
# Unsynchronized dead time: every cell keeps its own clock (added 2026-12-11)
#
# The functions above cut time into reset windows of length tau that all
# cells share. The ones below follow one cell instead: it fires on the first
# photon it detects, is dead for tau, then fires on the next one. This is the
# cell `deadtime.count_avalanches` simulates, so these are exact expectations
# of the Monte Carlo. With r(t) the detected-photon rate of the cell and a(t)
# its firing rate,
#
#     a(t) = r(t) * [1 - INT_{t - tau}^{t} a(t') dt']
#
# (it fires when it detects a photon and has not fired within the last tau).
# Cells are independent, so the device count is the sum over cells.
# --------------------------------------------------------------------------

def cell_count_square(mu, duration, tau):
    """
    Expected firings of ONE cell with a hard (non-paralysable) dead time `tau`
    during a rectangular pulse of length `duration` that delivers `mu`
    detected photons to that cell; the cell is live when the pulse starts.

        n = SUM_{k >= 1, (k-1) tau < T}  P(k, mu (1 - (k-1) tau / T))

    P(k, x) is the regularised lower incomplete gamma function, the
    probability of at least k Poisson events of mean x: the k-th firing needs
    k photon waits to fit in the time left after k-1 dead times.

    T <= tau: only k = 1 survives, n = 1 - exp(-mu) (the short-pulse result).
    T >> tau: n -> r T / (1 + r tau) + (r tau)^2 / (2 (1 + r tau)^2), r = mu/T.
    `mu` may be an array.
    """
    mu = np.asarray(mu, dtype=float)
    if duration <= 0.0:
        return -np.expm1(-mu)
    n = np.zeros_like(mu)
    k = 1
    while (k - 1) * tau < duration:
        n = n + gammainc(k, mu * (1.0 - (k - 1) * tau / duration))
        k += 1
    return n


def cell_count_any(rate, t, tau):
    """
    Expected firings of one cell for ANY detected-photon rate r(t), sampled as
    `rate` on the uniform time grid `t` (the cell is live at t[0]). Solves
    a(t) = r(t) [1 - INT_{t-tau}^{t} a] by the trapezoid rule and returns
    INT a dt. The grid step should be a small fraction of tau (tau/1000 gives
    about 1e-5).
    """
    t = np.asarray(t, dtype=float)
    rate = np.asarray(rate, dtype=float)
    dt = t[1] - t[0]
    m = int(round(tau / dt))
    a = np.zeros(len(t))
    C = np.zeros(len(t))                       # C[i] = INT a up to t[i]
    for i in range(len(t)):
        c_prev = C[i - 1] if i > 0 else 0.0
        a_prev = a[i - 1] if i > 0 else 0.0
        c_del = C[i - m] if i >= m else 0.0
        h = 0.5 * dt if i > 0 else 0.0
        a[i] = max(rate[i] * (1.0 - (c_prev + h * a_prev - c_del)) / (1.0 + rate[i] * h), 0.0)
        C[i] = c_prev + h * (a_prev + a[i])
    return float(C[-1])


def pulse_exact_lattice(n_gamma, duration, tau, pde, f_cell):
    """
    Exact expected avalanches per rectangular pulse of any length on the
    discrete lattice: SUM_cells cell_count_square(PDE n_gamma f_cell, T, tau),
    with `f_cell` from `lattice_fractions`. Equals `pulse_short_lattice` for
    T <= tau. `n_gamma` may be an array.
    """
    ng = np.atleast_1d(np.asarray(n_gamma, dtype=float))
    f = np.asarray(f_cell, dtype=float).ravel()
    out = np.array([np.sum(cell_count_square(pde * g * f, duration, tau)) for g in ng])
    return out if np.ndim(n_gamma) else float(out[0])


def continuum_rate_unsync(rate_gamma, tau, pde, pitch, flux, dA):
    """
    Steady light with an unsynchronized dead time, on a flux grid as for
    `continuum_rate`: each cell fires at r / (1 + r tau), so

        <R> = SUM_pixels dA / (pitch^2 tau) * u / (1 + u),
        u = PDE rate_gamma phi pitch^2 tau.

    The synchronized-reset `continuum_rate` has [1 - exp(-u)] in place of
    u / (1 + u).
    """
    phi = np.asarray(flux, dtype=float).ravel()
    rg = np.atleast_1d(np.asarray(rate_gamma, dtype=float))
    out = np.empty_like(rg)
    k = pde * pitch ** 2 * tau
    for i, R in enumerate(rg):
        u = k * R * phi
        out[i] = np.sum(u / (1.0 + u)) * dA / (pitch ** 2 * tau)
    return out if np.ndim(rate_gamma) else float(out[0])


def gaussian_rate_unsync(rate_gamma, tau, pde, sigma_x, sigma_y, pitch):
    """Steady light, Gaussian beam: (2 pi sx sy / (pitch^2 tau)) ln(1 + u0)."""
    area = 2.0 * np.pi * sigma_x * sigma_y
    u0 = pde * np.asarray(rate_gamma, dtype=float) * pitch ** 2 * tau / area
    return area / (pitch ** 2 * tau) * np.log1p(u0)


def uniform_rate_unsync(rate_gamma, tau, pde, n_cells):
    """Steady light, uniform beam: (n_cells / tau) u / (1 + u), the usual dead-time law."""
    u = pde * np.asarray(rate_gamma, dtype=float) * tau / n_cells
    return (n_cells / tau) * u / (1.0 + u)


def gaussian_pulse_exact(n_gamma, duration, tau, pde, sigma_x, sigma_y, pitch):
    """
    Gaussian beam and a rectangular pulse of any length, continuum limit of
    `pulse_exact_lattice` in closed form:

        N = (2 pi sx sy / pitch^2) SUM_k [ K(c_k) - SUM_{j<k} P(j, c_k) / j ],
        c_k = u0 (1 - (k-1) tau / T),

    with K = `ei_kernel` and u0 the detected photons per pulse in the
    brightest cell. The k = 1 term alone is the short-pulse Gaussian result.
    """
    area = 2.0 * np.pi * sigma_x * sigma_y
    ng = np.atleast_1d(np.asarray(n_gamma, dtype=float))
    out = np.empty_like(ng)
    for i, g in enumerate(ng):
        u0 = pde * g * pitch ** 2 / area
        if duration <= 0.0:
            out[i] = ei_kernel(u0)
            continue
        s, k = 0.0, 1
        while (k - 1) * tau < duration:
            c = u0 * (1.0 - (k - 1) * tau / duration)
            s += ei_kernel(c) - sum(gammainc(j, c) / j for j in range(1, k))
            k += 1
        out[i] = s
    out *= area / pitch ** 2
    return out if np.ndim(n_gamma) else float(out[0])


# --------------------------------------------------------------------------
# Point source at height h over an unbounded device: exact, any occupancy
# --------------------------------------------------------------------------

def point_source_pulse(u0, h, pitch):
    """
    Mean avalanches of a pulse shorter than the dead time. `u0` is the
    occupancy of the cell under the source, PDE n_gamma pitch^2 / (2 pi h^2),
    with n_gamma the photons emitted toward the device, half of all.

        N = (pi h^2 / pitch^2) [u0^(2/3) g(1/3, u0) - 1 + exp(-u0)]

    with g the lower incomplete gamma function; 2.68 u0^(2/3) - 1 for u0 >> 1.
    """
    from scipy.special import gamma, gammainc
    u0 = np.asarray(u0, dtype=float)
    return np.pi * h ** 2 / pitch ** 2 * (u0 ** (2 / 3) * gamma(1 / 3) * gammainc(1 / 3, u0) - 1.0 + np.exp(-u0))


def point_source_rate_unsync(u0, h, pitch, tau):
    """
    Avalanche rate in steady light, a dead time for each cell. `u0` is
    PDE R_gamma tau pitch^2 / (2 pi h^2). The integral of u/(1 + u) is
    elementary; 2.42 u0^(2/3) - 1 for u0 >> 1.
    """
    q = np.asarray(u0, dtype=float) ** (-1 / 3)
    bracket = (np.pi / (2 * np.sqrt(3)) + np.log1p(q) / 3 - np.log(q ** 2 - q + 1) / 6
               - np.arctan((2 * q - 1) / np.sqrt(3)) / np.sqrt(3))
    return np.pi * h ** 2 / (pitch ** 2 * tau) * 2 * bracket / q ** 2
