"""
flash_pileup.py
---------------
Pile-up loss of a SiPM illuminated by a short flash whose time profile is given as a table.

Every SPAD keeps its own clock (the non-paralyzable kernel `deadtime.count_avalanches`): after an avalanche it is blind for
`tau` and photons that arrive in that time are lost. The photons of one flash are drawn from a two-dimensional Gaussian beam,
truncated by the device, and from the tabulated pulse. The mean number of detected photons D is solved so that the simulated
number of avalanches equals the measured one, `n_av`; the loss is L = 1 - n_av / D. The charge-weighted loss (each avalanche
gives 1 - exp(-dt / tau) of its full charge, dt the time since the previous avalanche of that cell) is printed as well.

A fixed-bin model with a common reset clock misses the pairs of photons on either side of a bin edge and finds a smaller
loss; every cell having its own clock avoids that.

No measurement is included: the pulse, the beam, the device and the avalanche count are inputs.

Pulse file: two comma-separated columns, time in microseconds (uniform steps) and relative intensity; lines starting with
'#' are ignored and one header line is allowed.

Usage
-----
    python flash_pileup.py --pulse pulse.csv --n-av 500 --waist 1.0 1.0 --device 6.0 6.0 --pitch 50 --tau 35
"""

import argparse
import json

import numpy as np

import deadtime


def load_template(path):
    """(t in s, probability) of the pulse, from a table with a t_us and a density column."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            a, b = line.split(',')[:2]
            try:
                rows.append((float(a), float(b)))
            except ValueError:
                if rows:
                    raise
    r = np.array(rows)
    t, g = r[:, 0] * 1e-6, np.clip(r[:, 1], 0, None)
    return t, g / g.sum()


def draw_times(u, t, cdf, rng):
    """inverse-CDF times for uniforms `u`, spread over the sampling interval of the table"""
    dt = t[1] - t[0]
    return np.interp(u, cdf, t) + (rng.random(u.size) - 0.5) * dt


def simulate(D, tau, prof, geo, rng, n_flash):
    """losses (avalanche, charge) of D detected photons per flash, with standard errors, from n_flash flashes"""
    t, g = prof
    cdf = np.cumsum(g) / g.sum()
    span = t[-1] - t[0] + 10 * tau
    pitch, dx, dy, wx, wy = geo
    per = []
    done = 0
    while done < n_flash:
        m = min(1000, n_flash - done)
        nd = rng.poisson(D, m)
        n = int(nd.sum())
        pulse = np.repeat(np.arange(m), nd)
        x, y = rng.normal(0, wx / 2, n), rng.normal(0, wy / 2, n)
        tt = draw_times(rng.random(n), t, cdf, rng)
        tt = tt - t[0] + 2 * tau + pulse * span                       # flashes end to end, separated by dead time
        cell, inside = deadtime.assign_cells(x, y, pitch, dx, dy)
        _, fired = deadtime.count_avalanches(x, y, tt, tau, pitch, dx, dy, return_mask=True)
        nav = np.bincount(pulse, weights=fired, minlength=m)
        # exponential recharge: charge of each avalanche relative to a full one
        o = np.flatnonzero(inside)
        order = np.lexsort((tt[o], cell[o], pulse[o]))
        p_, c_, ti = pulse[o][order], cell[o][order], tt[o][order]
        gap = np.full(ti.size, np.inf)
        same = (p_[1:] == p_[:-1]) & (c_[1:] == c_[:-1])
        gap[1:][same] = np.diff(ti)[same]
        q = np.bincount(p_, weights=-np.expm1(-gap / tau), minlength=m)
        per.append(np.vstack([nd - nav, nd - q, nd]).T)
        done += m
    a = np.vstack(per).astype(float)
    tot = a[:, 2].sum()
    out = []
    for k in (0, 1):
        s = a[:, k]
        out.append((s.sum() / tot, s.std(ddof=1) / np.sqrt(len(s)) * len(s) / tot))
    return out


def loss(n_av, tau, prof, geo, rng, n_flash):
    """solve for D, then the loss at that D"""
    D = n_av
    for _ in range(4):
        L = simulate(D, tau, prof, geo, rng, 1500)[0][0]
        D = n_av / (1 - L)
    (a, ea), (c, ec) = simulate(D, tau, prof, geo, rng, n_flash)
    return D, a, ea, c, ec


def main():
    ap = argparse.ArgumentParser(description='Pile-up loss of a SiPM illuminated by a short flash (every SPAD keeps its own clock).')
    ap.add_argument('--pulse', required=True, help='pulse table: time in us, relative intensity')
    ap.add_argument('--n-av', type=float, nargs='+', required=True, help='measured avalanches per flash (one or more values)')
    ap.add_argument('--waist', type=float, nargs=2, required=True, help='1/e^2 beam radii in mm (x y)')
    ap.add_argument('--device', type=float, nargs=2, required=True, help='device size in mm (x y)')
    ap.add_argument('--pitch', type=float, required=True, help='SPAD pitch (tiling period) in um')
    ap.add_argument('--tau', type=float, nargs='+', required=True, help='recovery time(s) in ns')
    ap.add_argument('--flashes', type=int, default=6000, help='flashes in the final run')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', default=None, help='write the results to this file')
    a = ap.parse_args()
    prof = load_template(a.pulse)
    geo = (a.pitch * 1e-6, a.device[0] * 1e-3, a.device[1] * 1e-3, a.waist[0] * 1e-3, a.waist[1] * 1e-3)
    rng = np.random.default_rng(a.seed)
    res = []
    for n_av in a.n_av:
        for tau_ns in a.tau:
            D, La, ea, Lc, ec = loss(n_av, tau_ns * 1e-9, prof, geo, rng, a.flashes)
            peak = D * geo[0] ** 2 / (2 * np.pi * (geo[3] / 2) * (geo[4] / 2))
            res.append(dict(n_av=n_av, tau_ns=tau_ns, detected_per_flash=D, peak_occupancy=peak,
                            loss_avalanche=La, err_avalanche=ea, loss_charge=Lc, err_charge=ec))
            print('n_av %.1f  tau %.0f ns  D %.1f  peak occupancy of detected photons %.3f   loss: avalanches %.2f +- %.2f %%, charge-weighted %.2f +- %.2f %%'
                  % (n_av, tau_ns, D, peak, 100 * La, 100 * ea, 100 * Lc, 100 * ec))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(res, fh, indent=2)


if __name__ == '__main__':
    main()
