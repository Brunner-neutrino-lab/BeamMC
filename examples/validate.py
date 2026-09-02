"""
examples/validate.py
--------------------
Compare the Monte Carlo against the closed-form model over eight decades of
incident photon rate, and write the figure used on the repository landing page.

    python examples/validate.py

This is the check the simulation exists for. The analytic model assumes a
continuum of cells and a synchronised reset -- every cell on a common clock.
The Monte Carlo assumes neither: it places discrete photons on discrete cells
and gives each cell its own dead-time clock. Where they agree, the analytic
approximations are safe; where they part company, they are not.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analytic
import devices
import dynamic_mc

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_ROOT, "assets", "validation.png")
CACHE = os.path.join(_ROOT, "assets", "validation_data.json")

DEV = devices.MICROFJ_60035
PDE = 0.36
SIGMA = 0.25e-3
RATES = np.logspace(7, 14, 15)


def main():
    print(devices.describe(DEV))
    print(f"Gaussian beam, sigma = {SIGMA*1e6:.0f} um, PDE = {PDE}\n")

    t0 = time.perf_counter()
    rows = dynamic_mc.sweep(RATES, pde=PDE, sigma=SIGMA, device=DEV,
                            n_target=1_500_000)
    print(f"\n{len(RATES)} points in {time.perf_counter()-t0:.1f} s")

    r_mc = np.array([r['rate_gamma'] for r in rows])
    y_mc = np.array([r['rate_avalanche'] for r in rows])
    n_av = np.array([r['n_avalanches'] for r in rows])
    y_err = y_mc / np.sqrt(np.maximum(n_av, 1))          # Poisson

    r_fine = np.logspace(np.log10(r_mc.min()), np.log10(r_mc.max()), 400)
    y_an = analytic.gaussian_rate(r_fine, DEV['tau'], PDE, SIGMA, SIGMA,
                                  DEV['pitch'])
    y_an_at = analytic.gaussian_rate(r_mc, DEV['tau'], PDE, SIGMA, SIGMA,
                                     DEV['pitch'])
    ratio = y_mc / y_an_at

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.2, 6.4), sharex=True,
        gridspec_kw={'height_ratios': [2.6, 1]})
    fig.subplots_adjust(hspace=0.07)

    ax.plot(r_fine, y_an, '-', color='#1f5fa8', lw=1.8,
            label='Analytic model (continuum, synchronised reset)')
    ax.errorbar(r_mc, y_mc, yerr=y_err, fmt='o', ms=5, color='#d1600f',
                mfc='white', mew=1.4, lw=0, elinewidth=1.2, capsize=2,
                label='Monte Carlo (discrete cells, independent dead time)')
    ax.plot(r_fine, PDE * r_fine, ':', color='0.55', lw=1.2,
            label=r'Unsaturated response, $\mathrm{PDE}\times R_\gamma$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_ylabel(r'Avalanche rate  (s$^{-1}$)')
    ax.legend(loc='upper left', fontsize=8.5, framealpha=0.95)
    ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.35)
    ax.set_title('SiPM saturation: Monte Carlo vs closed form\n'
                 f"{DEV['name']}, Gaussian beam "
                 rf"$\sigma={SIGMA*1e6:.0f}\,\mu$m, PDE = {PDE}",
                 fontsize=10)

    axr.axhline(1.0, color='#1f5fa8', lw=1.4)
    axr.axhspan(0.98, 1.02, color='#1f5fa8', alpha=0.10, lw=0,
                label=r'$\pm2\%$')
    axr.plot(r_mc, ratio, 'o-', ms=4.5, color='#d1600f', mfc='white',
             mew=1.3, lw=1.0)
    axr.set_xscale('log')
    axr.set_xlabel(r'Incident photon rate  $R_\gamma$  (s$^{-1}$)')
    axr.set_ylabel('MC / analytic')
    axr.set_ylim(0.78, 1.06)
    axr.legend(loc='lower left', fontsize=8)
    axr.grid(True, which='both', ls='--', lw=0.4, alpha=0.35)

    worst = int(np.argmin(ratio))
    axr.annotate(
        f'synchronised-reset error\nmax {100*(1-ratio[worst]):.0f}% near '
        rf'$u\approx10$',
        xy=(r_mc[worst], ratio[worst]),
        xytext=(r_mc[0] * 1.4, 0.845), fontsize=8.5, ha='left',
        arrowprops=dict(arrowstyle='->', lw=0.9, color='0.35'))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches='tight')
    print(f"\nwritten: {OUT}")

    print(f"\n{'R_gamma':>10} {'MC/analytic':>12}")
    for r, q in zip(r_mc, ratio):
        print(f"{r:>10.1e} {q:>12.4f}")


if __name__ == '__main__':
    main()
