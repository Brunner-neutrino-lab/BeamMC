"""
examples/validate.py
--------------------
Compare the Monte Carlo with the closed-form model over seven decades of
incident photon rate, and write the figure used on the repository landing page.

    python examples/validate.py             # reuses the cached sweep if present
    python examples/validate.py --refresh   # re-run the Monte Carlo (~1 min)

Steady light in a Gaussian beam. Each cell fires at r/(1 + r tau), with r its
rate of detected photons, and the sum over cells is replaced by an integral:

    rate = (2 pi sigma^2 / (pitch^2 tau)) ln(1 + u0)

with u0 the detected photons per recovery time in the brightest cell. The
simulation shares the assumption of a fixed, non-paralyzable dead time, so it
does not test that. It tests the rest: the rate of a cell, and the integral in
place of discrete cells.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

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
REPEATS = 8                                   # independent runs per rate, for the error
WORKERS = 4


def _one(job):
    rate, seed = job
    return dynamic_mc.sweep([rate], pde=PDE, sigma=SIGMA, device=DEV, seed=seed, verbose=False,
                            n_target=1_000_000, min_windows=16, burn_windows=6, stagger=True)[0]


def get_sweep(refresh=False):
    """Run the rate sweep, or reuse the cached one so plots can be iterated."""
    if os.path.exists(CACHE) and not refresh:
        saved = json.load(open(CACHE))
        if saved.get("repeats") == REPEATS and saved.get("stagger"):
            print("using cached sweep (%d points); --refresh to re-run" % len(saved["results"]))
            return saved["results"]

    t0 = time.perf_counter()
    # the brightest rates need the most photons and little averaging
    jobs = [(k, r) for k, r in enumerate(RATES) for _ in range(REPEATS if r < 2e13 else 3)][::-1]
    with ProcessPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        got = list(pool.map(_one, [(r, 20261223 + j) for j, (_, r) in enumerate(jobs)]))
    rows = []
    for k, r in enumerate(RATES):
        y = np.array([g["rate_avalanche"] for (i, _), g in zip(jobs, got) if i == k])
        rows.append(dict(rate_gamma=float(r), rate_avalanche=float(y.mean()),
                         err=float(y.std(ddof=1) / np.sqrt(y.size)), repeats=int(y.size)))
    print("\n%d points in %.1f s" % (len(RATES), time.perf_counter() - t0))

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as fh:
        json.dump({"device": DEV["name"], "pde": PDE, "sigma_m": SIGMA, "stagger": True,
                   "repeats": REPEATS, "results": rows}, fh, indent=2)
    print("cached: %s" % CACHE)
    return rows


def model(rate_gamma):
    return analytic.gaussian_rate_unsync(rate_gamma, DEV["tau"], PDE, SIGMA, SIGMA, DEV["pitch"])


def make_figure(rows):
    r_mc = np.array([r["rate_gamma"] for r in rows])
    y_mc = np.array([r["rate_avalanche"] for r in rows])
    y_err = np.array([r["err"] for r in rows])
    r_fine = np.logspace(np.log10(r_mc.min()), np.log10(r_mc.max()), 400)
    ratio, ratio_err = y_mc / model(r_mc), y_err / model(r_mc)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [2.6, 1]})
    fig.subplots_adjust(hspace=0.07)

    ax.plot(r_fine, model(r_fine), "-", color="#1f5fa8", lw=1.8, label="Closed form")
    ax.plot(r_fine, PDE * r_fine, ":", color="0.55", lw=1.2,
            label=r"No saturation, $\mathrm{PDE}\times\Phi$")
    ax.plot(r_mc, y_mc, "o", ms=5, color="#d1600f", mfc="white", mew=1.4, label="Monte Carlo")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e6, 2e14)
    ax.set_ylabel(r"Avalanche rate  (s$^{-1}$)")
    ax.grid(True, ls="--", lw=0.4, alpha=0.35)
    fig.suptitle("%s, Gaussian beam $\\sigma=%.0f\\,\\mu$m, PDE = %.2f, steady light"
                 % (DEV["name"], SIGMA * 1e6, PDE), fontsize=10, y=0.985)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=3, fontsize=9, frameon=False)

    axr.axhline(0.0, color="#1f5fa8", lw=1.4)
    axr.errorbar(r_mc, 100 * (ratio - 1), yerr=100 * ratio_err, fmt="o", ms=4.5, color="#d1600f",
                 mfc="white", mew=1.3, elinewidth=1.2)
    axr.set_xlabel(r"Incident photon flux  $\Phi$  (s$^{-1}$)")
    axr.set_ylabel("MC / closed form\n$-$ 1  (%)")
    axr.set_ylim(-1, 1)
    axr.grid(True, ls="--", lw=0.4, alpha=0.35)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    print("written: %s" % OUT)
    return r_mc, ratio, ratio_err


def main():
    ap = argparse.ArgumentParser(description="Validate the Monte Carlo against the closed-form model.")
    ap.add_argument("--refresh", action="store_true",
                    help="re-run the Monte Carlo instead of reusing the cache")
    args = ap.parse_args()

    print(devices.describe(DEV))
    print("Gaussian beam, sigma = %.0f um, PDE = %.2f\n" % (SIGMA * 1e6, PDE))

    rows = get_sweep(refresh=args.refresh)
    print("\n%10s %14s %8s" % ("flux", "MC/closed form", "+-"))
    for r, q, e in zip(*make_figure(rows)):
        print("%10.1e %14.4f %8.4f" % (r, q, e))


if __name__ == "__main__":
    main()
