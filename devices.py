"""
devices.py
----------
Device geometry presets. Single source of truth for every simulation here.

CELL PITCH — read this before changing a number
-----------------------------------------------
The lattice model places one SPAD per voxel of area pitch^2, so the length that
enters both the simulation and the analytic model is the **tiling period** of
the microcell array: the repeating unit cell.

It is NOT the photosensitive dimension of a cell. Datasheets often quote the
active dimension as the "microcell size"; the dead space around it is already
accounted for by the fill factor inside the PDE. Using the active dimension as
the lattice spacing double-counts the fill factor.

The tiling period follows from two datasheet numbers,

    pitch = sqrt(active_area / n_cells)

and the ratio (active dimension / pitch)^2 should reproduce the quoted fill
factor. For the MicroFJ-60035 that check gives 0.741, against a datasheet fill
factor of ~74%, confirming that its quoted "35 um" is the active dimension of a
40.66 um cell.

All lengths are in metres.
"""

import numpy as np

__all__ = ["MICROFJ_60035", "VUV4_S13370", "DEVICES", "get", "describe"]


def _pitch(active_area_m2, n_cells):
    return float(np.sqrt(active_area_m2 / n_cells))


# --------------------------------------------------------------------------
# onsemi MicroFJ-60035-TSV — the device measured in this work, and the
# baseline for all simulation and analysis.
# --------------------------------------------------------------------------

MICROFJ_60035 = {
    'name':            'MicroFJ-60035-TSV',
    'manufacturer':    'onsemi',
    'xlim':            6.07e-3,
    'ylim':            6.07e-3,
    'n_cells':         22292,
    'pitch':           _pitch(6.07e-3 * 6.07e-3, 22292),   # 40.655 um
    'active_um':       35.0,      # datasheet "microcell size"; NOT the pitch
    'tau':             50e-9,     # microcell recharge time
    'pde_ref':         0.36,      # 405 nm, laser-weighted, at 2.5 V OV
}

# --------------------------------------------------------------------------
# Hamamatsu VUV4 (S13370) — the device this simulation was originally written
# for. Retained only to reproduce the historical runs in legacy/; it is NOT the
# baseline for the paper.
# --------------------------------------------------------------------------

VUV4_S13370 = {
    'name':            'VUV4-S13370',
    'manufacturer':    'Hamamatsu',
    'xlim':            5.95e-3,
    'ylim':            5.85e-3,
    'n_cells':         13923,
    'pitch':           50e-6,
    'active_um':       50.0,
    'tau':             50e-9,
    'pde_ref':         0.30,
}

DEVICES = {
    'microfj': MICROFJ_60035,
    'vuv4':    VUV4_S13370,
}


def get(name='microfj'):
    """Look up a device preset by short name."""
    try:
        return DEVICES[name]
    except KeyError:
        raise KeyError(f"unknown device {name!r}; choose from {sorted(DEVICES)}")


def describe(dev):
    n_x = int(round(dev['xlim'] / dev['pitch']))
    n_y = int(round(dev['ylim'] / dev['pitch']))
    ff = (dev['active_um'] * 1e-6 / dev['pitch']) ** 2
    return (f"{dev['name']}: {dev['xlim']*1e3:.2f} x {dev['ylim']*1e3:.2f} mm, "
            f"{dev['n_cells']} cells, pitch {dev['pitch']*1e6:.3f} um "
            f"(grid {n_x} x {n_y} = {n_x*n_y}), implied fill factor {ff:.3f}, "
            f"tau_0 = {dev['tau']*1e9:.0f} ns")


# The MicroFJ cell count is not a perfect square (149^2 = 22201, 150^2 = 22500),
# so a square simulation grid at the true pitch carries 22201 cells, 0.41% below
# the datasheet 22292. That is far below other systematics, but state it rather
# than silently rounding.
GRID_NOTE = (
    "MicroFJ grid is 149 x 149 = 22201 cells at the true pitch, 0.41% below "
    "the datasheet count of 22292 (22292 is not a perfect square)."
)


if __name__ == '__main__':
    for key, dev in DEVICES.items():
        print(f"{key:8s} {describe(dev)}")
    print(f"\n{GRID_NOTE}")
