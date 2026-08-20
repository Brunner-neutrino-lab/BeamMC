# BeamMC

A Monte Carlo simulation of silicon photomultiplier saturation under
non-uniform illumination.

Photons are sampled from a given spatial and temporal distribution, assigned to
microcells, and filtered through a per-cell dead time. Each cell keeps its own
clock, so the simulation makes **no continuum approximation and assumes no
common reset clock** — which is precisely what makes it a test of the analytic
lattice model rather than a restatement of it.

This code accompanies *A lattice model for silicon photomultiplier saturation
under arbitrary spatial and temporal light distributions*. The point of that
paper is that you do not need a Monte Carlo: the response to an arbitrary
illumination profile is a numerical integral. This simulation exists to check
that claim, and is published so the check can be repeated.

## Install

Requires `numpy` and `scipy`. `numba` is optional and gives roughly a 30×
speed-up of the dead-time scan; without it the pure-Python fallback is used
automatically.

```bash
pip install numpy scipy numba
```

## Quick start

Sweep the incident photon rate over seven decades and write the results to
JSON:

```bash
python dynamic_mc.py --lo 6 --hi 13
```

Reproduce the historical Hamamatsu VUV4 configuration instead of the default
onsemi MicroFJ-60035:

```bash
python dynamic_mc.py --device vuv4 --pde 0.30 --sigma 250e-6
```

Run the correctness tests and the benchmark:

```bash
python test_deadtime.py
```

Print the device presets and the geometry consistency check:

```bash
python devices.py
```

## Layout

| File | Purpose |
|---|---|
| `deadtime.py` | Fast per-cell non-paralyzable dead-time filter, plus temporal samplers. The numerical core. |
| `dynamic_mc.py` | Time-resolved driver: rate sweeps with converged exposures. |
| `beamMC.py` | Static single-shot MC over five spatial profiles (Gaussian, ellipse, slit, uniform, linear). Produces the fired-cell maps. |
| `devices.py` | Device geometry presets. Single source of truth. |
| `test_deadtime.py` | Correctness tests and benchmark. |
| `legacy/` | Superseded code, retained for provenance. See `legacy/README.md`. |

## Two things that are easy to get wrong

### Cell pitch is the tiling period

The model places one SPAD per voxel of area `pitch²`, so `pitch` is the
**repeating unit cell** of the microcell array — not the photosensitive
dimension of a cell. Datasheets often quote the active dimension as the
"microcell size"; the dead space around it is already accounted for by the fill
factor inside the PDE.

Derive it from two datasheet numbers:

```
pitch = sqrt(active_area / n_cells)
```

and check that `(active_dimension / pitch)²` reproduces the quoted fill factor.
For the MicroFJ-60035 this gives 40.655 µm and a fill factor of 0.741, against
a datasheet value of ~74% — confirming that its quoted "35 µm" is the active
dimension of a 40.66 µm cell. Using 35 µm as the lattice spacing double-counts
the fill factor and inflates any fitted recovery time by 35%.

### Exposures must outrun the fresh-start transient

At *t* = 0 every cell is live, so the beginning of an exposure produces more
avalanches than steady state. Measured at 10¹² photons/s, as a fraction of the
steady-state rate:

| exposure | 2 τ | 5 τ | 10 τ | 50 τ |
|---|---|---|---|---|
| measured / steady state | 1.09 | 1.04 | 1.008 | 1.000 |

`dynamic_mc.py` handles this by running exposures of at least 25 recovery times
and discarding the first 5 as burn-in. Short exposures bias the saturated
regime high by around 10%; the results in `legacy/simulation_results.csv` are
affected.

## Performance

The dead-time filter sorts photons once by `(cell, time)` and makes a single
linear pass, carrying the last avalanche time within the current cell. This
replaces an O(N²) scan.

| photons | this implementation | O(N²) reference | speed-up |
|---|---|---|---|
| 1 000 | 0.0001 s | 0.0039 s | 52× |
| 20 000 | 0.0015 s | 0.26 s | 174× |
| 1 000 000 | 0.33 s | ~650 s (extrapolated) | ~2000× |
| 5 000 000 | 3.3 s | ~4.5 h (extrapolated) | ~5000× |

The O(N²) version is kept as `count_avalanches_reference` and the two are
checked photon-for-photon in `test_deadtime.py`.

The speed matters less for its own sake than for what it makes possible: a
converged high-rate point needs tens of millions of photons, which was simply
out of reach before.

## Physics notes

**Non-paralyzable dead time.** A cell struck during its recovery window
produces no avalanche and does *not* extend the dead time. The cell becomes
live again exactly `t_reset` after the avalanche that began the dead period.

**Poisson thinning.** Photons are sampled directly at the detected rate
`PDE × R_γ` rather than generating every incident photon and discarding
`(1 − PDE)` of them. Thinning a Poisson process yields a Poisson process, so
this is exact, and it saves a factor `1/PDE` in both memory and runtime.

**Simultaneous photons.** Two photons striking the same cell at the same
instant produce one avalanche, not two. For continuously distributed arrival
times this has probability zero; the earlier implementation counted them
separately.

**Steady versus pulsed illumination.** `arrival_times_steady` accumulates
exponential inter-arrival times, giving a homogeneous Poisson process.
`arrival_times_decay` samples arrival times *directly* from `Exp(τ_s)`, giving
an inhomogeneous process whose rate decays exponentially — the scintillation
case. The distinction matters: the second is the run that probes the analytic
model's synchronised-reset assumption as `τ_s` approaches the recovery time.

## Citation

If you use this code, please cite the accompanying paper. Reference to be added
on publication.
