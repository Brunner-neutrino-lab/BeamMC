# Retired code

Nothing in this folder is used by the current simulation. It is kept so that
historical results remain reproducible and their provenance is traceable, not
because it should be run again. **Do not build on anything here.**

Two systematic problems affect the results these scripts produced, and both are
fixed in the current code at the top level.

### 1. The wrong cell pitch

`saturation-calc*.py` and `linearity.py` used a lattice spacing of 35 µm or
50 µm. The spacing that enters the model is the microcell **tiling period** —
40.655 µm for the MicroFJ-60035 — because the fill factor is already inside the
PDE. See `devices.py`. Using 35 µm inflates any fitted recovery time by
(40.655/35)² = 1.35.

Several of these scripts also carry Hamamatsu VUV4 geometry (50 µm pitch,
5.95 × 5.85 mm), which is what the simulation was originally written for. The
paper's baseline is the onsemi MicroFJ-60035.

### 2. The fresh-start transient

At *t* = 0 every microcell is live, so the first few recovery times of an
exposure produce more avalanches than steady state. `dynamicMC.py` used
exposures of only 10–20 recovery times, and `dynamicMC_batch.py` split each
exposure into ten independent pieces of duration/10, making the effect worse.

Measured convergence at 10¹² photons/s, relative to the steady-state rate:

| exposure | 2 τ | 5 τ | 10 τ | 50 τ | 1000 τ |
|---|---|---|---|---|---|
| measured / steady state | 1.09 | 1.04 | 1.008 | 1.000 | 1.000 |

So **`simulation_results.csv` is biased high in the saturated regime by roughly
10%.** The current `dynamic_mc.py` uses long exposures and discards a burn-in
window.

This matters for interpretation, not just precision: the old runs appeared to
agree closely with the analytic model across the whole range, but that was two
errors cancelling — the transient bias pulled the Monte Carlo up by about as
much as the synchronised-reset approximation had pushed the analytic model
above the truth. With converged exposures the analytic model over-predicts by
up to 17% near the onset of saturation.

## Contents

| File | Was | Superseded by |
|---|---|---|
| `dynamicMC.py` | Time-resolved MC, O(N²) dead-time scan | `dynamic_mc.py` + `deadtime.py` |
| `dynamicMC_batch.py` | Multiprocessing variant of the above | `dynamic_mc.py` (fast enough single-threaded) |
| `dynamicMC_batch-lucasd-work.py` | Working copy of the batch version | — |
| `saturation-calc.py` | Analytic Gaussian curve, hardcoded parameters | `SiPM-Scanning/analysis/saturation_model.py` |
| `saturation-calc-lucasd-work.py` | Working copy of the above | — |
| `linearity.py` | Model-vs-MC comparison with hardcoded MC results | `dynamic_mc.py` (writes JSON) |
| `IEQ.py` | 3-D numerical integration of the continuum model, ellipse beam | superseded in approach; the general numerical integration belongs with the analysis |
| `beamclip.py`, `beambox.py`, `beamcircle.py` | One-off geometry studies (light spill onto adjacent SiPMs) | not part of the paper |
| `plot-MC-IEQ.py`, `plot-results.py` | Plotting for the above | — |
| `simulation_results.csv` | The 9-decade sweep behind `dynamic_range.png` | **biased high — do not reuse** |
| `simulation_results-lucasd-work.csv` | Single-point working output | — |

`IEQ.py` is worth reading before it is discarded entirely: it is the only place
the continuum model was integrated numerically in three dimensions rather than
evaluated in closed form, which is the approach the paper argues for in the
general case.
