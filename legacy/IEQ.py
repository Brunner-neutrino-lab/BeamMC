
import numpy as np
from scipy import integrate

# ---- Photon distribution: separable 3D Gaussian over x, y, t ----
def ellipse_density(Nph, x, y, t, sx, sy, st):
    # Normalized 3D Gaussian (integral over R^3 = Nph)
    norm = ((2*np.pi)**1.5) * sx * sy * st
    expo = -(x**2/(2*sx**2) + y**2/(2*sy**2) + t**2/(2*st**2))
    return Nph * np.exp(expo) / norm

# ---- Saturation integrand for tplquad: NOTE ORDER (t, y, x) ----
def sat_tplquad(t, y, x, Nph, sx, sy, st, PDE, n, dist):
    if dist != 'ellipse':
        raise ValueError(f"Unknown distribution: {dist}")

    # Occupancy parameter
    dens = ellipse_density(Nph, x, y, t, sx, sy, st)
    lam = PDE * dens / n  # dimensionless

    # Numerically safe saturation: use expm1 and clipping
    if lam <= 0:
        return 0.0
    if lam > 700:  # exp(-lam) underflows to 0; integrand -> n
        return n
    return n * (-np.expm1(-lam))  # equals n * (1 - exp(-lam))

# ---- 3D integral over x, y, t ----
def IEQ3D(Nph, dist, dx, dy, dt, sx, sy, st, PDE, n):
    # Focus the time bounds on the contributing region to avoid missing narrow peaks
    t_half = min(dt/2, 8*st)  # ~8 sigma_t captures > 0.999999999 of mass
    result, err = integrate.tplquad(
        sat_tplquad,
        -dx/2, dx/2,                                  # x limits
        lambda x: -dy/2, lambda x: dy/2,              # y limits (functions of x)
        lambda x, y: -t_half, lambda x, y: t_half,    # t limits (functions of x,y)
        args=(Nph, sx, sy, st, PDE, n, dist)
    )
    return result

# ---------------------- Parameters ----------------------
# Beam widths (standard deviations)
wx = 1.21e-3; sx = wx/2
wy = 1.09e-3; sy = wy/2
FWHM = 0.5e-6;  st = FWHM/2.355  # temporal std dev from FWHM

# SiPM geometry and timing
dx = 5.95e-3   # device width (m)
dy = 5.85e-3   # device height (m)
dt = 1e-3      # very large time window (s), but we'll cap to ~8*st inside IEQ3D

# Device parameters
PDE = 0.18
cellpitch = 50e-6
t_reset   = 35e-9
n = 1/(cellpitch**2 * t_reset)  # microcell density per m^2 per s
Nph = 4.6e3

# Compute integral
N_avalanches = IEQ3D(Nph, 'ellipse', dx, dy, dt, sx, sy, st, PDE, n)
print(f"Distribution: ellipse, Number of avalanches: {N_avalanches:.6g}")
print(f"Ideal number of avalanches (no saturation): {Nph*PDE:.6g}")
print(f"Approximate fraction of missing avalanches due to saturation: {(Nph*PDE - N_avalanches)/(Nph*PDE)*100:.2f} %")
print(f"Approximate PDE fraction: {N_avalanches/Nph*100:.2f} %")
