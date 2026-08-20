import numpy as np
from scipy import special
import matplotlib.pyplot as plt

def Nfired_func(n):
    k = 0.38 # photon detection efficiency
    t = 50E-9  # reset time in seconds
    x = 40E-6  # cell size in meters
    a = (x**2) * t  # volume factor
    d = 3E-3 # beam diameter in meters
    s = d/4 # beam standard deviation in meters
    A = (2*np.pi*s**2/a)
    return A*(np.euler_gamma+np.log(k*n/A)-special.expi(-k*n/A))

rate = np.logspace(10, 18, num=100)  # Rate of photons in cps
Nfired = Nfired_func(rate)

figure, axis = plt.subplots(1, 1, figsize=(8, 6))
axis2 = axis.twinx()
axis.plot(rate, Nfired, 'o-', label='Model: reset=50ns, PDE=0.4, beam diameter=3mm, cell size=40um')
axis.set_xlabel('Rate of photons [cps]')
axis.set_ylabel('Rate of fired cells [cps]')
axis.set_xscale('log')
axis.set_yscale('log')
axis.set_title('SiPM Saturation Curve')
axis.legend()

axis2.plot(rate, Nfired*3E6*1.6E-19, 'o-', label='Model: reset=50ns, PDE=0.4, beam diameter=3mm, cell size=40um')
axis2.set_xscale('log')
axis2.set_yscale('log')
axis2.set_xlim(axis.get_xlim())
axis2.set_ylabel('Current [A]')
axis2.set_xlabel('Rate of photons [cps]')

plt.show()
