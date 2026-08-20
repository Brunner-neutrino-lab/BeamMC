import numpy as np
import matplotlib.pyplot as plt

# Beam parameters
bdx = 4.5  # beam diameter in mm
wx = bdx / 4  # standard deviation in mm
Xhits = np.random.normal(0, wx, 100000)

bdy = 4.5
wy = bdy / 4
Yhits = np.random.normal(0, wy, 100000)

# Histogram
plt.hist2d(Xhits, Yhits, bins=100)

# SiPM radius and separation
dx = 3.6
R = dx / 2  # radius of circular SiPM
sep = 0.5

# Count hits in central circular SiPM
r2 = Xhits**2 + Yhits**2
count = np.sum(r2 < R**2)
print(f"{count / len(Xhits) * 100:.1f}% of the light is inside of the central circular SiPM")

# Draw the circles
circle = plt.Circle((0, 0), R, color='black', fill=False)

ax = plt.gca()
ax.add_patch(circle)
ax.set_aspect('equal', adjustable='box')

plt.xlim(-6, 6)
plt.ylim(-6, 6)
plt.show()
