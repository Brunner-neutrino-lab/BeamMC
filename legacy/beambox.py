import numpy as np
import matplotlib.pyplot as plt
# Make an array of Gaussian random numbers with stdev wx
bdx = 4.29*2 # beam diameter in mm
wx = bdx/4 # standard deviation in mm
Xhits = np.random.normal(0, wx, 100000)
# Make an array of Gaussian random numbers with stdev wy
bdy = 4.42*2 # beam diameter in mm
wy = bdy/4 # standard deviation in mm
Yhits = np.random.normal(0, wy, 100000)
# Make a 2d histogram of the arrays
plt.hist2d(Xhits, Yhits, bins=100)
# Draw a square from -dx/2 to dx/2 and -dy/2 to dy/2
dx = 5.85#3.6
dy = 5.85#3.6
# The separation between adjacent cells
sep = 0.5
# Count how many entries are inside of the square
count = 0
for i in range(len(Xhits)):
    if Xhits[i] > -dx/2 and Xhits[i] < dx/2 and Yhits[i] > -dy/2 and Yhits[i] < dy/2:
        count += 1
print(f"{count/len(Xhits)*100:.1f}% of the light is inside of the target SiPM")
# Plot the square
plt.plot([-dx/2, -dx/2, dx/2, dx/2, -dx/2], [-dy/2, dy/2, dy/2, -dy/2, -dy/2])
# Plot anothe square the same size with a x separation of sep
plt.plot([-3/2*dx-sep, -3/2*dx-sep, -dx/2-sep, -dx/2-sep, -3/2*dx-sep], [-dy/2, dy/2, dy/2, -dy/2, -dy/2])
# Plot another square with a y separation of sep
plt.plot([-dx/2, -dx/2, dx/2, dx/2, -dx/2], [-3/2*dy-sep, -dy/2-sep, -dy/2-sep, -3/2*dy-sep, -3/2*dy-sep])
# Plot another square with a y and x separation of sep
plt.plot([-3/2*dx-sep, -dx/2-sep, -dx/2-sep, -3/2*dx-sep, -3/2*dx-sep], [-dy/2-sep, -dy/2-sep, -3/2*dy-sep, -3/2*dy-sep, -dy/2-sep])
# Show the plot from -12 x/y to 12 x/y
# Count how many hits are in the adjacent cells
count = 0
for i in range(len(Xhits)):
    if Xhits[i] > -3/2*dx-sep and Xhits[i] < -dx/2-sep and Yhits[i] > -dy/2 and Yhits[i] < dy/2:
      count += 1
print(f"{count/len(Xhits)*100:.2f}% of the light is inside of the left-most SiPM")
count = 0
for i in range(len(Xhits)):
    if Xhits[i] > -dx/2 and Xhits[i] < dx/2 and Yhits[i] > -3/2*dy-sep and Yhits[i] < -dy/2-sep:
      count += 1
print(f"{count/len(Xhits)*100:.2f}% of the light is inside of the bottom-most SiPM")
count = 0
for i in range(len(Xhits)):
    if Xhits[i] > -3/2*dx-sep and Xhits[i] < -dx/2-sep and Yhits[i] > -3/2*dy-sep and Yhits[i] < -dy/2-sep:
      count += 1
# Show one decimal place in the print
print(f"{count/len(Xhits)*100:.3f}% of the light is inside of the left-bottom SiPM")
# Make the plot square
plt.gca().set_aspect('equal', adjustable='box')

plt.xlim(-12, 12)
plt.ylim(-12, 12)
plt.show()