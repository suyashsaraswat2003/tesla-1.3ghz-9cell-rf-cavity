from stl import mesh
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.special import j0, j1, jn_zeros

# Load STL geometry
stl_file = "TESLA_1p3GHz_Cavity_9cells.stl"  # replace path
cavity_mesh = mesh.Mesh.from_file(stl_file)
vertices = cavity_mesh.vectors.reshape(-1, 3)

pv_mesh = pv.PolyData(vertices)
pv_mesh.plot(show_edges=True, color='lightblue')

# Parameters
c = 3e8                # speed of light
R = 0.0186             # iris radius (m)
cell_length = 0.1033   # meters
N = 9                  # number of cells
k = 0.015              # coupling coefficient
E0 = 1.0               # peak E-field (arb)
eta = 377              # impedance
U = 1.0                # stored energy (arb)

# Single-cell TM010 frequency
f0 = 2.405 * c / (2 * np.pi * R)
omega0 = 2 * np.pi * f0
print(f"Single-cell TM010: {f0/1e6:.2f} MHz")

# Multi-cell TM010 mode frequencies
mode_numbers = np.arange(1, N+1)
f_modes = f0 * np.sqrt(1 + k * np.cos(mode_numbers * np.pi / N))
for i, f in enumerate(f_modes, 1):
    print(f"TM010 Mode {i}: {f/1e6:.2f} MHz")

# Higher-order modes TM0np
zeros_J0 = jn_zeros(0, 3)  # first three zeros: TM010, TM011, TM020
for n, x0n in enumerate(zeros_J0):
    f = x0n * c / (2 * np.pi * R)
    print(f"TM0{n}0: {f/1e6:.2f} MHz")

# Radial fields for TM010
r = np.linspace(0, R, 100)
Ez_radial = E0 * j0(2.405 * r / R)
Hphi_radial = E0 / eta * j1(2.405 * r / R)  # corrected H-field

plt.figure()
plt.plot(r, Ez_radial, color='blue')
plt.title("Radial E-field TM010")
plt.xlabel("Radius (m)")
plt.ylabel("E-field (arb)")
plt.grid(True)
plt.savefig("Efield_radial_TM010.png")
plt.close()

plt.figure()
plt.plot(r, Hphi_radial, color='red')
plt.title("Radial H-field TM010")
plt.xlabel("Radius (m)")
plt.ylabel("H-field (arb)")
plt.grid(True)
plt.savefig("Hfield_radial_TM010.png")
plt.close()
print("Radial E/H plots saved.")

# Axial fields along cavity
z = np.linspace(0, N*cell_length, 500)
E_axial = np.sin(np.pi * z / (N*cell_length)) * E0
H_axial = E_axial / eta

# 3D H-field visualization
theta = np.linspace(0, 2*np.pi, 50)
r_grid, theta_grid = np.meshgrid(r, theta)
X = r_grid * np.cos(theta_grid)
Y = r_grid * np.sin(theta_grid)

# Repeat H_axial along radial & angular directions
H3D = np.tile(H_axial[:len(r)], (len(theta),1))
points = np.c_[X.ravel(), Y.ravel(), H3D.ravel()]
cloud = pv.PolyData(points)
cloud.plot(render_points_as_spheres=True, point_size=3, color='red')

# Surface resistance
sigma_cu = 5.8e7
Rs_cu = np.sqrt(np.pi * 4*np.pi*1e-7 * f0 / sigma_cu)
Rs_nb = 1e-9
print(f"Rs (Cu): {Rs_cu:.2e} Ω, Rs (Nb SC): {Rs_nb:.2e} Ω")

# Q-factor and power loss
Q_cu = omega0 * U / Rs_cu
Q_nb = omega0 * U / Rs_nb
P_cu = omega0 * U / Q_cu
P_nb = omega0 * U / Q_nb
print(f"Q(Cu): {Q_cu:.2e}, P_loss: {P_cu:.2e}")
print(f"Q(Nb): {Q_nb:.2e}, P_loss: {P_nb:.2e}")

# Peak fields and accelerating gradient
E_peak = np.max(Ez_radial)
H_peak = np.max(Hphi_radial)
E_acc = np.mean(E_axial)
print(f"Peak E-field: {E_peak:.2f} arb")
print(f"Peak H-field: {H_peak:.3f} arb")
print(f"Approx. accelerating gradient: {E_acc:.2f} arb")
print("Multi-cell TESLA cavity analysis with HOMs complete!")

# Additional plots (saved only)

# Axial E-field along cavity
plt.figure()
plt.plot(z, E_axial, color='blue')
plt.title("Axial E-field TM010 (9-cell)")
plt.xlabel("z (m)")
plt.ylabel("E-field (arb)")
plt.grid(True)
plt.savefig("Efield_axial.png")
plt.close()

# Radial fields for HOMs TM011, TM020
hom_zeros = [5.520, 8.654]  # TM011, TM020
for i, x0n in enumerate(hom_zeros, 1):
    Ez_HOM = E0 * j0(x0n * r / R)
    H_HOM = E0 / eta * j1(x0n * r / R)
    
    plt.figure()
    plt.plot(r, Ez_HOM)
    plt.title(f"Radial E-field TM0{i}0")
    plt.xlabel("Radius (m)")
    plt.ylabel("E-field (arb)")
    plt.grid(True)
    plt.savefig(f"Efield_radial_TM0{i}0.png")
    plt.close()
    
    plt.figure()
    plt.plot(r, H_HOM)
    plt.title(f"Radial H-field TM0{i}0")
    plt.xlabel("Radius (m)")
    plt.ylabel("H-field (arb)")
    plt.grid(True)
    plt.savefig(f"Hfield_radial_TM0{i}0.png")
    plt.close()

# Q vs Frequency plot
frequencies = [f0, f0*2.3, f0*3.6]  # approx TM010, TM011, TM020
Q_values = [Q_nb, Q_nb/2, Q_nb/4]
plt.figure()
plt.plot(frequencies, Q_values, 'o-', color='green')
plt.title("Q-factor vs Mode Frequency")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Q-factor (arb)")
plt.grid(True)
plt.savefig("Q_vs_Frequency.png")
plt.close()

# Power Loss vs Frequency plot
P_values = [P_nb, P_nb*2, P_nb*3]
plt.figure()
plt.plot(frequencies, P_values, 'o-', color='red')
plt.title("Power Loss vs Mode Frequency")
plt.xlabel("Frequency (Hz)")
plt.ylabel("P_loss (arb)")
plt.grid(True)
plt.savefig("PowerLoss_vs_Frequency.png")
plt.close()
