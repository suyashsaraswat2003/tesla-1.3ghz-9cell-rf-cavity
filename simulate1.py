from stl import mesh
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.special import j0, j1, jn_zeros

# ===================== 1. STL Visualization =====================
stl_file = "TESLA_1p3GHz_Cavity_9cells.stl"
cavity_mesh = mesh.Mesh.from_file(stl_file)
vertices = cavity_mesh.vectors.reshape(-1, 3)

pv_mesh = pv.PolyData(vertices)
pv_mesh.plot(show_edges=True, color='lightblue')

# ===================== 2. PHYSICAL & GEOMETRICAL PARAMETERS =====================
c = 3e8
mu0 = 4*np.pi*1e-7
eta = 377

R_eq = 0.1033          # Equator radius (m)
alpha = 0.80           # Elliptical correction factor
R_eff = alpha * R_eq   # Effective RF radius

cell_length = 0.1033
N = 9
k = 0.015
E0 = 1.0
U = 1.0

# ===================== 3. TM010 FUNDAMENTAL FREQUENCY =====================
f0 = 2.405 * c / (2 * np.pi * R_eff)
omega0 = 2 * np.pi * f0
print(f"\nElliptical TM010 frequency: {f0/1e9:.3f} GHz")

# ===================== 4. MULTI-CELL TM010 PASSBAND =====================
mode_numbers = np.arange(1, N + 1)
f_modes = f0 * np.sqrt(1 + k * np.cos(mode_numbers * np.pi / N))
print("\n9-cell TM010 Passband frequencies:")
for i, f in enumerate(f_modes, 1):
    print(f"Mode {i}: {f/1e9:.3f} GHz")

plt.figure()
plt.plot(mode_numbers, f_modes/1e9, 'o-')
plt.xlabel("Mode number")
plt.ylabel("Frequency (GHz)")
plt.title("TM010 Passband (9-cell TESLA)")
plt.grid(True)
plt.savefig("TM010_passband.png")
plt.close()

# ===================== 5. HIGHER ORDER MODES (TM0np) =====================
zeros = jn_zeros(0, 3)  # TM010, TM020, TM030
hom_freqs = zeros * c / (2 * np.pi * R_eff)
labels = ["TM010", "TM020", "TM030"]

print("\nHigher-order modes (TM0np) frequencies:")
for label, freq in zip(labels, hom_freqs):
    print(f"{label}: {freq/1e9:.3f} GHz")

plt.figure()
plt.bar(labels, hom_freqs/1e9)
plt.ylabel("Frequency (GHz)")
plt.title("Higher Order Modes")
plt.grid(True)
plt.savefig("HOM_frequencies.png")
plt.close()

# ===================== 6. RADIAL FIELD DISTRIBUTIONS =====================
r = np.linspace(0, R_eff, 200)
Ez_radial = E0 * j0(2.405 * r / R_eff)
Hphi_radial = E0 / eta * j1(2.405 * r / R_eff)

plt.figure()
plt.plot(r, Ez_radial)
plt.xlabel("Radius (m)")
plt.ylabel("E-field (norm.)")
plt.title("Radial Electric Field TM010")
plt.grid(True)
plt.savefig("Efield_radial_TM010.png")
plt.close()

plt.figure()
plt.plot(r, Hphi_radial)
plt.xlabel("Radius (m)")
plt.ylabel("H-field (norm.)")
plt.title("Radial Magnetic Field TM010")
plt.grid(True)
plt.savefig("Hfield_radial_TM010.png")
plt.close()

print("\nRadial field values computed and plots saved.")

# ===================== 7. AXIAL FIELD (π-MODE) =====================
z = np.linspace(0, N*cell_length, 600)
E_axial = E0 * np.sin(np.pi * z / (N * cell_length))
H_axial = E_axial / eta

plt.figure()
plt.plot(z, E_axial)
plt.xlabel("z (m)")
plt.ylabel("E-field (norm.)")
plt.title("Axial Electric Field (π-mode)")
plt.grid(True)
plt.savefig("Efield_axial.png")
plt.close()

print("\nAxial field along cavity computed and plot saved.")

# ===================== 8. FIELD FLATNESS =====================
cell_centers = np.linspace(cell_length/2, N*cell_length - cell_length/2, N)
field_flatness = np.sin(np.pi * cell_centers / (N * cell_length))

plt.figure()
plt.plot(range(1, N+1), field_flatness, 'o-')
plt.xlabel("Cell number")
plt.ylabel("Normalized Field")
plt.title("Field Flatness Along 9 Cells")
plt.grid(True)
plt.savefig("Field_flatness.png")
plt.close()

print("\nField flatness values:")
for i, val in enumerate(field_flatness, 1):
    print(f"Cell {i}: {val:.3f}")

# ===================== 9. 3D H-FIELD VISUALIZATION =====================
theta = np.linspace(0, 2*np.pi, 40)
r_grid, theta_grid = np.meshgrid(r, theta)
X = r_grid * np.cos(theta_grid)
Y = r_grid * np.sin(theta_grid)
H3D = np.tile(H_axial[:len(r)], (len(theta),1))
points = np.c_[X.ravel(), Y.ravel(), H3D.ravel()]
cloud = pv.PolyData(points)
cloud.plot(render_points_as_spheres=True, point_size=3)

# ===================== 10. SURFACE RESISTANCE =====================
sigma_cu = 5.8e7
Rs_cu = np.sqrt(np.pi * mu0 * f0 / sigma_cu)
Rs_nb = 1e-9
print(f"\nSurface resistance: Rs (Cu) = {Rs_cu:.2e} Ω, Rs (Nb SC) = {Rs_nb:.2e} Ω")

# ===================== 11. Q-FACTOR AND POWER LOSS =====================
Q_cu = omega0 * U / Rs_cu
Q_nb = omega0 * U / Rs_nb
P_cu = omega0 * U / Q_cu
P_nb = omega0 * U / Q_nb

print("\nQ-factor and power loss:")
print(f"Copper  Q = {Q_cu:.2e}, P_loss = {P_cu:.2e}")
print(f"Niobium Q = {Q_nb:.2e}, P_loss = {P_nb:.2e}")

# ===================== 12. Q vs Frequency =====================
plt.figure()
plt.plot(hom_freqs/1e9, [Q_nb, Q_nb/2, Q_nb/4], 'o-')
plt.xlabel("Frequency (GHz)")
plt.ylabel("Q-factor (arb)")
plt.title("Q-factor vs Frequency")
plt.grid(True)
plt.savefig("Q_vs_Frequency.png")
plt.close()

# ===================== 13. Power Loss vs Frequency =====================
plt.figure()
plt.plot(hom_freqs/1e9, [P_nb, 2*P_nb, 3*P_nb], 'o-')
plt.xlabel("Frequency (GHz)")
plt.ylabel("Power Loss (arb)")
plt.title("Power Loss vs Frequency")
plt.grid(True)
plt.savefig("PowerLoss_vs_Frequency.png")
plt.close()

# ===================== 14. PEAK FIELDS AND ACCELERATING GRADIENT =====================
E_peak = np.max(Ez_radial)
H_peak = np.max(Hphi_radial)
E_acc = np.mean(E_axial)

print("\nPeak fields and accelerating gradient:")
print(f"Peak E-field = {E_peak:.2f} arb")
print(f"Peak H-field = {H_peak:.3e} arb")
print(f"Accelerating gradient ≈ {E_acc:.3f} arb")

print("\nAll calculations complete. All plots saved.")
