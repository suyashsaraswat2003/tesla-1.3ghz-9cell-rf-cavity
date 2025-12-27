import cadquery as cq

# ====== Parameters ======
num_cells = 9           # Number of cells
cell_length = 103.3
wall_thickness = 2

# Iris and equator sizes
A_iris = 37.2
B_iris = 29
A_eq = 30.2
B_eq = 29

# Blend point ratios along X-axis
blend_ratios = [0.1, 0.2, 0.3, 0.4, 0.5]

# ====== Create single cell ======
def create_single_cell():
    points = [
        (0, 0),                               # Iris bottom
        (A_iris*0.3, B_iris*0.2),
        (A_iris*0.6, B_iris*0.5),
        (A_iris, B_iris),                      # Iris top
        (cell_length*blend_ratios[0], B_eq*0.3),
        (cell_length*blend_ratios[1], B_eq*0.45),
        (cell_length*blend_ratios[2], B_eq*0.6),
        (cell_length*blend_ratios[3], B_eq*0.75),
        (cell_length*blend_ratios[4], B_eq*0.9),
        (cell_length/2 + A_eq, B_eq),         # Equator top
        (cell_length/2 + A_eq*0.5, B_eq*0.5),
        (cell_length/2, 0)                     # Equator bottom
    ]

    # Create 2D profile
    wp = cq.Workplane("XZ").polyline(points).close()

    # Revolve to 3D
    cell_3D = wp.revolve(360, (0,0,0), (0,0,1))

    # Apply wall thickness
    return cell_3D.faces(">Z").shell(-wall_thickness)

# ====== Create multi-cell cavity ======
cavity = create_single_cell()
for i in range(1, num_cells):
    cavity = cavity.union(create_single_cell().translate((i*cell_length, 0, 0)))

# ====== Export ======
cq.exporters.export(cavity, f"TESLA_1p3GHz_Cavity_{num_cells}cells.step")
cq.exporters.export(cavity, f"TESLA_1p3GHz_Cavity_{num_cells}cells.stl")

print(f"{num_cells}-cell TESLA cavity created and exported!")
