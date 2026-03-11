from simulation import simulate
from tissue_gen import generate_refined_tissue_mesh
import numpy as np

# Optimal parameters from RL run
W_L_mm = 0.6000
W_D_mm = 0.2160
W_A_deg = 19.2091
W_P_mm = 0.6301

print(f"--- Running Final High-Fidelity Validation ---")
print(f"L={W_L_mm}mm, D={W_D_mm}mm, A={W_A_deg}deg, P={W_P_mm}mm")

# 1. Generate Refined Mesh (4x4x2.02mm)
offsets = [-W_P_mm * 1e-3, 0.0, W_P_mm * 1e-3]
needle_pos = [[dx, dy] for dx in offsets for dy in offsets]
generate_refined_tissue_mesh(needle_pos, (W_D_mm * 1e-3)/2.0, "tissue_high_fidelity.msh")

# 2. Run High-Fidelity Simulation
simulate(
    needle_length=W_L_mm * 1e-3, 
    base_diameter=W_D_mm * 1e-3, 
    taper_angle_deg=W_A_deg,
    pitch=W_P_mm * 1e-3,
    export_xdmf="optimal_needle_stress.xdmf"
)
print(f"Done. Results saved to optimal_needle_stress.xdmf")
