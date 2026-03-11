"""
rl_engine.py
============
Reinforcement Learning Optimization Engine 
Using Gaussian Evolutionary Strategy (Cross-Entropy Method)
to learn the optimal 3x3 microneedle array configuration.

Optimizes: Length, Base Diameter, Taper Angle, Pitch
Reward: Unconstrained "Painless Efficiency" index
"""

import csv
import random
import numpy as np
from simulation import simulate
from needle_gen import calculate_buckling_force
from tissue_gen import generate_refined_tissue_mesh

# ---------------------------------------------------------------------------
# RL Agent Settings (Gaussian Evolutionary Strategy)
# ---------------------------------------------------------------------------
ITERATIONS = 150
POPULATION_SIZE = 10     # Batch size per iteration
ELITE_FRACTION = 0.3     # Top 30% are used to update the distribution
TEARING_THRESHOLD_PA = 15e6

# Initial Probability Distribution (Mean and StdDev)
# Action space: [Length, Diameter, Angle, Pitch] (all in mm or degrees)
# Initialized to real-world defaults: L=0.6mm, D=0.2mm, A=20deg, P=0.6mm
mu = np.array([0.6, 0.2, 20.0, 0.6])
sigma = np.array([0.1, 0.05, 5.0, 0.05])

# Reward weights
ALPHA_OVERLAP = 1e-4  # Scaling factor for Cumulative Stress in reward equation

# Setup CSV Logging
csv_path = "results_150.csv"
valid_history = []  # Store successful simulations for final analysis

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Iteration", "AgentID", "Length", "Diameter", "Angle", "Pitch",
        "Force_N", "Max_Stress_MPa", "Cumulative_Stress", "Reward"
    ])

print("=" * 80)
print("  RL Optimization Engine (Evolutionary Strategy): Finding Optimal Array")
print("  - Total Parameter Freedom activated.")
print("  - Painless Efficiency Reward enabled.")
print("=" * 80)

for iteration in range(1, ITERATIONS + 1):
    print(f"\n[Generation {iteration}/{ITERATIONS}] Sampling...")
    print(f"  mu    : L={mu[0]:.4f}, D={mu[1]:.4f}, A={mu[2]:.4f}, P={mu[3]:.4f}")
    print(f"  sigma : L={sigma[0]:.4f}, D={sigma[1]:.4f}, A={sigma[2]:.4f}, P={sigma[3]:.4f}")
    
    population_results = []
    
    # 1. Evaluate Population
    for i in range(POPULATION_SIZE):
        # Sample action from Gaussian distribution
        action = np.random.normal(mu, sigma)
        
        # Clip to manufacturing/physical limits to ensure Gmsh stability
        L_mm = np.clip(action[0], 0.1, 1.5)
        D_mm = np.clip(action[1], 0.05, 0.4)
        A_deg = np.clip(action[2], 5.0, 45.0)
        P_mm = np.clip(action[3], 0.5, 0.7) # Bound between 0.5 mm and 0.7 mm
        
        radius = (D_mm * 1e-3) / 2.0
        cone_len = radius / np.tan(np.radians(A_deg))
        cyl_len = (L_mm * 1e-3) - cone_len
        
        if cyl_len < 0 or D_mm >= P_mm:
            reward = -2000.0  # Heavier failure penalty
            population_results.append((np.array([L_mm, D_mm, A_deg, P_mm]), reward))
            print(f"  [{i+1}/{POPULATION_SIZE}] Invalid Geometry (Cone > Length, or Base Overlap).")
            continue

        try:
            # Step the Environment
            force, stress, cum_stress = simulate(
                needle_length=L_mm * 1e-3, 
                base_diameter=D_mm * 1e-3, 
                taper_angle_deg=A_deg, 
                pitch=P_mm * 1e-3
            )
            
            # Painless Efficiency Reward:
            # 1. Maximize Penetration Depth (target 0.6 mm) -> negative absolute error
            r_depth = -abs(L_mm - 0.6) * 50.0   # Higher weight to reach target
            
            # 2. Minimize Required Insertion Force
            r_force = - (force * 20.0)
            
            # 3. Minimize Peak Von Mises Stress
            r_stress = - (stress / TEARING_THRESHOLD_PA) * 10.0
            
            # 4. Minimize Surface Pressure
            area_m2 = np.pi * (radius)**2
            surface_pressure = force / area_m2 if area_m2 > 0 else 0
            r_pressure = - (surface_pressure / 1e8)
            
            # 5. Minimize Irritation (Volume where Stress > 0.1 MPa in Dermis)
            irritation_volume_mm3 = cum_stress * 1e9
            r_irritation = - (irritation_volume_mm3 * 20.0) 
            
            # 6. Euler Buckling Constraint
            p_cr = calculate_buckling_force(L_mm * 1e-3, D_mm * 1e-3)
            r_buckling = 0.0
            if force > p_cr:
                r_buckling = -1000.0
                print(f"        ! BUCKLING FAILURE: Force {force:.4f} N > Pcr {p_cr:.4f} N")
            
            # 7. Material Failure Penalty (PLA Yield 60 MPa)
            area_base = np.pi * radius**2
            avg_needle_stress = force / (9 * area_base)
            r_material = 0.0
            if avg_needle_stress > 60.0e6:
                r_material = -1000.0
                print(f"        ! MATERIAL FAILURE: Needle Stress {avg_needle_stress/1e6:.1f} MPa > 60 MPa")

            # Base Reward aggregation
            reward = r_depth + r_force + r_stress + r_pressure + r_irritation + r_buckling + r_material
            
            # Hard Failure: -500 penalty for exceeding tearing limit
            if stress > TEARING_THRESHOLD_PA:
                reward -= 500.0
                print(f"        ! TISSUE TEAR: Max Stress {stress/1e6:.1f} MPa.")
            elif reward > -500.0: # Store "successful" runs
                valid_history.append((L_mm, D_mm, A_deg, P_mm, force, stress, cum_stress, reward))
                
        except Exception as exc:
            print(f"  [{i+1}/{POPULATION_SIZE}] Environment Crash: {exc}")
            reward = -2000.0

        population_results.append((np.array([L_mm, D_mm, A_deg, P_mm]), reward))
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                iteration, i+1, L_mm, D_mm, A_deg, P_mm,
                force if 'force' in locals() else 0, 
                (stress/1e6) if 'stress' in locals() else 0, 
                (cum_stress*1e9) if 'cum_stress' in locals() else 0, 
                reward
            ])
            
    # 2. Update Policy (Evolutionary Strategy / Cross-Entropy)
    population_results.sort(key=lambda x: x[1], reverse=True)
    num_elites = max(1, int(POPULATION_SIZE * ELITE_FRACTION))
    elites = [x[0] for x in population_results[:num_elites]]
    elite_rewards = [x[1] for x in population_results[:num_elites]]
    
    # Check if the elites are completely failing
    if elite_rewards[0] <= -500.0:
        print(f"  >> Trap state. Expanding variance...")
        sigma = np.clip(sigma * 1.2, 0.001, 0.5) # Cap variance growth
    else:
        elites_arr = np.array(elites)
        new_mu = np.mean(elites_arr, axis=0)
        new_sigma = np.std(elites_arr, axis=0) + 1e-4
        
        # Soft update
        mu = 0.7 * mu + 0.3 * new_mu
        sigma = 0.7 * sigma + 0.3 * new_sigma
        sigma = np.clip(sigma, 0.001, 0.3) # Stability
        
        best = population_results[0]
        print(f"  >> Gen {iteration} Best R={best[1]:.4f} | Array: [L={best[0][0]:.3f}, D={best[0][1]:.3f}, A={best[0][2]:.1f}, P={best[0][3]:.3f}]")

print("\n" + "=" * 80)
print("  RL Training Complete.")
print("=" * 80)

# ---------------------------------------------------------------------------
# Final Analysis & Best Policy Extraction
# ---------------------------------------------------------------------------
print("\n  >>> PHYSICS-DEFINED OPTIMUM DISTRIBUTION <<<")
print(f"  Final mu    : Length={mu[0]:.5f} mm, Diameter={mu[1]:.5f} mm, Angle={mu[2]:.5f}°, Pitch={mu[3]:.5f} mm")
print(f"  Final sigma : Length={sigma[0]:.5f} mm, Diameter={sigma[1]:.5f} mm, Angle={sigma[2]:.5f}°, Pitch={sigma[3]:.5f} mm")

if not valid_history:
    print("  ! The RL Agent failed to find any configuration that didn't tear the skin.")
else:
    valid_history.sort(key=lambda x: x[-1], reverse=True)
    winner = valid_history[0]
    W_L_mm, W_D_mm, W_A_deg, W_P_mm, W_force, W_stress, W_cum, W_reward = winner
    
    print("\n  >>> RL OPTIMAL ARRAY DISCOVERED <<<")
    print(f"  Final Reward : {W_reward:.4f}")
    print(f"  Policy State : Length = {W_L_mm:.4f} mm, Diameter = {W_D_mm:.4f} mm, Angle = {W_A_deg:.4f}°, Pitch = {W_P_mm:.4f} mm")
    print(f"  Environment  : Force = {W_force:.4f} N, Cumul Stress = {W_cum:.4e}, Peak Stress = {W_stress/1e6:.2f} MPa")
    
    export_file = "best_needle_stress.xdmf"
    print(f"\n  Running High-Fidelity Validation Pass...")
    try:
        # 1. Generate Refined Mesh
        offsets = [-W_P_mm * 1e-3, 0.0, W_P_mm * 1e-3]
        needle_pos = [[dx, dy] for dx in offsets for dy in offsets]
        generate_refined_tissue_mesh(needle_pos, (W_D_mm * 1e-3)/2.0, "tissue_high_fidelity.msh")
        
        # 2. Run High-Fidelity Simulation (Neo-Hookean + GMRES/AMG + Refined Mesh)
        # Note: simulation.py is already upgraded to Neo-Hookean & GMRES/AMG
        # For the final pass, we use the best configuration
        print(f"  Simulating best configuration with high-fidelity physics...")
        simulate(
            needle_length=W_L_mm * 1e-3, 
            base_diameter=W_D_mm * 1e-3, 
            taper_angle_deg=W_A_deg,
            pitch=W_P_mm * 1e-3,
            export_xdmf="optimal_needle_stress.xdmf"
        )
        print(f"\n  High-fidelity pass successful. See 'optimal_needle_stress.xdmf' for details.")
    except Exception as e:
        print(f"\n  High-fidelity pass failed: {e}")
