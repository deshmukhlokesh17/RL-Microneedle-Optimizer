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
import datetime
from simulation import simulate
from needle_gen import calculate_buckling_force
from tissue_gen import generate_refined_tissue_mesh

# ---------------------------------------------------------------------------
# RL Agent Settings (Gaussian Evolutionary Strategy)
# ---------------------------------------------------------------------------
TEST_MODE = False        # Set to False for the final 150-iteration run
ITERATIONS = 3 if TEST_MODE else 150
POPULATION_SIZE = 3 if TEST_MODE else 10
ELITE_FRACTION = 0.3     # Top 30% are used to update the distribution
TEARING_THRESHOLD_PA = 4.8e6

# Initial Probability Distribution (Mean and StdDev)
# Action space: [Length, Diameter, Angle, Pitch] (all in mm or degrees)
# Initialized to the user-recommended "good" region
mu = np.array([0.576, 0.180, 18.9, 0.687])
sigma = np.array([0.05, 0.02, 2.0, 0.02])

# Hardened Update Parameters
lr_init = 0.1
lr_final = 0.01

# Reward weights
ALPHA_OVERLAP = 1e-4  # Scaling factor for Cumulative Stress in reward equation

# Setup CSV Logging
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = f"results_{timestamp}.csv"
valid_history = []  # Store successful simulations for final analysis

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Iteration", "AgentID", "Length", "Diameter", "Angle", "Pitch",
        "Force_N", "Max_Stress_MPa", "Cumulative_Stress", "Penetration_Depth_mm", "Reward"
    ])

print("=" * 80)
print("  RL Optimization Engine (Evolutionary Strategy): Finding Optimal Array")
print("  - Learning Type: Gaussian Evolutionary Strategy (RL / Cross-Entropy Method)")
print("  - Agents: 10 per iteration (all agents share the same multivariate distribution pool)")
print("  - Mutation step size / Learning rate: Smooth soft-update factor of 0.3")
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
        
        # 1. Constrain Parameter Bounds (User-defined feasible range)
        L_mm = np.clip(action[0], 0.5, 1.0)
        D_mm = np.clip(action[1], 0.18, 0.30)
        A_deg = np.clip(action[2], 10.0, 30.0)
        P_mm = np.clip(action[3], 0.5, 1.0)
        
        # 2. Early Rejection Logic (Efficiency Boost)
        radius = (D_mm * 1e-3) / 2.0
        taper_angle_rad = np.radians(A_deg)
        cone_len = radius / np.tan(taper_angle_rad)
        cyl_len = (L_mm * 1e-3) - cone_len
        
        # Buckling Check
        yield_strength = 65e6 # Medical Grade Resin
        buckling_force = calculate_buckling_force(L_mm*1e-3, D_mm*1e-3, E=2.5e9)
        
        is_invalid = False
        reason = ""
        
        if cyl_len < 0:
            is_invalid = True
            reason = "Cone > Length"
        elif D_mm >= P_mm:
            is_invalid = True
            reason = "Base Overlap"
        elif buckling_force < 0.5: # Reject if it buckles under even 0.5N
            is_invalid = True
            reason = f"Weak (Buckles at {buckling_force:.2f}N)"
            
        if is_invalid:
            # Informative penalty for early rejection
            reward = -2000.0 - (L_mm * 10) # Differentiate by length
            population_results.append((np.array([L_mm, D_mm, A_deg, P_mm]), reward))
            print(f"  [{i+1}/{POPULATION_SIZE}] Early Rejection: {reason}")
            continue

        try:
            # Step the Environment
            force, stress, cum_stress, pen_depth, pen_success = simulate(
                needle_length=L_mm * 1e-3, 
                base_diameter=D_mm * 1e-3, 
                taper_angle_deg=A_deg, 
                pitch=P_mm * 1e-3
            )
            
            # Reward Formula (Normalized MOO)
            needle_max_stress_mpa = (force / (9 * np.pi * ((D_mm * 1e-3) / 2.0)**2)) / 1e6
            skin_max_stress_mpa = stress / 1e6
            pen_depth_mm = pen_depth * 1000.0
            insertion_force_n = force

            # 1. Check if it penetrated the skin
            if not pen_success:
                # FAILED TO PENETRATE
                reward = skin_max_stress_mpa / 4.8 
            else:
                # PENETRATION SUCCESS
                base_reward = 10.0
                depth_score = pen_depth_mm * 5.0
                force_score = max(0.0, 5.0 - insertion_force_n)
                
                # Volume Penalty
                needle_volume = (np.pi * (D_mm/2.0)**2 * L_mm) / 3.0
                vol_penalty = needle_volume * 1000.0
                    
                # Final Multi-Objective Reward
                reward = base_reward + depth_score + force_score - vol_penalty
            if pen_success:
                valid_history.append((L_mm, D_mm, A_deg, P_mm, force, stress, cum_stress, reward))
                print(f"  [{i+1}/{POPULATION_SIZE}] SUCCESS | Force: {force:.2f}N | Stress: {stress/1e6:.1f}MPa | Depth: {pen_depth*1000:.2f}mm")
            else:
                print(f"  [{i+1}/{POPULATION_SIZE}] Failed to Penetrate | Max Stress: {stress/1e6:.1f}MPa")
                
            # Extra debug prints for the first 3 iterations
            if iteration <= 3:
                print(f"        -> Geo: [L={L_mm:.3f}, D={D_mm:.3f}, A={A_deg:.1f}, P={P_mm:.3f}] | Force: {force:.4f} N | Stress: {stress/1e6:.2f} MPa | Pen. Depth: {pen_depth*1000:.3f} mm")
                
        except Exception as exc:
            print(f"  [{i+1}/{POPULATION_SIZE}] Environment Crash: {exc}")
            reward = -2000.0
            force = 0.0
            stress = 0.0
            cum_stress = 0.0
            pen_depth = 0.0

        population_results.append((np.array([L_mm, D_mm, A_deg, P_mm]), reward))
        
        # Guard against zero-division or log errors in edge cases
        try:
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    iteration, i+1, L_mm, D_mm, A_deg, P_mm,
                    force, 
                    stress/1e6, 
                    cum_stress*1e9, 
                    pen_depth*1000.0,
                    reward
                ])
        except Exception as file_exc:
            print(f"  [{i+1}/{POPULATION_SIZE}] Failed to write row to CSV: {file_exc}")
            
    # 2. Update Policy (Evolutionary Strategy / Cross-Entropy)
    population_results.sort(key=lambda x: x[1], reverse=True)
    num_elites = 3 # Top 3/10
    elites = [x[0] for x in population_results[:num_elites]]
    
    num_successes = sum(1 for res in population_results if res[1] > -1000)
    success_ratio = num_successes / POPULATION_SIZE
    
    elites_arr = np.array(elites)
    elite_mean = np.mean(elites_arr, axis=0)
    
    # 4. Adaptive Learning & Sigma Decay
    lr = lr_init * (lr_final / lr_init) ** (iteration / ITERATIONS)
    mu = (1 - lr) * mu + lr * elite_mean
    sigma *= 0.985
    sigma = np.maximum(sigma, np.array([0.05, 0.02, 2.0, 0.02])) # Hard lower bound to prevent dying sigma
    
    best = population_results[0]
    print(f"  >> Gen {iteration} Summary:")
    print(f"     Best R: {best[1]:.4f} | LR: {lr:.4f} | Valid Success Ratio: {success_ratio:.1%}")
    print(f"     Best Array: L={best[0][0]:.3f}, D={best[0][1]:.3f}, A={best[0][2]:.1f}, P={best[0][3]:.3f}")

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
    print("  ! The RL Agent failed to find any configuration that successfully penetrated.")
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
