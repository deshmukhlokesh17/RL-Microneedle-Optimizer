import numpy as np
from simulation import simulate

def test_case(name, L_mm, D_mm, A_deg, P_mm):
    print(f"\n==============================================")
    print(f"Test Case: {name}")
    print(f"Params   : L={L_mm}mm, D={D_mm}mm, A={A_deg}deg, P={P_mm}mm")
    print(f"----------------------------------------------")
    try:
        force, stress, cum_stress, pen_depth, success = simulate(
            needle_length=L_mm * 1e-3, 
            base_diameter=D_mm * 1e-3, 
            taper_angle_deg=A_deg, 
            pitch=P_mm * 1e-3
        )
        
        TEARING_THRESHOLD_PA = 15e6
        if not success:
            reward = -2000.0
        else:
            normalized_force = force / 10.0
            normalized_stress = stress / TEARING_THRESHOLD_PA
            reward = - abs((pen_depth * 1000.0) - 0.6) * 50.0 \
                     - (normalized_force * 30.0) \
                     - (normalized_stress * 20.0)
                     
        print(f"Insertion Force N    : {force:.4f}")
        print(f"True Penetration mm  : {pen_depth*1e3:.4f}")
        print(f"Peak Von Mises MPa   : {stress/1e6:.2f}")
        print(f"Reward               : {reward:.4f}")
    except Exception as e:
        print(f"Simulation failed: {e}")

if __name__ == "__main__":
    # Case A: Small needle
    test_case("A: Small Needle", L_mm=0.3, D_mm=0.1, A_deg=20.0, P_mm=0.6)

    # Case B: Long needle
    test_case("B: Long Needle", L_mm=1.2, D_mm=0.2, A_deg=15.0, P_mm=0.6)

    # Case C: Thick needle
    test_case("C: Thick Needle", L_mm=0.6, D_mm=0.4, A_deg=35.0, P_mm=0.6)
