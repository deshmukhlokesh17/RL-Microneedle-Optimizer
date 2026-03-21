import sys
import numpy as np
from simulation import simulate

def test_needle(name, L_mm, D_mm, A_deg, P_mm):
    print(f"\n--- Testing {name} ---")
    print(f"Params: Length={L_mm}mm, Diameter={D_mm}mm, Angle={A_deg}°, Pitch={P_mm}mm")
    try:
        force, stress, cum_stress, pen_depth, success = simulate(
            needle_length=L_mm * 1e-3,
            base_diameter=D_mm * 1e-3,
            taper_angle_deg=A_deg,
            pitch=P_mm * 1e-3,
            verbose=True
        )
        print(f"Result: Force={force:.4f} N, Stress={stress/1e6:.2f} MPa, CumStress={cum_stress:.2e}, PenDepth={pen_depth*1000:.3f} mm, Success={success}\n")
    except Exception as e:
        print(f"Simulation failed with error: {e}")

if __name__ == "__main__":
    # Test cases: small, long, thick
    test_needle("Small Needle", L_mm=0.5, D_mm=0.18, A_deg=10.0, P_mm=0.6)
    test_needle("Long Needle", L_mm=0.8, D_mm=0.25, A_deg=15.0, P_mm=0.6)
    test_needle("Thick Needle", L_mm=0.6, D_mm=0.30, A_deg=25.0, P_mm=0.6)
