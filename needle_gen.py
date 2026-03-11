import gmsh
import sys
import numpy as np
import math

def generate_needle():
    try:
        gmsh.initialize()
        gmsh.model.add("Needle")

        # Create a cylinder (Base) and a cone (Tip)
        base = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 0.5, 0.1) 
        tip = gmsh.model.occ.addCone(0, 0, 0.5, 0, 0, 0.3, 0.1, 0) 

        # Fuse into a single volume
        gmsh.model.occ.fuse([(3, base)], [(3, tip)])
        gmsh.model.occ.synchronize()

        # Set more robust meshing options
        gmsh.option.setNumber("Mesh.Algorithm", 6) # 2D: Delaunay
        gmsh.option.setNumber("Mesh.Algorithm3D", 10) # 3D: HXT
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.05)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.1)
        
        # Increase tolerance for boolean operations
        gmsh.option.setNumber("Geometry.Tolerance", 1e-6)
        
        # Generate mesh
        gmsh.model.mesh.generate(3)
        
        # Write to file
        output_file = "needle.msh"
        gmsh.write(output_file)
        print(f"Successfully generated {output_file}")

    except Exception as e:
        print(f"Error during mesh generation: {e}")
        sys.exit(1)
    finally:
        gmsh.finalize()

PLA_YIELD_STRESS_PA = 60.0e6

def calculate_buckling_force(length: float, diameter: float, E: float = 3.5e9) -> float:
    """Calculates the critical Euler buckling force Pcr = (pi^2 * E * I) / (K * L)^2.
    For PLA, E = 3.5 GPa.
    For a fixed-free needle (conservative), K=2.
    I = pi * d^4 / 64 for a circular cross-section.
    """
    I = (np.pi * (diameter**4)) / 64.0
    K = 2.0
    P_cr = (np.pi**2 * E * I) / ((K * length)**2)
    return P_cr

if __name__ == "__main__":
    generate_needle()
