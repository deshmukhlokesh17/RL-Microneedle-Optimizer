import gmsh
import sys

def generate_refined_tissue_mesh(needle_positions, radius: float, output_file: str = "tissue_refined.msh"):
    """Generates a 4mm x 4mm x 2.02mm tissue block with two layers:
    1. Stratum Corneum (SC): 0.02 mm thickness (Top)
    2. Dermis/Epidermis (Base): Exactly 2.0 mm
    Total depth = 2.02 mm. Width = 4.0 mm.
    """
    try:
        gmsh.initialize()
        gmsh.model.add("SkinTissueRefined")

        # SC Layer (z from -0.02mm to 0mm)
        sc = gmsh.model.occ.addBox(-2.0e-3, -2.0e-3, -0.02e-3, 4.0e-3, 4.0e-3, 0.02e-3)
        # Base Layer (z from -2.02mm to -0.02mm)
        base = gmsh.model.occ.addBox(-2.0e-3, -2.0e-3, -2.02e-3, 4.0e-3, 4.0e-3, 2.0e-3)

        # Synchronize and fragment to ensure conformal mesh at the interface
        out, out_map = gmsh.model.occ.fragment([(3, sc)], [(3, base)])
        gmsh.model.occ.synchronize()

        # Identify volumes by center of mass
        volumes = gmsh.model.getEntities(3)
        sc_vol = []
        base_vol = []
        for v in volumes:
            com = gmsh.model.occ.getCenterOfMass(v[0], v[1])
            if com[2] > -0.02e-3:
                sc_vol.append(v[1])
            else:
                base_vol.append(v[1])

        gmsh.model.addPhysicalGroup(3, sc_vol, 1, "StratumCorneum")
        gmsh.model.addPhysicalGroup(3, base_vol, 2, "Dermis")

        # Add points for refinement at each needle center on the surface (z=0)
        points = []
        for pos in needle_positions:
            p_tag = gmsh.model.occ.addPoint(pos[0], pos[1], 0, 1.0)
            gmsh.model.occ.synchronize()
            p = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(p, "PointsList", [p_tag])
            points.append(p)
        
        # Min field to take the closest distance to any needle
        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", points)

        # Threshold field to define refinement zones
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_min)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", 0.04e-3) 
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", 0.50e-3) # Larger background size
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", radius)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", radius * 8) # Gradual transition

        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1) # 3-D Delaunay
        gmsh.model.mesh.generate(3)
        gmsh.write(output_file)
        print(f"Successfully generated 4x4x2.02mm layered refined mesh: {output_file}")

    except Exception as e:
        print(f"Error during layered mesh generation: {e}")
    finally:
        gmsh.finalize()

def generate_tissue():
    """Fallback or default tissue generator."""
    generate_refined_tissue_mesh([], 0.1e-3, "tissue.msh")

if __name__ == "__main__":
    generate_tissue()
