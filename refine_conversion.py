import meshio

def extract_tetra(msh_filename, xdmf_filename):
    """Reads a .msh file and writes only tetrahedral cells to .xdmf."""
    print(f"Refining {msh_filename} -> {xdmf_filename}")
    try:
        msh = meshio.read(msh_filename)
        
        # Filter for tetrahedral cells
        # Gmsh 3D meshes usually contain 'tetra' for volume
        tetra_cells = [cell for cell in msh.cells if cell.type == "tetra"]
        
        if not tetra_cells:
            print(f"Warning: No 'tetra' cells found in {msh_filename}.")
            return False

        # Create a new mesh object with only tetrahedra
        tetra_mesh = meshio.Mesh(
            points=msh.points,
            cells=tetra_cells
        )
        
        # Write to XDMF
        tetra_mesh.write(xdmf_filename)
        print(f"Successfully wrote tetrahedral mesh to {xdmf_filename}")
        return True
    except Exception as e:
        print(f"Error during refinement of {msh_filename}: {e}")
        return False

if __name__ == "__main__":
    success_needle = extract_tetra("needle.msh", "needle.xdmf")
    success_tissue = extract_tetra("tissue.msh", "tissue.xdmf")
    
    if success_needle and success_tissue:
        print("\nAll meshes refined successfully.")
    else:
        print("\nSome meshes failed to refine.")
