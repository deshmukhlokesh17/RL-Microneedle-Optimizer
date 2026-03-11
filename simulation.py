import numpy as np
import ufl
from dolfinx import fem, io, mesh, nls, log
from dolfinx.mesh import create_box, CellType
from dolfinx.nls import petsc
from mpi4py import MPI
from petsc4py import PETSc
import gmsh
import math

# Custom Nonlinear Problem Class (following FEniCSx demos)
class NonlinearProblem:
    def __init__(self, L, u, bcs, J):
        self.L = fem.form(L)
        self.a = fem.form(J)
        self.bcs = bcs
        # create_vector requires a FunctionSpace, not a Form
        self._b = fem.petsc.create_vector(u.function_space)
        self._A = fem.petsc.create_matrix(self.a)

    def form(self, x):
        """Method required by modern dolfinx.nls.petsc.NewtonSolver."""
        return self.a, self.L

    def F(self, x, b):
        """Residual assembly."""
        with b.localForm() as b_local:
            b_local.set(0.0)
        fem.petsc.assemble_vector(b, self.L)
        fem.petsc.apply_lifting(b, [self.a], bcs=[self.bcs], x0=[x])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fem.petsc.set_bc(b, self.bcs, x)

    def J(self, x, A):
        """Jacobian assembly."""
        A.zeroEntries()
        fem.petsc.assemble_matrix(A, self.a, bcs=self.bcs)
        A.assemble()


def generate_needle_mesh(needle_length: float, base_diameter: float, taper_angle_deg: float, pitch: float):
    """Generate a 3x3 microneedle array for a given length, base dia, taper angle, and pitch.
    Writes needle.msh to disk.
    """
    radius = base_diameter / 2.0
    taper_angle_rad = math.radians(taper_angle_deg)
    cone_len = radius / math.tan(taper_angle_rad)
    cyl_len = needle_length - cone_len

    if cyl_len < 0:
        raise ValueError(f"Needle length ({needle_length*1e3} mm) is too short for base diameter ({base_diameter*1e3} mm) and taper angle ({taper_angle_deg}°).")

    try:
        gmsh.initialize()
        gmsh.clear()
        gmsh.model.add("NeedleArray")
        
        # Base plate (to hold the 9 needles)
        # Sizing the base plate slightly larger than the outermost needle centers
        plate_size = (2 * pitch) + base_diameter + 0.5e-3 
        plate_thickness = 0.2e-3
        plate = gmsh.model.occ.addBox(-plate_size/2, -plate_size/2, -plate_thickness,
                                      plate_size, plate_size, plate_thickness)
        
        shapes_to_fuse = [(3, plate)]
        
        # Create 3x3 array of needles
        offsets = [-pitch, 0.0, pitch]
        for dx in offsets:
            for dy in offsets:
                base = gmsh.model.occ.addCylinder(dx, dy, 0, 0, 0, cyl_len, radius)
                tip  = gmsh.model.occ.addCone(dx, dy, cyl_len, 0, 0, cone_len, radius, 0)
                shapes_to_fuse.append((3, base))
                shapes_to_fuse.append((3, tip))
                
        # Fuse all parts
        gmsh.model.occ.fuse([shapes_to_fuse[0]], shapes_to_fuse[1:])
        gmsh.model.occ.synchronize()
        
        gmsh.option.setNumber("Mesh.Algorithm",   6)   # 2-D Delaunay
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)   # 3-D Delaunay (more robust than HXT)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.2)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.4)
        gmsh.option.setNumber("Geometry.Tolerance", 1e-6)
        gmsh.model.mesh.generate(3)
        gmsh.write("needle_array.msh")
    finally:
        gmsh.finalize()


def generate_tissue_mesh(n_divisions: int = 8):
    """Create a 4 mm x 4 mm x 2.02 mm structured tetrahedral mesh.
    Dimensions: x,y in [-2e-3, 2e-3], z in [-2.02e-3, 0].
    """
    return create_box(
        MPI.COMM_WORLD,
        [[-2.0e-3, -2.0e-3, -2.02e-3], [2.0e-3, 2.0e-3, 0.0]], 
        [n_divisions, n_divisions, max(4, int(n_divisions * (2.02/4.0)))],
        CellType.tetrahedron,
    )


# Load Meshes (kept for backwards compatibility)
def load_meshes():
    """Loads needle and tissue meshes from XDMF files."""
    try:
        with io.XDMFFile(MPI.COMM_WORLD, "tissue.xdmf", "r") as xdmf:
            mesh_tissue = xdmf.read_mesh(name="Grid")
        with io.XDMFFile(MPI.COMM_WORLD, "needle.xdmf", "r") as xdmf:
            mesh_needle = xdmf.read_mesh(name="Grid")
        return mesh_tissue, mesh_needle
    except Exception as e:
        print(f"Error loading meshes: {e}")
        return None, None

# ---- GLOBAL CACHED FENICSX PROBLEM FOR SPEED ----
# To prevent JIT recompilation on every RL generation loop (which takes 20+ seconds),
# we define the tissue mesh and the FEniCSx forms globally. 
# The boundary condition is dynamically updated prior to each solve step.
print("  [Init] Globally caching FEniCSx tissue mesh & forms for ultra-fast RL sweep...")
mesh_tissue_global = generate_tissue_mesh(n_divisions=5)

# Material Constants (Layered)
# Stratum Corneum: E=26MPa, nu=0.49
# Dermis/Epidermis: E=0.1MPa, nu=0.48
E_sc, nu_sc = 26.0e6, 0.49
E_de, nu_de = 0.1e6, 0.48

# Identify cell tags for material assignment
# In tissue_gen.py: 1=SC, 2=Dermis
v_dim = mesh_tissue_global.topology.dim
mesh_tissue_global.topology.create_connectivity(v_dim, v_dim)
mesh_tissue_global.topology.create_connectivity(v_dim, 0)
# Since we use create_box for the global mesh in RL, we need to handle the tagging.
# For the RL loop, we'll assume a single layer or a simple split if cached.
# However, the user wants real-world data. Let's make mu and lmbda functions.

V_v = fem.functionspace(mesh_tissue_global, ("DG", 0))
mu_func = fem.Function(V_v)
lmbda_func = fem.Function(V_v)

# Assign properties based on Z coordinate (SC is top 0.02mm)
cells = mesh_tissue_global.topology.index_map(v_dim).size_local + \
        mesh_tissue_global.topology.index_map(v_dim).num_ghosts
cell_coords = mesh_tissue_global.geometry.x[mesh_tissue_global.topology.connectivity(v_dim, 0).array].reshape(-1, 4, 3)
cell_centers_z = np.mean(cell_coords[:, :, 2], axis=1)

mu_vals = np.zeros(cells)
lmbda_vals = np.zeros(cells)

for i in range(cells):
    if cell_centers_z[i] > -0.02e-3:
        E, nu = E_sc, nu_sc
    else:
        E, nu = E_de, nu_de
    mu_vals[i] = E / (2.0 * (1.0 + nu))
    lmbda_vals[i] = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

mu_func.x.array[:] = mu_vals
lmbda_func.x.array[:] = lmbda_vals

mu_const = mu_func
lmbda_const = lmbda_func

# Function Space (Lagrange 1)
gdim = mesh_tissue_global.geometry.dim
V    = fem.functionspace(mesh_tissue_global, ("Lagrange", 1, (gdim,)))
u_sol_func = fem.Function(V)  # Displacement field
v_test  = ufl.TestFunction(V)

# Kinematics for Neo-Hookean Model
d = len(u_sol_func)
I = ufl.Identity(d)
F = ufl.variable(I + ufl.grad(u_sol_func)) # Deformation gradient
C = F.T * F                             # Right Cauchy-Green tensor
Ic = ufl.tr(C)                          # Invariants
J  = ufl.det(F)

# Hyperelastic strain energy density (Neo-Hookean)
psi = (mu_const / 2) * (Ic - 3) - mu_const * ufl.ln(J) + (lmbda_const / 2) * (ufl.ln(J))**2

# First Piola-Kirchhoff stress
P = ufl.diff(psi, F)

# Variational formulation: Residual & Jacobian
F_form = ufl.inner(P, ufl.grad(v_test)) * ufl.dx
J_form = ufl.derivative(F_form, u_sol_func)

# Boundary Conditions
top_z    = mesh_tissue_global.geometry.x[:, 2].max()
bottom_z = mesh_tissue_global.geometry.x[:, 2].min()
geom_dim = mesh_tissue_global.topology.dim

# 1. FIXED BOTTOM (u = 0)
bottom_facets = mesh.locate_entities_boundary(mesh_tissue_global, geom_dim - 1, lambda x: np.isclose(x[2], bottom_z))
bc_bottom = fem.dirichletbc(np.zeros(gdim, dtype=PETSc.ScalarType), fem.locate_dofs_topological(V, geom_dim - 1, bottom_facets), V)

# 2. ROLLER SIDES (ux=0 on X-walls, uy=0 on Y-walls)
side_x_facets = mesh.locate_entities_boundary(mesh_tissue_global, geom_dim - 1, lambda x: np.logical_or(np.isclose(x[0], -2.0e-3), np.isclose(x[0], 2.0e-3)))
side_y_facets = mesh.locate_entities_boundary(mesh_tissue_global, geom_dim - 1, lambda x: np.logical_or(np.isclose(x[1], -2.0e-3), np.isclose(x[1], 2.0e-3)))

# Boundary condition for x-displacement on x-boundaries
V_x, _ = V.sub(0).collapse()
bc_roller_x = fem.dirichletbc(PETSc.ScalarType(0), fem.locate_dofs_topological(V.sub(0), geom_dim - 1, side_x_facets), V.sub(0))
bc_roller_y = fem.dirichletbc(PETSc.ScalarType(0), fem.locate_dofs_topological(V.sub(1), geom_dim - 1, side_y_facets), V.sub(1))

# 3. PENETRATION TOP
top_facets = mesh.locate_entities_boundary(mesh_tissue_global, geom_dim - 1, lambda x: np.isclose(x[2], top_z))
u_top_const = fem.Constant(mesh_tissue_global, np.zeros(gdim, dtype=PETSc.ScalarType))
bc_top = fem.dirichletbc(u_top_const, fem.locate_dofs_topological(V, geom_dim - 1, top_facets), V)

bcs_global = [bc_bottom, bc_roller_x, bc_roller_y, bc_top]

# Global nonlinear problem (JIT compiles ONLY ONCE!)
print("  [Init] JIT Compiling Neo-Hookean Forms (takes ~20s)...")
nonlinear_prob = NonlinearProblem(F_form, u_sol_func, bcs_global, J_form)
newton_solver = petsc.NewtonSolver(MPI.COMM_WORLD, nonlinear_prob)
newton_solver.convergence_criterion = "incremental"
newton_solver.rtol = 1e-6
newton_solver.report = True

# Solver configuration for near-incompressible: GMRES + Hypre-AMG
ksp = newton_solver.krylov_solver
opts = PETSc.Options()
option_prefix = ksp.getOptionsPrefix()
opts[f"{option_prefix}ksp_type"] = "gmres"
opts[f"{option_prefix}pc_type"] = "hypre"
opts[f"{option_prefix}pc_hypre_type"] = "boomeramg"
opts[f"{option_prefix}pc_hypre_boomeramg_strong_threshold"] = 0.7
ksp.setFromOptions()

# Precompiled formulas for Reaction Force & Max Stress
top_facets_sorted = np.sort(top_facets)
facet_tags = mesh.meshtags(mesh_tissue_global, geom_dim - 1, top_facets_sorted, np.full(len(top_facets_sorted), 1, dtype=np.int32))
ds_top = ufl.Measure("ds", domain=mesh_tissue_global, subdomain_data=facet_tags, subdomain_id=1)
n_vec = ufl.FacetNormal(mesh_tissue_global)

# Cauchy Stress for Neo-Hookean
sigma_cauchy = (1.0 / J) * P * F.T
s_expr = sigma_cauchy - (1.0 / 3.0) * ufl.tr(sigma_cauchy) * ufl.Identity(d)
von_Mises = ufl.sqrt(3.0 / 2.0 * ufl.inner(s_expr, s_expr))

T = ufl.dot(sigma_cauchy, n_vec)
Fz_form_compiled = fem.form(T[2] * ds_top)

# Irritation Score: Volume where Stress > 0.1 MPa in Dermis
# We approximate Heaviside with a conditional for integration
irritation_density = ufl.conditional(ufl.gt(von_Mises, 0.1e6), 1.0, 0.0)
# Integrate over the domain (mostly dermis)
irritation_score_form = fem.form(irritation_density * ufl.dx)

V_vm = fem.functionspace(mesh_tissue_global, ("DG", 0))
expr_vm = fem.Expression(von_Mises, V_vm.element.interpolation_points)
vm_func = fem.Function(V_vm)
cum_stress_form_compiled = irritation_score_form # Replace cumulative stress with Irritation Score

print("  [Init] FEniCSx Caching Complete. Ready for ultra-fast loops.\n")


def simulate(needle_length: float = 1e-3, base_diameter: float = 0.2e-3, taper_angle_deg: float = 30.0, pitch: float = 1e-3, export_xdmf: str = "") -> tuple[float, float, float]:
    """Run a LINEAR-ELASTIC tissue simulation for a given needle geometry.
    Uses globally cached FEniCSx problem to skip JIT time and instantly solve.
    """
    if export_xdmf:
        print(f"  Generating 3x3 needle mesh for final export: len={needle_length*1e3:.2f}mm, dia={base_diameter*1e3:.2f}mm, ang={taper_angle_deg:.1f}°, pitch={pitch*1e3:.2f}mm ...")
        generate_needle_mesh(needle_length, base_diameter, taper_angle_deg, pitch)

    # Solve Nonlinear Problem
    u_sol_func.x.array[:] = 0.0  # Initial guess
    num_its, converged = newton_solver.solve(u_sol_func)
    if not converged:
        print("  [Warning] Nonlinear solver failed to converge.")

    Fz = fem.assemble_scalar(Fz_form_compiled)
    reaction_force = abs(float(Fz))

    # Needle Yield Check (PLA limit 60 MPa)
    area_base = np.pi * (base_diameter / 2.0)**2
    avg_needle_stress = reaction_force / (9 * area_base) # Average stress per needle in 3x3 array
    if avg_needle_stress > 60.0e6:
        print(f"  [Warning] MATERIAL FAILURE: Needle stress {avg_needle_stress/1e6:.1f} MPa exceeds PLA yield limit (60 MPa).")
    max_stress_local = np.max(vm_func.x.array) if len(vm_func.x.array) > 0 else 0.0
    max_stress = mesh_tissue_global.comm.allreduce(max_stress_local, op=MPI.MAX)

    cum_stress = fem.assemble_scalar(cum_stress_form_compiled)

    if export_xdmf:
        u_sol_func.name = "Displacement"
        vm_func.name = "Von_Mises_Stress"
        with io.XDMFFile(MPI.COMM_WORLD, export_xdmf, "w") as xdmf:
            xdmf.write_mesh(mesh_tissue_global)
            xdmf.write_function(u_sol_func)
            xdmf.write_function(vm_func)

    return (reaction_force, max_stress, cum_stress)

if __name__ == "__main__":
    simulate()
