"""Permeability and fluid sources from tracer snapshots on the C2V_brain data (3D), with Darcy flow.

invert_permeability.py (synthetic 2D) on the brain, with one change: the brain is closed. The
velocity has no normal component on the brain surface, u . n = 0, so the flow comes from sources
and sinks inside, an unknown source density f. Given the tracer voxel data at two times t1 < t2,
find m = log(kappa / kappa_0) and f (both DG_0) that solve

    min_{m, f}  1/2 sum_cells |cell| (c(x_cell, t2) - d2_cell)^2  +  1/2 beta (||m||^2 + ||f*||^2)

where f* = f / F is f in units of F = U / L, and c solves, for the Darcy velocity u,

    Darcy (MR-AIV eqs. 2, 3, with sources)   (mu / kappa) u + grad p = 0,   div u = f   in Omega
                                             u . n = 0                                 on dOmega
    transport (MR-AIV eq. 1)                 dc/dt - div(D grad c) + div(c u) = 0      in Omega x (t1, t2]
                                             c = data, linear in time between snapshots on dOmega
                                             c(t1) from d1                             in Omega

The choices (see invert_permeability.py for the ones shared with 2D):
  * The pressure is only determined up to a constant (u . n = 0 everywhere). The Darcy matrix has
    that null space; it is given to PETSc, and MUMPS solves the singular system. Only the part of f
    with zero mean can drive a flow; the solver removes the mean (u . n = 0 means int f = 0).
  * u does not change under kappa -> a kappa, p -> p / a, so the data fix only the shape of kappa;
    the L2 term on m fixes its size (kappa_0, from the literature: MR-AIV's low-permeability value).
  * Darcy uses a ufl.MixedFunctionSpace (RT_1 and DG_0 as separate spaces), so u . n = 0 is a bc on
    the RT_1 space itself. dolfinx-adjoint 0.4.1 cannot differentiate a blocked problem with
    respect to a control (ufl.adjoint swaps only one of the three arguments), so the Darcy solve
    is its own pyadjoint Block with a hand-written adjoint (DarcyBlock below; a class because
    pyadjoint's Block interface needs one). The system is symmetric: the adjoint solve reuses the
    forward LU factorization.
  * The data are block means of the voxels (make_c2v_voxel_mesh.py): one hexahedron per block,
    DG_0 data, and the misfit at the cell centroids (one-point rule).
  * ufl-units makes the equations dimensionless; the mesh is in units of L = 10 mm.

Configuration, as the C2V README asks: the observations are the concentration snapshots (block
means), the geometry and the diffusivity D. k, p and u are used only for evaluation.
Units: snapshot c@t=k is taken as minute k (the CSV headers do not state a unit).

Run:  pixi run python src/make_c2v_voxel_mesh.py --stride 4
      pixi run python src/invert_permeability_c2v.py [--data data/C2V_brain/<...>_voxels_stride4.npz] [--taylor]
"""

import argparse
import logging
import pathlib
import time
from typing import Any, cast

from mpi4py import MPI
from petsc4py import PETSc

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import dolfinx_adjoint
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pyadjoint
import sympy.physics.units as units
import ufl
import ufl_units
from dolfinx_adjoint.blocks._vector import _vector
from ufl.core.expr import Expr
from ufl_units.backends.dolfinx import Quantity

from common import LU, minimize, reduced_functional

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--data",
    type=pathlib.Path,
    default=pathlib.Path("data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_voxels_stride4.npz"),
)
parser.add_argument("--t1", type=int, default=5, help="first snapshot (minute)")
parser.add_argument("--t2", type=int, default=30, help="second snapshot (minute)")
parser.add_argument("--n-steps", type=int, default=16, help="backward Euler steps over (t1, t2]")
parser.add_argument("--beta", type=float, default=1e-3, help="regularization weight (dimensionless)")
parser.add_argument("--maxiter", type=int, default=200, help="L-BFGS iterations (all are run)")
parser.add_argument("--taylor", action="store_true", help="run a Taylor test of the gradient first")
parser.add_argument("--output", default="results/permeability/c2v/run", help="prefix of the .png and .bp files")
parser.add_argument("--export", type=str, help="write a slice of the cell values and the metrics to this .npz")
args = parser.parse_args()

comm = MPI.COMM_WORLD
log = PETSc.Sys.Print  # prints on rank 0 only
units_log = logging.getLogger("ufl_units")  # ufl-units reports its scaling tables here
units_log.addHandler(logging.StreamHandler() if comm.rank == 0 else logging.NullHandler())

# ---------------------------------------------------------------------------------------------
# Physical constants and scales
# ---------------------------------------------------------------------------------------------
L_mm = 10.0  # length scale; the mesh coordinates are in units of L
named = {
    "L": (L_mm, units.mm),
    "tau": (float(args.t2 - args.t1), units.minute),  # t2 - t1
    "D": (2.4e-10, units.m**2 / units.s),  # the dataset's (constant) diffusivity
    "mu": (0.7e-3, units.Pa * units.s),  # CSF viscosity at 37 C
    "kappa_0": (1e-16, units.m**2),  # MR-AIV's low-permeability value (1e-10 mm^2): reference and start
    "U": (1.0, units.um / units.s),  # velocity scale (brain flows: ~0.1-3 um/s, MR-AIV)
}

# ---------------------------------------------------------------------------------------------
# Mesh and data: one hexahedron per voxel block, built on rank 0 and distributed by DOLFINx
# ---------------------------------------------------------------------------------------------
data = np.load(args.data)
blocks = data["blocks"]  # (M, 3) block index of each cell
if comm.rank == 0:
    corners = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]  # DOLFINx hexahedron order
    lattice = blocks.max(axis=0) + 2  # number of block corners per axis
    corner_ids = np.stack([np.ravel_multi_index(tuple((blocks + c).T), lattice) for c in corners], axis=1)
    used, cells = np.unique(corner_ids, return_inverse=True)
    points = (data["origin_mm"] + np.stack(np.unravel_index(used, lattice), axis=1) * data["block_mm"]) / L_mm
    cells = cells.reshape(-1, 8).astype(np.int64)
else:
    cells, points = np.empty((0, 8), dtype=np.int64), np.empty((0, 3))
coordinate_element = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
mesh = dolfinx.mesh.create_mesh(comm, cells=cells, x=points, e=coordinate_element)
tdim = mesh.topology.dim
mesh.topology.create_connectivity(tdim - 1, tdim)
boundary_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
q = {name: Quantity(mesh, value[0], value[1], name) for name, value in named.items()}
q["P"] = Quantity(mesh, q["mu"].factor * q["U"].factor * q["L"].factor / q["kappa_0"].factor, units.Pa, "P")
q["F"] = Quantity(mesh, q["U"].factor / q["L"].factor, 1 / units.s, "F")  # source density scale

K = dolfinx.fem.functionspace(mesh, ("DG", 0))  # voxel data
Z = dolfinx.fem.functionspace(mesh, ("DG", 0, (2,)))  # the control z = (m, f*)
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))  # c: Q_1
Vu = dolfinx.fem.functionspace(mesh, basix.ufl.element("RT", mesh.basix_cell(), 1))  # u*
Q = dolfinx.fem.functionspace(mesh, ("DG", 0))  # p*
num_cells = K.dofmap.index_map.size_local
input_cell = mesh.topology.original_cell_index  # the data row of each local cell
local_cells = len(input_cell)


def per_cell(f: dolfinx.fem.Function) -> np.ndarray:
    """The values of a DG_0 Function on this rank's owned cells, in cell order.

    Args:
        f: A scalar or vector DG_0 Function.

    Returns:
        Shape (owned cells,) or (owned cells, block size).
    """
    bs = f.function_space.dofmap.index_map_bs
    values = f.x.array.reshape(-1, bs)[f.function_space.dofmap.list[:num_cells, 0]]
    return values[:, 0] if bs == 1 else values


def cell_data(values: np.ndarray, name: str) -> dolfinx_adjoint.Function:
    """A DG_0 Function from one value per data cell.

    Args:
        values: One value per cell of the data file, in its order.
        name: Name of the Function.

    Returns:
        The Function on this rank's cells.
    """
    f = dolfinx_adjoint.Function(K, name=name)
    f.x.array[K.dofmap.list[:local_cells, 0]] = values[input_cell]
    f.x.scatter_forward()
    return f


def from_voxels(d: dolfinx.fem.Function) -> dolfinx_adjoint.Function:
    """A Q_1 field from voxel data: the L2 projection with lumped mass (as in invert_permeability.py).

    Args:
        d: The voxel data, in DG_0.

    Returns:
        The field in V (Q_1): at each vertex the volume-weighted mean of the voxels around it.
    """
    v = ufl.TestFunction(V)
    numerator = dolfinx.fem.assemble_vector(dolfinx.fem.form(d * v * ufl.dx))
    lumped_mass = dolfinx.fem.assemble_vector(dolfinx.fem.form(v * ufl.dx))
    for vector in (numerator, lumped_mass):
        vector.scatter_reverse(dolfinx.la.InsertMode.add)
    c = dolfinx_adjoint.Function(V)
    c.x.array[:] = numerator.array / lumped_mass.array
    c.x.scatter_forward()
    return c


snapshots = {k: cell_data(data["c"][k], f"d{k}") for k in range(args.t1, args.t2 + 1)}
d2 = snapshots[args.t2]
boundary_values = {k: from_voxels(d) for k, d in snapshots.items()}  # c on dOmega, at each snapshot
log(f"{comm.allreduce(num_cells, op=MPI.SUM)} cells ({float(data['block_mm'][0]):.2g} mm), "
    f"snapshots {args.t1} ... {args.t2} min")  # fmt: skip


def dimensionless(terms: dict[str, ufl.Form], reference: str, report: bool) -> ufl.Form:
    """Make one equation dimensionless with ufl-units (as in invert_permeability.py).

    Args:
        terms: The terms of the equation, with units, by name.
        reference: Name of the term whose scale the equation is divided by.
        report: If True, ufl-units prints each term's factor (the dimensionless numbers).

    Returns:
        The sum of the dimensionless terms.
    """
    mapping = {mesh.ufl_domain(): q["L"]}
    quantities = []
    for form in terms.values():
        quantities += [x for x in ufl_units.collect_quantities(form, mapping=mapping) if x not in quantities]
    quantities.sort(key=lambda x: x.count())
    units_log.setLevel(logging.INFO if report else logging.WARNING)
    scaled = ufl_units.normalize(ufl_units.factorize(terms, quantities, mapping=mapping), reference, quantities)
    return cast(ufl.Form, sum(scaled.values()))


# ---------------------------------------------------------------------------------------------
# Darcy flow with sources, mixed form on the blocked space RT_1 x DG_0: find (u*, p*) with
#     (mu / kappa) (u, w) - (p, div w) = 0,      -(div u, r) + (f, r) = 0      for all (w, r),
#     u . n = 0 on dOmega (a bc on the RT_1 space).
# kappa = kappa_0 exp(m), u = U u*, p = P p*, f = F f*, with P = mu U L / kappa_0 and F = U / L.
# The constant pressure is the null space of the matrix (and of its transpose: it is symmetric).
# The forms are compiled once, with z_darcy standing for the control; DarcyBlock writes the
# control's values into it before each solve.
# ---------------------------------------------------------------------------------------------
z_darcy = dolfinx.fem.Function(Z, name="z_darcy")
W = ufl.MixedFunctionSpace(Vu, Q)
(u_, p_), (w_, r_) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
log("\nDimensionless numbers (ufl-units), Darcy flow and transport:")
darcy_form = dimensionless({
    "resistance": ufl.inner(q["mu"] / (q["kappa_0"] * ufl.exp(z_darcy[0])) * q["U"] * u_, w_) * ufl.dx,
    "pressure": -q["P"] * p_ * ufl.div(w_) * ufl.dx,
}, "pressure", report=True) + dimensionless({
    "div u": -ufl.div(q["U"] * u_) * r_ * ufl.dx,
    "source": q["F"] * z_darcy[1] * r_ * ufl.dx,
}, "div u", report=True)  # fmt: skip
darcy_a, darcy_L = ufl.system(darcy_form)
darcy_L += ufl.inner(dolfinx.fem.Constant(mesh, np.zeros(3)), w_) * ufl.dx  # the (zero) block of u
u_darcy, p_darcy = dolfinx.fem.Function(Vu, name="u"), dolfinx.fem.Function(Q, name="p")
no_flux_dofs = dolfinx.fem.locate_dofs_topological(Vu, tdim - 1, boundary_facets)
darcy_problem = dolfinx.fem.petsc.LinearProblem(
    ufl.extract_blocks(darcy_a), ufl.extract_blocks(darcy_L), u=[u_darcy, p_darcy],
    bcs=[dolfinx.fem.dirichletbc(dolfinx.fem.Function(Vu), no_flux_dofs)], kind="mpi",
    petsc_options={**{k: v for k, v in LU.items() if k != "ksp_reuse_preconditioner"},
                   "mat_mumps_icntl_24": 1, "mat_mumps_icntl_25": 0},  # MUMPS: allow the null pivot
    petsc_options_prefix="darcy_",
)  # fmt: skip
one_p = dolfinx.fem.Function(Q)
one_p.x.array[:] = 1.0
null_vector = darcy_problem.A.createVecRight()
dolfinx.fem.petsc.assign([dolfinx.fem.Function(Vu), one_p], null_vector)
null_vector.normalize()
null_space = PETSc.NullSpace().create(vectors=[null_vector], comm=comm)
darcy_problem.A.setNullSpace(null_space)  # removes the constant from the solution
darcy_problem.A.setTransposeNullSpace(null_space)  # removes it from the right-hand side (the mean of f)

# Sensitivity of the residual R(u, p; z) to z, applied to the adjoint (lambda_u, lambda_p):
# -(dR/dz)^T lambda, assembled as a covector on Z
lambda_u, lambda_p = dolfinx.fem.Function(Vu), dolfinx.fem.Function(Q)
darcy_residual = ufl.replace(darcy_form, {u_: u_darcy, p_: p_darcy, w_: lambda_u, r_: lambda_p})
sensitivity_form = dolfinx.fem.form(-ufl.derivative(darcy_residual, z_darcy, ufl.TestFunction(Z)))


def darcy_solve(z: dolfinx.fem.Function) -> None:
    """Solve Darcy flow for the control z = (m, f*); the solution is left in u_darcy, p_darcy.

    Args:
        z: The control.
    """
    z_darcy.x.array[:] = z.x.array
    darcy_problem.solve()


def darcy_adjoint(z: dolfinx.fem.Function, dJdu: dolfinx.la.Vector) -> dolfinx.la.Vector:
    """dJ/dz through the Darcy solve, given dJ/du*.

    Solves A (lambda_u, lambda_p) = (dJ/du*, 0) (A is symmetric) with the forward factorization at
    z, with lambda_u = 0 on the bc dofs, then assembles -(dR/dz)^T lambda.

    Args:
        z: The control at which to differentiate.
        dJdu: dJ/du*, a covector on Vu (ghost-consistent).

    Returns:
        dJ/dz, a covector on Z, of the type dolfinx-adjoint passes between blocks.
    """
    darcy_solve(z)  # assembles and factorizes A at z, and sets u_darcy, p_darcy
    lambda_u.x.array[:] = dJdu.array
    lambda_u.x.array[no_flux_dofs] = 0.0
    lambda_p.x.array[:] = 0.0
    rhs, solution = darcy_problem.A.createVecLeft(), darcy_problem.A.createVecRight()
    dolfinx.fem.petsc.assign([lambda_u, lambda_p], rhs)
    darcy_problem.solver.solve(rhs, solution)
    dolfinx.fem.petsc.assign(solution, [lambda_u, lambda_p])
    lambda_u.x.scatter_forward()
    lambda_p.x.scatter_forward()
    sensitivity = _vector(Z.dofmap.index_map, Z.dofmap.index_map_bs, function_space=Z)
    sensitivity.array[:] = 0.0
    dolfinx.fem.assemble_vector(sensitivity.array, sensitivity_form)
    sensitivity.scatter_reverse(dolfinx.la.InsertMode.add)
    sensitivity.scatter_forward()
    return sensitivity


class DarcyBlock(pyadjoint.Block):
    """The Darcy solve z -> u* on the tape, with its hand-written adjoint (darcy_adjoint)."""

    def __init__(self, z: dolfinx_adjoint.Function) -> None:
        """Record z as the block's only dependency.

        Args:
            z: The control (m, f*).
        """
        super().__init__()
        self.add_dependency(z)

    def __str__(self) -> str:
        """Label in tape visualisations."""
        return "DarcyBlock"

    def recompute_component(self, inputs: list, block_variable: Any, idx: int, prepared: Any = None) -> Any:
        """Solve again at the current control (tape replay).

        Args:
            inputs: The saved dependencies, [z].
            block_variable: The output's block variable.
            idx: The output's index (0).
            prepared: Unused.

        Returns:
            The new u*.
        """
        darcy_solve(inputs[0])
        u = dolfinx_adjoint.Function(Vu)
        u.x.array[:] = u_darcy.x.array
        return u

    def evaluate_adj_component(
        self, inputs: list, adj_inputs: list, block_variable: Any, idx: int, prepared: Any = None
    ) -> Any:
        """dJ/dz from dJ/du* (adjoint sweep).

        Args:
            inputs: The saved dependencies, [z].
            adj_inputs: [dJ/du*], or [None] if J does not depend on u*.
            block_variable: The dependency's block variable.
            idx: The dependency's index (0).
            prepared: Unused.

        Returns:
            dJ/dz, or None.
        """
        if adj_inputs[0] is None:
            return None
        return darcy_adjoint(inputs[0], adj_inputs[0])


def darcy(z: dolfinx_adjoint.Function) -> dolfinx_adjoint.Function:
    """Darcy flow for the control z, recorded on the tape as a DarcyBlock.

    Args:
        z: The control (m, f*).

    Returns:
        The dimensionless velocity u* in RT_1.
    """
    with pyadjoint.stop_annotating():
        darcy_solve(z)
        u = dolfinx_adjoint.Function(Vu, name="u")
        u.x.array[:] = u_darcy.x.array
    if pyadjoint.annotate_tape():
        block = DarcyBlock(z)
        pyadjoint.get_working_tape().add_block(block)
        block.add_output(u.create_block_variable())
    return u


# ---------------------------------------------------------------------------------------------
# Transport, backward Euler (as invert_permeability.py), with boundary values linear in time
# between consecutive snapshots. One LU factorization serves all steps (common.LU).
# ---------------------------------------------------------------------------------------------


def simulate(u: Expr, report: bool = False) -> tuple[dolfinx_adjoint.Function, dolfinx_adjoint.LinearProblem]:
    """Solve the transport from t1 to t2 with the velocity U u*.

    Args:
        u: The dimensionless velocity u*.
        report: If True, print the dimensionless numbers of the equation.

    Returns:
        c(t2), and the LinearProblem of the time steps.
    """
    dt_min = (args.t2 - args.t1) / args.n_steps
    dt = Quantity(mesh, dt_min, units.minute, "dt")
    c_prev = dolfinx_adjoint.Function(V, name="c_prev")
    c = dolfinx_adjoint.Function(V, name="c")
    dolfinx_adjoint.assign(boundary_values[args.t1], c_prev)  # c(t1) from d1
    c_, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = dimensionless({
        "storage": (c_ - c_prev) / dt * v * ufl.dx,
        "diffusion": ufl.inner(q["D"] * ufl.grad(c_), ufl.grad(v)) * ufl.dx,
        "advection": ufl.div(c_ * q["U"] * u) * v * ufl.dx,
    }, "storage", report)  # fmt: skip
    a, rhs = ufl.system(F)

    # dolfinx-adjoint 0.4.1 copies a bc's value when the bc is created: a new bc for every step.
    def boundary_data(n: int) -> list[dolfinx.fem.DirichletBC]:
        """The bc c = data on dOmega at step n, linear in time between snapshots."""
        t = args.t1 + n * dt_min
        k = min(int(np.floor(t)), args.t2 - 1)
        theta = t - k
        g = (1 - theta) * boundary_values[k] + theta * boundary_values[k + 1]
        return [dolfinx_adjoint.dirichletbc(g, boundary_dofs, V=V)]

    problem = dolfinx_adjoint.LinearProblem(
        a, rhs, u=c, bcs=boundary_data(1), petsc_options=LU, adjoint_petsc_options=LU
    )
    for n in range(1, args.n_steps + 1):
        problem.bcs = boundary_data(n)
        problem.solve()
        dolfinx_adjoint.assign(c, c_prev)
    return c, problem


boundary_dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, boundary_facets)

# ---------------------------------------------------------------------------------------------
# Reduced functional, with the misfit at the cell centroids (one-point rule):
#   J(z) = 1/2 sum_cells |cell| (c(x_cell, t2) - d2_cell)^2 + 1/2 beta ||z||^2,   z = (m, f*)
# ---------------------------------------------------------------------------------------------
dx_centroid = ufl.dx(metadata={"quadrature_degree": 0})
z = dolfinx_adjoint.Function(Z, name="z")  # start: kappa = kappa_0, f = 0 (so u = 0)
u = darcy(z)
c, problem = simulate(u, report=True)
misfit = dolfinx_adjoint.assemble_scalar(0.5 * (c - d2) ** 2 * dx_centroid)
regularization = dolfinx_adjoint.assemble_scalar(0.5 * dolfinx.fem.Constant(mesh, args.beta) * ufl.inner(z, z) * ufl.dx)
J = misfit + regularization
Jhat = reduced_functional(J, z, problem)

if args.taylor:
    z0, dz = dolfinx_adjoint.Function(Z), dolfinx_adjoint.Function(Z)
    z0.interpolate(lambda x: np.vstack([0.5 * np.sin(3 * x[0]) * np.cos(2 * x[1]), np.cos(4 * x[0]) * x[2]]))
    dz.interpolate(lambda x: np.vstack([0.3 * np.cos(5 * x[1]) + 0.1 * x[0], 0.5 + 0.2 * np.sin(3 * x[2])]))
    rate = pyadjoint.taylor_test(Jhat, z0, dz)
    log(f"Taylor test: min convergence rate {rate:.3f} (expect 2)")

# ---------------------------------------------------------------------------------------------
# L-BFGS (moola) in the L2 inner product on Z times a scale s (as invert_permeability.py): s is
# chosen so that the first step changes m or f* by at most 1 in any cell.
# ---------------------------------------------------------------------------------------------
z_, y_ = ufl.TrialFunction(Z), ufl.TestFunction(Z)
volumes = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.inner(dolfinx.fem.Constant(mesh, (1.0, 1.0)), y_) * ufl.dx))
volumes = volumes.array[: 2 * num_cells]
v0 = Jhat.derivative().x.array[: 2 * num_cells] / volumes  # M^-1 dJ(0)
s = comm.allreduce(np.abs(v0).max(), op=MPI.MAX) ** 2 / comm.allreduce(np.sum(volumes * v0**2), op=MPI.SUM)
R_matrix = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(s * ufl.inner(z_, y_) * ufl.dx))
R_matrix.assemble()
R_solver = PETSc.KSP().create(comm)
R_solver.setOperators(R_matrix)
R_solver.setType("preonly")
R_solver.getPC().setType("jacobi")

log(f"\nJ(z=0) = {float(J):.4e}  (misfit {float(misfit):.4e})")
t_start = time.perf_counter()
z_opt, n_iterations = minimize(Jhat, Z, R_matrix, R_solver, args.maxiter)
t_opt = time.perf_counter() - t_start

# ---------------------------------------------------------------------------------------------
# Results against the ground truth (block means of the dataset's k and u)
# ---------------------------------------------------------------------------------------------
with pyadjoint.stop_annotating():

    def integral(expr: Expr, measure: ufl.Measure = ufl.dx) -> float:
        """The integral of expr over the brain (in units of L^3), summed over all ranks.

        Args:
            expr: The integrand.
            measure: The measure.

        Returns:
            The integral.
        """
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * measure)), op=MPI.SUM)

    def voxel_norm(f: Expr) -> float:
        """sqrt(sum_cells |cell| f(x_cell)^2), the norm of the misfit.

        Args:
            f: The field.

        Returns:
            The norm.
        """
        return np.sqrt(integral(f**2, dx_centroid))

    log(f"\nmoola L-BFGS: {n_iterations} iterations, {t_opt:.1f} s")
    J_opt = float(Jhat(z_opt))
    c_opt = c.block_variable.saved_output.copy()
    u_opt = u.block_variable.saved_output.copy()
    misfit_relative = voxel_norm(c_opt - d2) / voxel_norm(d2)

    # Reference misfits: u = 0, and the true velocity. The true velocity (block means, DG_0) is
    # projected onto divergence-free RT_1 fields: find (u, p) in RT_1 x DG_0 with
    #     (u, w) - (p, div w) = (u_true, w),   (div u, r) = 0,
    # with the normal flux on the surface left free (the truth has flow through the surface,
    # which our closed model does not).
    U_m_per_s = q["U"].factor
    K_vector = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    u_true = dolfinx.fem.Function(K_vector, name="u_true_um_per_s")
    u_true.x.array.reshape(-1, 3)[K_vector.dofmap.list[:local_cells, 0]] = data["u"][input_cell] * 1e6
    u_true.x.scatter_forward()
    u_true_rt, p_projection = dolfinx_adjoint.Function(Vu), dolfinx.fem.Function(Q)
    projection_form = (ufl.inner(u_, w_) - p_ * ufl.div(w_) - ufl.div(u_) * r_
                       - ufl.inner(u_true / (U_m_per_s * 1e6), w_)) * ufl.dx  # fmt: skip
    projection_a, projection_L = ufl.system(projection_form)
    projection_L += dolfinx.fem.Constant(mesh, 0.0) * r_ * ufl.dx  # the (zero) block of p
    dolfinx.fem.petsc.LinearProblem(
        ufl.extract_blocks(projection_a), ufl.extract_blocks(projection_L), u=[u_true_rt, p_projection],
        kind="mpi", petsc_options={k: v for k, v in LU.items() if k != "ksp_reuse_preconditioner"},
        petsc_options_prefix="projection_",
    ).solve()  # fmt: skip
    c_zero, _ = simulate(dolfinx.fem.Constant(mesh, np.zeros(3)))
    c_true, _ = simulate(u_true_rt)
    misfit_zero = voxel_norm(c_zero - d2) / voxel_norm(d2)
    misfit_true = voxel_norm(c_true - d2) / voxel_norm(d2)
    log(f"J(z_opt) = {J_opt:.4e}")
    log(f"misfit |c - d2| / |d2|: recovered {misfit_relative:.3e},  u = 0: {misfit_zero:.3e},  "
        f"true u: {misfit_true:.3e}  (target for beta: the true u's)")  # fmt: skip

    # Velocity, permeability and sources, cell by cell (all cells have the same volume)
    def cells_of(expr: Expr, space: dolfinx.fem.FunctionSpace, name: str) -> dolfinx.fem.Function:
        """expr at the cell centroids.

        Args:
            expr: The field.
            space: K or K_vector.
            name: Name of the result.

        Returns:
            The cell values.
        """
        g = dolfinx.fem.Function(space, name=name)
        g.interpolate(dolfinx.fem.Expression(expr, space.element.interpolation_points))
        return g

    u_opt_cells = cells_of(u_opt * U_m_per_s * 1e6, K_vector, "u_opt_um_per_s")
    a_opt, a_true = per_cell(u_opt_cells), per_cell(u_true)
    speed_opt, speed_true = np.linalg.norm(a_opt, axis=1), np.linalg.norm(a_true, axis=1)
    total = lambda x: comm.allreduce(float(np.sum(x)), op=MPI.SUM)  # noqa: E731
    n_total = total(np.ones(num_cells))
    velocity_error = np.sqrt(total(np.sum((a_opt - a_true) ** 2, axis=1)) / total(speed_true**2))
    cosine = total(np.sum(a_opt * a_true, axis=1) / np.maximum(speed_opt * speed_true, 1e-30)) / n_total
    log(f"velocity error ||u - u_true|| / ||u_true|| = {velocity_error:.3f}, mean cosine {cosine:.3f}")
    log(f"mean speed: true {total(speed_true) / n_total:.3f} um/s, recovered {total(speed_opt) / n_total:.3f} um/s")
    z_cells = per_cell(z_opt)
    log_k_opt = z_cells[:, 0] + np.log(named["kappa_0"][0])
    log_k_true = data["log_k"][input_cell[:num_cells]]
    means = [total(x) / n_total for x in (log_k_opt, log_k_true)]
    covariance = total((log_k_opt - means[0]) * (log_k_true - means[1]))
    correlation = covariance / np.sqrt(total((log_k_opt - means[0]) ** 2) * total((log_k_true - means[1]) ** 2))
    log(f"log kappa: correlation with the truth {correlation:.3f} (the size of kappa is not determined); "
        f"geometric mean recovered {np.exp(means[0]):.2e} m^2, true {np.exp(means[1]):.2e} m^2")  # fmt: skip
    f_cells = z_cells[:, 1] * q["F"].factor
    centroids = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(num_cells, dtype=np.int32)) * L_mm
    for name, pick in [("largest source", np.argmax), ("largest sink", np.argmin)]:
        i = pick(f_cells)
        values = comm.gather((f_cells[i], centroids[i]), root=0)
        if comm.rank == 0:
            value, where = (max if pick is np.argmax else min)(values, key=lambda x: x[0])
            log(f"{name}: f = {value:.2e} 1/s at ({where[0]:.1f}, {where[1]:.1f}, {where[2]:.1f}) mm")
    log("  (C2V truth: inlet near (2.4, 7.7, 6.9) mm at 70 kPa, outlet near (12.8, 7.6, 3.6) mm at 0 Pa)")

    # ParaView: cell values
    m_opt = cells_of(z_opt[0] / np.log(10.0) + np.log10(named["kappa_0"][0]), K, "log10_kappa_opt")
    log_k_true_f = cell_data(data["log_k"] / np.log(10.0), "log10_kappa_true")
    f_opt = cells_of(z_opt[1] * q["F"].factor, K, "f_opt_per_s")
    c_opt_cells = cells_of(c_opt, K, "c_opt")
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for path, group in [
        (f"{args.output}_cells.bp", [m_opt, log_k_true_f, f_opt, c_opt_cells, d2, snapshots[args.t1]]),
        (f"{args.output}_velocity.bp", [u_opt_cells, u_true]),
    ]:
        with dolfinx.io.VTXWriter(comm, path, group, engine="BP4") as vtx:
            vtx.write(0.0)
        log(f"wrote {path}")

    # A horizontal slice through the middle (blocks with the median z index), gathered on rank 0
    my_blocks = blocks[input_cell[:num_cells]]
    fields = {
        "d1": per_cell(snapshots[args.t1]), "d2": per_cell(d2), "c_opt": per_cell(c_opt_cells),
        "log10_kappa_true": per_cell(log_k_true_f), "log10_kappa_opt": per_cell(m_opt),
        "speed_true": speed_true, "speed_opt": speed_opt, "f_opt": per_cell(f_opt),
    }  # fmt: skip
    gathered = comm.gather((my_blocks, fields), root=0)

if comm.rank == 0:
    all_blocks = np.concatenate([b for b, _ in gathered])
    k_mid = int(np.median(blocks[:, 2]))
    in_slice = all_blocks[:, 2] == k_mid
    shape = tuple(blocks.max(axis=0)[:2] + 1)
    images = {}
    for key in fields:
        values = np.concatenate([f[key] for _, f in gathered])
        image = np.full(shape, np.nan)
        image[all_blocks[in_slice, 0], all_blocks[in_slice, 1]] = values[in_slice]
        images[key] = image.T  # rows y, columns x
    panels = [("d1", "d1 (t1)", "magma", None), ("d2", "d2 (t2)", "magma", None),
              ("c_opt", "c(t2) recovered", "magma", None), ("f_opt", "source f (1/s)", "RdBu_r", "sym"),
              ("log10_kappa_true", "log10 kappa true (m^2)", "viridis", "k"),
              ("log10_kappa_opt", "log10 kappa recovered", "viridis", "k"),
              ("speed_true", "|u| true (um/s)", "Blues", "log"),
              ("speed_opt", "|u| recovered (um/s)", "Blues", "log")]  # fmt: skip
    k_range = (np.nanmin(images["log10_kappa_true"]), np.nanmax(images["log10_kappa_true"]))
    fig, axes = plt.subplots(2, 4, figsize=(18, 6.5), constrained_layout=True)
    for ax, (key, title, cmap, scale) in zip(axes.flat, panels):
        image = images[key]
        kwargs: dict[str, Any] = {"cmap": cmap, "origin": "lower"}
        if scale == "sym":
            top = np.nanmax(np.abs(image)) or 1.0
            kwargs.update(vmin=-top, vmax=top)
        elif scale == "k":
            kwargs.update(vmin=min(k_range[0], np.nanmin(image)), vmax=max(k_range[1], np.nanmax(image)))
        elif scale == "log":
            kwargs["norm"] = matplotlib.colors.LogNorm(vmin=1e-2, vmax=1e2)
        shown = ax.imshow(np.ma.masked_invalid(image if scale != "log" else np.maximum(image, 1e-2)), **kwargs)
        fig.colorbar(shown, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(f"{args.output}.png", dpi=110)
    print(f"wrote {args.output}.png")
    if args.export:
        np.savez(
            args.export, beta=args.beta, t1=args.t1, t2=args.t2, n_steps=args.n_steps, iterations=n_iterations,
            time=t_opt, J_opt=J_opt, misfit_relative=misfit_relative, misfit_zero=misfit_zero,
            misfit_true=misfit_true, velocity_error=velocity_error, cosine=cosine, correlation_log_k=correlation,
            **{f"slice_{key}": image for key, image in images.items()},
        )  # fmt: skip
        print(f"wrote {args.export}")
