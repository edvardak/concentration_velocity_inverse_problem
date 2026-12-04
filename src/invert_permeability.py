"""Permeability and fluid sources from two tracer images, with Darcy flow in a closed domain: synthetic 2D.

The C2V_brain data were made with Darcy flow (Toscano et al. 2026, Sci. Adv. 12:eaeb0404, eqs. 1-3,
"MR-AIV"; the CSV holds k and p): the velocity is u = -(kappa / mu) grad p. We treat the brain as
closed: no flow through its surface, u . n = 0, so the flow is driven by sources and sinks inside,
an unknown source density f. This script is the 2D test of that model (invert_permeability_c2v.py
applies it to the brain). Given two tracer images d1 = c(t1), d2 = c(t2) (voxel values, one per
cell), find m = log(kappa / kappa_0) and f (both DG_0) that solve

    min_{m, f}  1/2 sum_cells |cell| (c(x_cell, t2) - d2_cell)^2  +  1/2 beta_m ||m||^2
                                                                  +  1/2 beta_f (||f*||^2 + |f*|^2_H1)

where f* = f / F is f in units of F = U / L, and c solves, for the Darcy velocity u,

    Darcy (MR-AIV eqs. 2, 3, with sources)   (mu / kappa) u + grad p = 0,   div u = f   in Omega
                                             u . n = 0                                 on dOmega
    transport (MR-AIV eq. 1)                 dc/dt - div(D* grad c) + div(c u) = 0      in Omega x (t1, t2]
                                             c = c(t), linear in time between images    on dOmega
                                             c(t1) from d1                              in Omega

The choices:
  * Darcy in mixed form, u in RT_1 and p in DG_0 (as dolfinx's mixed Poisson demo), on a
    ufl.MixedFunctionSpace (separate spaces), so u . n = 0 is a bc on the RT_1 space itself.
    div u = f holds exactly in every cell (f in DG_0).
  * With u . n = 0 everywhere the pressure is only determined up to a constant: that null space
    is given to PETSc, and MUMPS solves the singular system. Only the part of f with zero mean
    drives a flow; the solver removes the mean.
  * dolfinx-adjoint 0.4.1 cannot differentiate a blocked problem with respect to a control
    (ufl.adjoint swaps only one of the three arguments). So the Darcy solve is its own pyadjoint
    Block with a hand-written adjoint (DarcyBlock; a class because pyadjoint's Block interface needs
    one). The system is symmetric: the adjoint solve reuses the forward LU factorization.
  * The control is m = log(kappa / kappa_0), not kappa: kappa stays positive, 1/kappa appears in
    the form, and permeability varies over orders of magnitude. u does not change under
    kappa -> a kappa, p -> p / a, so the data fix only the shape of kappa; the L2 term on m fixes
    its size (kappa_0), and pulls kappa towards kappa_0 where the data say nothing.
  * f gets an H1 term (--f-norm H1, the default): with L2 alone, a small beta made f noise at the cell
    scale (experiments_ran.md, 15). f is DG_0, so its gradient lives in the jumps between cells: the
    discrete H1 seminorm is sum_F 1/h_F int_F [f*]^2 ds, with h_F the side of the cells.
    The L2 term stays: the mean of f has no effect on u, and the Riesz map must be positive definite.
  * m and f have separate weights beta_m and beta_f: with one beta, the f term either made f noise
    (L2) or made it too weak, and kappa then made up for it with thin false channels (H1).
  * The data are voxel values: DG_0 on the cells, each cell a voxel. The misfit compares them with c
    at the cell centroids, weighted by the cell volume (one-point centroid rule): the Euclidean norm
    of the voxel residuals (independent noise per voxel), scaled to approximate the L2 norm.
  * All equations are written with units and made dimensionless with ufl-units, which checks the
    units of every term and prints the dimensionless numbers. The mesh is in units of L, so the
    misfit and beta do not depend on the choice of units.

Units in: mm, h, Pa, m^2 (sympy converts). Velocities are reported in mm/h and um/min.

Run:  pixi run python src/invert_permeability.py [--cells 48] [--beta 1e-3] [--taylor] ...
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
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pyadjoint
import scifem
import sympy.physics.units as units
import ufl
import ufl_units
from dolfinx_adjoint.blocks._vector import _vector
from ufl.core.expr import Expr
from ufl_units.backends.dolfinx import Quantity

from common import LU, minimize, owned, reduced_functional

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--n-steps", type=int, default=16, help="backward Euler steps over (t1, t2]")
parser.add_argument("--n-steps-data", type=int, default=72, help="steps used to generate the synthetic data")
parser.add_argument("--beta", type=float, default=1e-3, help="regularization weight (dimensionless)")
parser.add_argument("--beta-m", type=float, help="weight of the term on m (default: --beta)")
parser.add_argument("--beta-f", type=float, help="weight of the term on f (default: --beta)")
parser.add_argument("--noise", type=float, default=0.01, help="Gaussian noise per voxel, relative to max d2")
parser.add_argument("--seed", type=int, default=0, help="seed of the noise")
parser.add_argument("--maxiter", type=int, default=200, help="L-BFGS iterations (all are run)")
parser.add_argument("--cells", type=int, default=48, help="mesh cells (voxels) per side")
parser.add_argument("--cells-data", type=int, default=192, help="mesh cells per side for the synthetic data")
parser.add_argument("--f-norm", choices=["L2", "H1"], default="H1",
                    help="regularization of f: L2, or L2 plus the H1 seminorm (jumps between cells)")  # fmt: skip
parser.add_argument("--taylor", action="store_true", help="run a Taylor test of the gradient first")
parser.add_argument("--output", default="results/permeability/run", help="prefix of the .png and the .bp files")
parser.add_argument("--export", type=str, help="write the cell values and the metrics to this .npz")
args = parser.parse_args()
beta_m = args.beta if args.beta_m is None else args.beta_m
beta_f = args.beta if args.beta_f is None else args.beta_f

comm = MPI.COMM_WORLD
log = PETSc.Sys.Print  # prints on rank 0 only
units_log = logging.getLogger("ufl_units")  # ufl-units reports its scaling tables here
units_log.addHandler(logging.StreamHandler() if comm.rank == 0 else logging.NullHandler())

# ---------------------------------------------------------------------------------------------
# Physical setting (the 2D test case of invert_velocity.py, with Darcy flow in a closed square)
# ---------------------------------------------------------------------------------------------
L = (40.0, units.mm)  # side of the square domain
tau = (18.0, units.hour)  # t2 - t1
# D* per region, as in invert_velocity.py: "gray matter" band of width cortex_width (tag 1) around
# "white matter" (tag 2). D* = D_ref * D_rel(x), with D_rel a simple function (one dof per region).
D_ref = (0.4, units.mm**2 / units.hour)
D_rel = {1: 0.000130 / 0.001049 * 0.00092582074369026 * 3600 / D_ref[0],
         2: 0.000130 / 0.001049 * 0.000867643624860488 * 3600 / D_ref[0]}  # fmt: skip
cortex_width = 8.0 / L[0]  # in units of L
mu = (0.7e-3, units.Pa * units.s)  # CSF viscosity at 37 C
kappa_0 = (5e-16, units.m**2)  # background permeability: the reference and the initial guess
U = (1.0, units.mm / units.hour)  # velocity scale (~17 um/min)
source_flux = 1.5  # mm^2/h: what the true source puts in (and the sink takes out)
mm_per_h_to_um_per_min = 1000.0 / 60.0


Setup = dict[str, Any]  # what setup() returns: one mesh with its spaces, D_rel and quantities


def setup(cells: int) -> Setup:
    """Make the mesh, the function spaces, D_rel and the quantities for one grid.

    The mesh is the unit square (coordinates in units of L), with cells x cells quadrilaterals,
    one per voxel. ufl-units quantities are constants on a mesh, so each mesh has its own.

    Args:
        cells: Number of cells (voxels) per side.

    Returns:
        A dict with "mesh"; "V" (Q_1, for c); "K" (DG_0, for the voxel data); "Z" (DG_0^2, for the
        control z = (m, f*)); "Vu" (RT_1, for u*) and "Q" (DG_0, for p*); "D" (D_rel as a simple
        function); "boundary_dofs" (of V on dOmega); "no_flux_dofs" (of Vu on dOmega); "q" (the
        ufl-units quantities L, tau, D_ref, mu, kappa_0, U, P and F, by name).
    """
    mesh = dolfinx.mesh.create_rectangle(comm, [[0.0, 0.0], [1.0, 1.0]], [cells, cells],
                                         dolfinx.mesh.CellType.quadrilateral)  # fmt: skip
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(num_cells, dtype=np.int32))
    wall = np.minimum.reduce([midpoints[:, 0], 1 - midpoints[:, 0], midpoints[:, 1], 1 - midpoints[:, 1]])
    regions = dolfinx.mesh.meshtags(
        mesh, tdim, np.arange(num_cells, dtype=np.int32), np.where(wall < cortex_width, 1, 2)
    )
    D = dolfinx_adjoint.Function(scifem.create_space_of_simple_functions(mesh, regions, list(D_rel)), name="D_rel")
    D.x.array[:] = list(D_rel.values())
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))  # c: Q_1
    Vu = dolfinx.fem.functionspace(mesh, basix.ufl.element("RT", mesh.basix_cell(), 1))
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    named = [("L", L), ("tau", tau), ("D_ref", D_ref), ("mu", mu), ("kappa_0", kappa_0), ("U", U)]
    q = {name: Quantity(mesh, value[0], value[1], name) for name, value in named}
    # Pressure and source scales, P = mu U L / kappa_0 and F = U / L (factors are SI)
    q["P"] = Quantity(mesh, q["mu"].factor * q["U"].factor * q["L"].factor / q["kappa_0"].factor, units.Pa, "P")
    q["F"] = Quantity(mesh, q["U"].factor / q["L"].factor, 1 / units.s, "F")
    return {
        "mesh": mesh,
        "V": V,
        "K": dolfinx.fem.functionspace(mesh, ("DG", 0)),
        "Z": dolfinx.fem.functionspace(mesh, ("DG", 0, (2,))),
        "Vu": Vu,
        "Q": dolfinx.fem.functionspace(mesh, ("DG", 0)),
        "D": D,
        "boundary_dofs": dolfinx.fem.locate_dofs_topological(V, tdim - 1, boundary_facets),
        "no_flux_dofs": dolfinx.fem.locate_dofs_topological(Vu, tdim - 1, boundary_facets),
        "q": q,
    }


def dimensionless(terms: dict[str, ufl.Form], reference: str, S: Setup, report: bool) -> ufl.Form:
    """Make one equation dimensionless with ufl-units.

    ufl-units checks that all terms have the same units (it raises InconsistentDimensions if not)
    and divides each term by the scale of the reference term. The mesh coordinates are in units of L.

    Args:
        terms: The terms of the equation, with units, by name.
        reference: Name of the term whose scale the equation is divided by.
        S: The grid, from setup().
        report: If True, ufl-units prints each term's factor (the dimensionless numbers).

    Returns:
        The sum of the dimensionless terms.
    """
    mapping = {S["mesh"].ufl_domain(): S["q"]["L"]}
    quantities = []
    for form in terms.values():
        quantities += [q for q in ufl_units.collect_quantities(form, mapping=mapping) if q not in quantities]
    quantities.sort(key=lambda q: q.count())
    units_log.setLevel(logging.INFO if report else logging.WARNING)
    scaled = ufl_units.normalize(ufl_units.factorize(terms, quantities, mapping=mapping), reference, quantities)
    return cast(ufl.Form, sum(scaled.values()))


# ---------------------------------------------------------------------------------------------
# Darcy flow with sources (MR-AIV eqs. 2, 3), mixed form on the blocked space RT_1 x DG_0:
# find (u*, p*) with
#     (mu / kappa) (u, w) - (p, div w) = 0,      -(div u, r) + (f, r) = 0      for all (w, r),
#     u . n = 0 on dOmega (a bc on the RT_1 space).
# kappa = kappa_0 exp(m), u = U u*, p = P p*, f = F f*. The constant pressure is the null space
# of the matrix (and of its transpose: it is symmetric). The forms are compiled once per grid,
# with a placeholder for the control z = (m, f*), into which each solve writes the control.
# ---------------------------------------------------------------------------------------------
Darcy = dict[str, Any]  # what darcy_solver() returns


def darcy_solver(S: Setup, report: bool = False) -> Darcy:
    """Set up Darcy flow on one grid: the compiled forms, the solver with the null space, and the adjoint.

    Args:
        S: The grid, from setup().
        report: If True, print the dimensionless numbers of the equations.

    Returns:
        A dict with "solve" (z -> None; the solution is left in "u" and "p"), "adjoint"
        ((z, dJ/du*) -> dJ/dz), "u" (u* in RT_1) and "p" (p* in DG_0).
    """
    q, mesh, Vu, Q, Z = S["q"], S["mesh"], S["Vu"], S["Q"], S["Z"]
    z_placeholder = dolfinx.fem.Function(Z)
    W = ufl.MixedFunctionSpace(Vu, Q)
    (u_, p_), (w_, r_) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    form = dimensionless({
        "resistance": ufl.inner(q["mu"] / (q["kappa_0"] * ufl.exp(z_placeholder[0])) * q["U"] * u_, w_) * ufl.dx,
        "pressure": -q["P"] * p_ * ufl.div(w_) * ufl.dx,
    }, "pressure", S, report) + dimensionless({
        "div u": -ufl.div(q["U"] * u_) * r_ * ufl.dx,
        "source": q["F"] * z_placeholder[1] * r_ * ufl.dx,
    }, "div u", S, report)  # fmt: skip
    a, rhs = ufl.system(form)
    rhs += ufl.inner(dolfinx.fem.Constant(mesh, np.zeros(mesh.geometry.dim)), w_) * ufl.dx  # the (zero) block of u
    u, p = dolfinx.fem.Function(Vu, name="u"), dolfinx.fem.Function(Q, name="p")
    problem = dolfinx.fem.petsc.LinearProblem(
        ufl.extract_blocks(a), ufl.extract_blocks(rhs), u=[u, p],
        bcs=[dolfinx.fem.dirichletbc(dolfinx.fem.Function(Vu), S["no_flux_dofs"])], kind="mpi",
        petsc_options={**{k: v for k, v in LU.items() if k != "ksp_reuse_preconditioner"},
                       "mat_mumps_icntl_24": 1, "mat_mumps_icntl_25": 0},  # MUMPS: allow the null pivot
        petsc_options_prefix=f"darcy_{id(S)}_",
    )  # fmt: skip
    one = dolfinx.fem.Function(Q)
    one.x.array[:] = 1.0
    null_vector = problem.A.createVecRight()
    dolfinx.fem.petsc.assign([dolfinx.fem.Function(Vu), one], null_vector)
    null_vector.normalize()
    null_space = PETSc.NullSpace().create(vectors=[null_vector], comm=comm)
    problem.A.setNullSpace(null_space)  # removes the constant from the solution
    problem.A.setTransposeNullSpace(null_space)  # removes it from the right-hand side (the mean of f)

    # -(dR/dz)^T lambda: the residual R with the adjoint (lambda_u, lambda_p) as test functions
    lambda_u, lambda_p = dolfinx.fem.Function(Vu), dolfinx.fem.Function(Q)
    residual = ufl.replace(form, {u_: u, p_: p, w_: lambda_u, r_: lambda_p})
    sensitivity_form = dolfinx.fem.form(-ufl.derivative(residual, z_placeholder, ufl.TestFunction(Z)))

    def solve(z: dolfinx.fem.Function) -> None:
        """Solve for the control z = (m, f*); the solution is left in u, p.

        Args:
            z: The control.
        """
        z_placeholder.x.array[:] = z.x.array
        problem.solve()

    def adjoint(z: dolfinx.fem.Function, dJdu: dolfinx.la.Vector) -> dolfinx.la.Vector:
        """dJ/dz through the Darcy solve, given dJ/du*.

        Solves A (lambda_u, lambda_p) = (dJ/du*, 0) with the forward factorization at z (A is
        symmetric; lambda_u = 0 on the bc dofs), then assembles -(dR/dz)^T lambda.

        Args:
            z: The control at which to differentiate.
            dJdu: dJ/du*, a covector on Vu (ghost-consistent).

        Returns:
            dJ/dz, a covector on Z, of the type dolfinx-adjoint passes between blocks.
        """
        solve(z)  # assembles and factorizes A at z, and sets u, p
        lambda_u.x.array[:] = dJdu.array
        lambda_u.x.array[S["no_flux_dofs"]] = 0.0
        lambda_p.x.array[:] = 0.0
        b, x = problem.A.createVecLeft(), problem.A.createVecRight()
        dolfinx.fem.petsc.assign([lambda_u, lambda_p], b)
        problem.solver.solve(b, x)
        dolfinx.fem.petsc.assign(x, [lambda_u, lambda_p])
        lambda_u.x.scatter_forward()
        lambda_p.x.scatter_forward()
        sensitivity = _vector(Z.dofmap.index_map, Z.dofmap.index_map_bs, function_space=Z)
        sensitivity.array[:] = 0.0
        dolfinx.fem.assemble_vector(sensitivity.array, sensitivity_form)
        sensitivity.scatter_reverse(dolfinx.la.InsertMode.add)
        sensitivity.scatter_forward()
        return sensitivity

    return {"solve": solve, "adjoint": adjoint, "u": u, "p": p}


class DarcyBlock(pyadjoint.Block):
    """The Darcy solve z -> u* on the tape, with its hand-written adjoint."""

    def __init__(self, z: dolfinx_adjoint.Function, darcy: Darcy) -> None:
        """Record z as the block's only dependency.

        Args:
            z: The control (m, f*).
            darcy: The solver, from darcy_solver().
        """
        super().__init__()
        self.add_dependency(z)
        self.darcy = darcy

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
        self.darcy["solve"](inputs[0])
        u = dolfinx_adjoint.Function(self.darcy["u"].function_space)
        u.x.array[:] = self.darcy["u"].x.array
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
        return self.darcy["adjoint"](inputs[0], adj_inputs[0])


def darcy(z: dolfinx_adjoint.Function, solver: Darcy) -> dolfinx_adjoint.Function:
    """Darcy flow for the control z, recorded on the tape as a DarcyBlock.

    Args:
        z: The control (m, f*).
        solver: The solver, from darcy_solver().

    Returns:
        The dimensionless velocity u* in RT_1.
    """
    with pyadjoint.stop_annotating():
        solver["solve"](z)
        u = dolfinx_adjoint.Function(solver["u"].function_space, name="u")
        u.x.array[:] = solver["u"].x.array
    if pyadjoint.annotate_tape():
        block = DarcyBlock(z, solver)
        pyadjoint.get_working_tape().add_block(block)
        block.add_output(u.create_block_variable())
    return u


# ---------------------------------------------------------------------------------------------
# Transport (MR-AIV eq. 1, as eq. 1 of Vinje et al.), backward Euler with boundary data linear in time:
#   (c^n - c^{n-1}) / dt - div(D* grad c^n) + div(c^n U u*) = 0,      c^n = g^n on dOmega
#   g^n = (1 - n/N) c_start + (n/N) c_end
# Divided by the storage term's scale, the factors are D_ref dt / L^2 and U dt / L.
# A(z) does not depend on n: one LU factorization serves all N steps (common.LU).
# ---------------------------------------------------------------------------------------------


def simulate(
    u: Expr,
    c_start: dolfinx_adjoint.Function,
    c_end: dolfinx_adjoint.Function,
    n_steps: int,
    S: Setup,
    report: bool = False,
) -> tuple[dolfinx_adjoint.Function, dolfinx_adjoint.LinearProblem]:
    """Solve the transport from t1 to t2 with the velocity U u*.

    Args:
        u: The dimensionless velocity u*, from darcy().
        c_start: c(t1) in V, also the boundary value at t1.
        c_end: The boundary value at t2, in V (only its boundary values are used).
        n_steps: Number of backward Euler steps over (t1, t2].
        S: The grid, from setup().
        report: If True, print the dimensionless numbers of the equation.

    Returns:
        c(t2), and the LinearProblem of the time steps (which owns the solvers and their LU factors).
    """
    q, V = S["q"], S["V"]
    dt = Quantity(S["mesh"], tau[0] / n_steps, tau[1], "dt")
    c_prev = dolfinx_adjoint.Function(V, name="c_prev")
    c = dolfinx_adjoint.Function(V, name="c")
    dolfinx_adjoint.assign(c_start, c_prev)

    c_, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = dimensionless({
        "storage": (c_ - c_prev) / dt * v * ufl.dx,
        "diffusion": ufl.inner(q["D_ref"] * S["D"] * ufl.grad(c_), ufl.grad(v)) * ufl.dx,
        "advection": ufl.div(c_ * q["U"] * u) * v * ufl.dx,
    }, "storage", S, report)  # fmt: skip
    a, rhs = ufl.system(F)

    # dolfinx-adjoint 0.4.1 copies a bc's value when the bc is created: a new bc for every step.
    def boundary_data(n: int) -> list[dolfinx.fem.DirichletBC]:
        """The bc c = g^n on dOmega, at step n."""
        theta = n / n_steps
        return [dolfinx_adjoint.dirichletbc((1 - theta) * c_start + theta * c_end, S["boundary_dofs"], V=V)]

    problem = dolfinx_adjoint.LinearProblem(
        a, rhs, u=c, bcs=boundary_data(1), petsc_options=LU, adjoint_petsc_options=LU
    )
    for n in range(1, n_steps + 1):
        problem.bcs = boundary_data(n)
        problem.solve()
        dolfinx_adjoint.assign(c, c_prev)
    return c, problem


# ---------------------------------------------------------------------------------------------
# Synthetic truth (in units of L):
#   kappa: background kappa_0 with a thin, curved channel of high permeability (x 30, 1.6 mm
#     wide, like a perivascular space), a high-permeability island (x 10) and a low-permeability
#     island (x 1/30), with sharp edges (0.2 mm), sampled at the cell centroids (DG_0);
#   f: a source at the left end of the channel and a sink at its right end (Gaussians of width
#     1.6 mm), each moving source_flux;
#   the tracer at t1: tracer from the CSF along the boundary plus a blob that lies on the channel.
# ---------------------------------------------------------------------------------------------


def inside(distance: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """1 inside (distance < 0), 0 outside, with a sharp edge (0.005 L = 0.2 mm)."""
    return 0.5 * (1 - np.tanh(distance / 0.005))


def centerline(x0: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The channel's centre line y(x), for x in [0.1, 0.85]."""
    return 0.55 + 0.15 * np.sin(2 * np.pi * x0)


def true_control(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The true control z = (m, f*): m = log(kappa / kappa_0) and f* = f / F.

    Args:
        x: Points, shape (3, n), in units of L.

    Returns:
        z at the points, shape (2, n).
    """
    channel = inside(np.abs(x[1] - centerline(x[0])) - 0.02) * inside(np.abs(x[0] - 0.475) - 0.375)
    island_high = inside(np.hypot(x[0] - 0.3, x[1] - 0.25) - 0.1)
    island_low = inside(np.hypot(x[0] - 0.7, x[1] - 0.3) - 0.1)
    m = np.log(30.0) * channel + np.log(10.0) * island_high - np.log(30.0) * island_low
    width = 0.04
    peak = source_flux / (2 * np.pi * (width * L[0]) ** 2) / (U[0] / L[0])  # f* of the Gaussian's peak

    def gaussian(x0: float, y0: float) -> npt.NDArray[np.float64]:
        return np.exp(-((x[0] - x0) ** 2 + (x[1] - y0) ** 2) / (2 * width**2))

    f = peak * (gaussian(0.1, centerline(0.1)) - gaussian(0.85, centerline(0.85)))
    return np.vstack([m, f])


def tracer_t1(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The tracer at t1: from the CSF along the boundary, plus a blob on the channel.

    Args:
        x: Points, shape (3, n), in units of L.

    Returns:
        c(t1) at the points, shape (n,).
    """
    wall = np.minimum.reduce([x[0], 1 - x[0], x[1], 1 - x[1]])
    return 0.3 * np.exp(-wall / 0.1) + np.exp(-((x[0] - 0.25) ** 2 + (x[1] - 0.7) ** 2) / (2 * 0.1**2))


def voxels(f: dolfinx.fem.Function, S: Setup) -> dolfinx.fem.Function:
    """The voxel values of f: its values at the cell centroids of S's mesh.

    Args:
        f: The field, on S's mesh or on any other mesh of the same domain.
        S: The grid of the voxels, from setup().

    Returns:
        The voxel values, in DG_0 of S (DG_0's interpolation point is the centroid).
    """
    d = dolfinx.fem.Function(S["K"])
    if f.function_space.mesh is S["mesh"]:
        d.interpolate(f)
    else:
        cells = np.arange(d.function_space.dofmap.list.shape[0], dtype=np.int32)
        d.interpolate_nonmatching(f, cells, dolfinx.fem.create_interpolation_data(S["K"], f.function_space, cells))
    d.x.scatter_forward()
    return d


def from_voxels(d: dolfinx.fem.Function, S: Setup) -> dolfinx_adjoint.Function:
    """A Q_1 field from voxel data: the L2 projection with lumped mass.

    At each vertex this is the volume-weighted mean of the voxels around it. It gives c(t1) and the
    boundary values of c.

    Args:
        d: The voxel data, in DG_0 of S.
        S: The grid, from setup().

    Returns:
        The field, in V (Q_1) of S.
    """
    v = ufl.TestFunction(S["V"])
    numerator = dolfinx.fem.assemble_vector(dolfinx.fem.form(d * v * ufl.dx))
    lumped_mass = dolfinx.fem.assemble_vector(dolfinx.fem.form(v * ufl.dx))
    for vector in (numerator, lumped_mass):
        vector.scatter_reverse(dolfinx.la.InsertMode.add)
    c = dolfinx_adjoint.Function(S["V"])
    c.x.array[:] = numerator.array / lumped_mass.array
    c.x.scatter_forward()
    return c


S = setup(args.cells)
mesh, K, Z = S["mesh"], S["K"], S["Z"]
num_cells = K.dofmap.index_map.size_local  # owned cells = owned DG_0 dofs

with pyadjoint.stop_annotating():
    # Data from a finer grid and time step (--cells-data, --n-steps-data), so that the inversion
    # cannot reproduce them exactly (no "inverse crime").
    S_data = setup(args.cells_data)
    z_data = dolfinx_adjoint.Function(S_data["Z"])
    z_data.interpolate(true_control)
    u_data = darcy(z_data, darcy_solver(S_data))  # not recorded: annotation is off
    c1_data = dolfinx_adjoint.Function(S_data["V"])
    c1_data.interpolate(tracer_t1)
    c_data, _ = simulate(u_data, c1_data, 0.5 * c1_data, args.n_steps_data, S_data)  # CSF concentration halves

    d1 = voxels(c1_data, S)  # the "MRI" at t1 (no noise)
    d2_clean = voxels(c_data, S)
    # Seeded noise, one draw per voxel, numbered by its grid position, so it does not depend on the partition
    centroids = K.tabulate_dof_coordinates()[:num_cells, :2]
    ij = np.floor(centroids * args.cells).astype(np.int64)
    noise = np.random.default_rng(seed=args.seed).standard_normal(args.cells**2)[ij[:, 1] * args.cells + ij[:, 0]]
    d_max = comm.allreduce(d2_clean.x.array[:num_cells].max(), op=MPI.MAX)
    d2 = dolfinx_adjoint.Function(K, name="d2")
    d2.x.array[:num_cells] = np.maximum(d2_clean.x.array[:num_cells] + args.noise * d_max * noise, 0.0)
    d2.x.scatter_forward()
    c_start, c_end = from_voxels(d1, S), from_voxels(d2, S)  # c(t1) and the boundary data

# ---------------------------------------------------------------------------------------------
# Reduced functional (the misfit with the one-point centroid rule; dx_centroid: degree 0 = one
# point at the centroid, weight |cell|):
#   J(z) = 1/2 sum_cells |cell| (c(x_cell, t2) - d2_cell)^2 + 1/2 B(z, z),   z = (m, f*)
# with B(z, z) = beta_m ||m||^2 + beta_f (||f*||^2 + sum_F 1/h_F int_F [f*]^2 ds), the last term with
# --f-norm H1.
# ---------------------------------------------------------------------------------------------
dx_centroid = ufl.dx(metadata={"quadrature_degree": 0})
z = dolfinx_adjoint.Function(Z, name="z")  # start: kappa = kappa_0, f = 0 (so u = 0)
log("\nDimensionless numbers (ufl-units), Darcy flow and transport:")
darcy_inversion = darcy_solver(S, report=True)
u = darcy(z, darcy_inversion)
c, problem = simulate(u, c_start, c_end, args.n_steps, S, report=True)


def regularization_form(a: Expr, b: Expr) -> ufl.Form:
    """The symmetric bilinear form B of the regularization, B(z, z) = beta_m ||m||^2 + beta_f (||f*||^2 (+ |f*|^2_H1)).

    Args:
        a: A field in Z (or a trial function).
        b: A field in Z (or a test function).

    Returns:
        The form.
    """
    form = (beta_m * a[0] * b[0] + beta_f * a[1] * b[1]) * ufl.dx
    if args.f_norm == "H1":
        h_F = ufl.avg(ufl.CellDiameter(mesh)) / np.sqrt(mesh.geometry.dim)  # the side h of squares and cubes
        form += beta_f * ufl.jump(a[1]) * ufl.jump(b[1]) / h_F * ufl.dS
    return form


misfit = dolfinx_adjoint.assemble_scalar(0.5 * (c - d2) ** 2 * dx_centroid)
regularization = dolfinx_adjoint.assemble_scalar(0.5 * regularization_form(z, z))
J = misfit + regularization

Jhat = reduced_functional(J, z, problem)

if args.taylor:
    z0, dz = dolfinx_adjoint.Function(Z), dolfinx_adjoint.Function(Z)
    z0.interpolate(lambda x: np.vstack([np.sin(3 * x[0]) * np.cos(2 * x[1]), np.cos(4 * x[0]) * x[1]]))
    dz.interpolate(lambda x: np.vstack([0.5 * np.cos(5 * x[1]) + 0.2 * x[0], 0.5 + 0.3 * np.sin(3 * x[1])]))
    rate = pyadjoint.taylor_test(Jhat, z0, dz)
    log(f"Taylor test: min convergence rate {rate:.3f} (expect 2)")

# ---------------------------------------------------------------------------------------------
# L-BFGS (moola) in the inner product of the regularization, B times a scale s. B holds the weights:
# moola rescales its Hessian guess by one number only, so their ratio matters. With --f-norm L2,
# B's matrix is the (diagonal) DG_0 mass matrix; with H1 it couples neighbouring cells, so its inverse
# is applied by one LU factorization for the run. moola takes its first step along -B^-1 dJ(0),
# normalized to unit length in the norm of s B, and rescales its Hessian guess after that step: s
# sets only the size of the first step. s is chosen so that this step changes m or f* by at most 1 in
# any cell (moola's line search may try up to 4 times this). With s = beta the first step changed m by
# hundreds, exp(-m) underflowed and the Darcy matrix was singular.
# ---------------------------------------------------------------------------------------------
z_, y_ = ufl.TrialFunction(Z), ufl.TestFunction(Z)
log(f"beta_m = {beta_m:g}, beta_f = {beta_f:g}, term on f: {args.f_norm}")


def lu_solver(matrix: PETSc.Mat) -> PETSc.KSP:
    """A KSP that applies the inverse of matrix by MUMPS LU.

    Args:
        matrix: The assembled matrix.

    Returns:
        The solver.
    """
    solver = PETSc.KSP().create(comm)
    solver.setOperators(matrix)
    solver.setType("preonly")
    solver.getPC().setType("lu")
    solver.getPC().setFactorSolverType("mumps")
    return solver


B_matrix = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(regularization_form(z_, y_)))
B_matrix.assemble()
v0 = B_matrix.createVecRight()
lu_solver(B_matrix).solve(Jhat.derivative().x.petsc_vec, v0)  # B^-1 dJ(0), dJ(0) the covector
B_v0 = B_matrix.createVecLeft()
B_matrix.mult(v0, B_v0)
s = v0.norm(PETSc.NormType.INFINITY) ** 2 / v0.dot(B_v0)
R_matrix = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(s * regularization_form(z_, y_)))
R_matrix.assemble()
R_solver = lu_solver(R_matrix)

log(f"\nJ(z=0) = {float(J):.4e}  (misfit {float(misfit):.4e})")
t_start = time.perf_counter()
z_opt, n_iterations = minimize(Jhat, Z, R_matrix, R_solver, args.maxiter)
t_opt = time.perf_counter() - t_start

# ---------------------------------------------------------------------------------------------
# Results: kappa, f, u and c against the truth on this grid (z_true at the centroids, u_true its
# Darcy velocity on this grid, the best this grid can represent)
# ---------------------------------------------------------------------------------------------
with pyadjoint.stop_annotating():
    U_mm_per_h = U[0]

    def integral(expr: Expr, measure: ufl.Measure = ufl.dx) -> float:
        """The integral of expr over Omega (in units of L), summed over all ranks.

        Args:
            expr: The integrand.
            measure: The measure, for example dx_centroid.

        Returns:
            The integral.
        """
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * measure)), op=MPI.SUM)

    def voxel_norm(f: Expr) -> float:
        """The norm of the misfit, sqrt(sum_cells |cell| f(x_cell)^2).

        Args:
            f: The field.

        Returns:
            The norm.
        """
        return np.sqrt(integral(f**2, dx_centroid))

    log(f"\nmoola L-BFGS: {n_iterations} iterations, {t_opt:.1f} s")
    z_true = dolfinx_adjoint.Function(Z, name="z_true")
    z_true.interpolate(true_control)
    J_zero, J_true, J_opt = float(Jhat(dolfinx_adjoint.Function(Z))), float(Jhat(z_true)), float(Jhat(z_opt))
    log(f"J(z=0) = {J_zero:.4e},  J(z_opt) = {J_opt:.4e}   vs   J(z_true) = {J_true:.4e}")
    c_opt = c.block_variable.saved_output.copy()  # from the last replay, at z_opt
    u_opt = u.block_variable.saved_output.copy()
    Jhat(z_true)
    c_at_true = c.block_variable.saved_output.copy()
    u_true = u.block_variable.saved_output.copy()
    misfit_relative = voxel_norm(c_opt - d2) / voxel_norm(d2)
    misfit_true = voxel_norm(c_at_true - d2) / voxel_norm(d2)
    noise_level = voxel_norm(d2_clean - d2) / voxel_norm(d2)
    log(f"misfit  |c - d2| / |d2|               = {misfit_relative:.3e}   (voxel norm)")
    log(f"        at z_true                     = {misfit_true:.3e}")
    log(f"noise   |d2_clean - d2| / |d2|        = {noise_level:.3e}")
    log_kappa_error = np.sqrt(integral((z_opt[0] - z_true[0]) ** 2) / integral(z_true[0] ** 2))
    source_error = np.sqrt(integral((z_opt[1] - z_true[1]) ** 2) / integral(z_true[1] ** 2))
    velocity_error = np.sqrt(integral(ufl.inner(u_opt - u_true, u_opt - u_true)) / integral(ufl.inner(u_true, u_true)))
    log(f"log-permeability error ||m - m_true|| / ||m_true|| = {log_kappa_error:.3f}")
    log(f"source error ||f - f_true|| / ||f_true||           = {source_error:.3f}")
    log(f"velocity error ||u - u_true|| / ||u_true||         = {velocity_error:.3f}")
    volume = integral(dolfinx.fem.Constant(mesh, 1.0))
    mean_speed = {}  # mm/h
    for name, f in [("true", u_true), ("recovered", u_opt)]:
        speed = mean_speed[name] = integral(ufl.sqrt(ufl.inner(f, f))) / volume * U_mm_per_h
        log(f"mean speed {name:>9}: {speed:.3f} mm/h = {speed * mm_per_h_to_um_per_min:.2f} um/min")
    log(f"||div u_opt - f_opt||_L2 = {np.sqrt(integral((ufl.div(u_opt) - z_opt[1]) ** 2)):.1e} (f's mean removed)")

    # Cell values (DG_0) for ParaView and the figure
    K_vector = dolfinx.fem.functionspace(mesh, ("DG", 0, (2,)))

    def cell_values(
        expr: Expr, space: dolfinx.fem.FunctionSpace, name: str, scale: float = 1.0
    ) -> dolfinx.fem.Function:
        """expr at the cell centroids, times scale.

        Args:
            expr: The field.
            space: DG_0 (scalar or vector) of the inversion grid.
            name: Name of the output Function (shown in ParaView).
            scale: Factor, for example to convert to mm/h.

        Returns:
            The cell values.
        """
        g = dolfinx.fem.Function(space, name=name)
        g.interpolate(dolfinx.fem.Expression(expr, space.element.interpolation_points))
        g.x.array[:] *= scale
        return g

    to_log10 = 1 / np.log(10.0)
    per_h = U[0] / L[0]  # F in 1/h
    scalars = [
        cell_values(z_true[0] * to_log10, K, "log10_kappa_true_over_kappa0"),
        cell_values(z_opt[0] * to_log10, K, "log10_kappa_opt_over_kappa0"),
        cell_values(z_true[1], K, "f_true_per_h", per_h),
        cell_values(z_opt[1], K, "f_opt_per_h", per_h),
        cell_values(ufl.sqrt(ufl.inner(u_true, u_true)), K, "speed_true_mm_per_h", U_mm_per_h),
        cell_values(ufl.sqrt(ufl.inner(u_opt, u_opt)), K, "speed_opt_mm_per_h", U_mm_per_h),
        cell_values(d2, K, "d2"),
        cell_values(c_opt, K, "c_opt"),
        cell_values(d1, K, "d1"),
    ]
    vectors = [cell_values(u_true, K_vector, "u_true_mm_per_h", U_mm_per_h),
               cell_values(u_opt, K_vector, "u_opt_mm_per_h", U_mm_per_h)]  # fmt: skip
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for path, group in [(f"{args.output}_cells.bp", scalars), (f"{args.output}_velocity.bp", vectors)]:
        with dolfinx.io.VTXWriter(comm, path, group, engine="BP4") as vtx:
            vtx.write(0.0)
        log(f"wrote {path}")

    # Gather the cell values on rank 0 as images (the grid is structured)
    ij_all = comm.gather(ij, root=0)
    images = [comm.gather(owned(g)[:num_cells], root=0) for g in scalars]
    speed_max = comm.allreduce(scalars[4].x.array.max(), op=MPI.MAX)
    f_max = comm.allreduce(np.abs(scalars[2].x.array).max(), op=MPI.MAX)
    log(f"max speed true: {speed_max:.3f} mm/h, cell Peclet max |u| h / (2 D) = "
        f"{speed_max * L[0] / args.cells / (2 * min(D_rel.values()) * D_ref[0]):.2f}")  # fmt: skip

if comm.rank == 0:
    ij_all = np.concatenate(ij_all)
    cell_images = {}
    for g, values in zip(scalars, images):
        image = np.full((args.cells, args.cells), np.nan)
        image[ij_all[:, 1], ij_all[:, 0]] = np.concatenate(values)
        cell_images[g.name] = image
    panels = [("log10_kappa_true_over_kappa0", "log10 kappa/kappa_0, true", "RdBu_r", (-1.6, 1.6)),
              ("log10_kappa_opt_over_kappa0", "log10 kappa/kappa_0, recovered", "RdBu_r", (-1.6, 1.6)),
              ("f_true_per_h", "f true (1/h)", "PuOr_r", (-f_max, f_max)),
              ("f_opt_per_h", "f recovered (1/h)", "PuOr_r", (-f_max, f_max)),
              ("speed_true_mm_per_h", "|u| true (mm/h)", "viridis", (0, speed_max)),
              ("speed_opt_mm_per_h", "|u| recovered (mm/h)", "viridis", (0, speed_max)),
              ("d2", "d2 = c(t2), noisy", "magma", (0, None)),
              ("c_opt", "c(t2) recovered", "magma", (0, None))]  # fmt: skip
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), constrained_layout=True)
    for ax, (key, title, cmap, (vmin, vmax)) in zip(axes.flat, panels):
        shown = ax.imshow(cell_images[key], origin="lower", extent=[0, L[0], 0, L[0]], vmin=vmin, vmax=vmax, cmap=cmap)
        fig.colorbar(shown, ax=ax)
        ax.set_title(title)
    fig.savefig(f"{args.output}.png", dpi=120)
    print(f"wrote {args.output}.png")

    if args.export:
        np.savez(
            args.export, L=L[0], tau=tau[0], kappa_0=kappa_0[0], source_flux=source_flux, cells=args.cells,
            beta=args.beta, beta_m=beta_m, beta_f=beta_f, f_norm=args.f_norm, noise=args.noise,
            n_steps=args.n_steps, cells_data=args.cells_data,
            iterations=n_iterations, J_zero=J_zero, J_true=J_true, J_opt=J_opt, misfit_relative=misfit_relative,
            misfit_true=misfit_true, noise_level=noise_level, log_kappa_error=log_kappa_error,
            source_error=source_error, velocity_error=velocity_error, mean_speed_true=mean_speed["true"],
            mean_speed_opt=mean_speed["recovered"], speed_max=speed_max, f_max=f_max, time=t_opt, **cell_images,
        )  # fmt: skip
        print(f"wrote {args.export}")
