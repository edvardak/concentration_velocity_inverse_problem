"""Velocity from two tracer images: the method we recommend, on a synthetic 2D case. DOLFINx + dolfinx-adjoint.

The inversion of Vinje et al. (2023), Fluids Barriers CNS 20:62 (invert_velocity_paper.py has it as in
the paper), with three changes. Given two tracer "MRI" images c_mri(t1), c_mri(t2), find the velocity
phi(x) that solves (paper eq. 3)

    min_phi  1/2 ||c_mri(t2) - c_phi(t2)||^2_L2  +  1/2 beta |phi|^2_H1

where c = c_phi solves the transport equation (paper eq. 1, with alpha = 1, r = 0 as in the inversion)

    dc/dt - div(D* grad c) + div(c phi) = 0         in Omega x (t1, t2]
    c = c_mri(t)                                     on dOmega, linear in time between scans (eq. 2)
    c(t1) = c_mri(t1)                                in Omega

The changes, each tested against the paper's choice (experiments_ran.md, note/note.pdf):
  1. phi is H(div) and exactly divergence-free (BDM_1 with a projection), as the incompressible flows
     of the methods we compare with. The paper: vector P1.
  2. The H1 seminorm |phi|^2_H1 = ||grad phi||^2 (plus a jump term). The paper's full norm
     ||phi||^2 + ||grad phi||^2 pulls the speed towards zero.
  3. L-BFGS in the inner product of the regularization (moola with our Riesz map): about 55
     iterations on every grid, where scipy's Euclidean L-BFGS needs 244, 450, 864 on 24, 48, 96.

The data here are synthetic (2D square, known phi_true), so recovery can be measured.
Units: mm and hours, so phi is in mm/h (x 1000/60 gives um/min as reported in the paper).

Run:  pixi run python src/invert_velocity.py [--cells 48] [--beta 1e-2] [--taylor] ...
"""

import argparse
import pathlib
import time

from mpi4py import MPI
from petsc4py import PETSc

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import dolfinx_adjoint
import matplotlib.pyplot as plt
import numpy as np
import pyadjoint
import scifem
import ufl

from common import LU, minimize, owned, reduced_functional

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--n-steps", type=int, default=16, help="backward Euler steps over (t1, t2]; the paper used 1")
parser.add_argument("--n-steps-data", type=int, default=72, help="steps used to generate the synthetic data")
parser.add_argument("--beta", type=float, default=1e-2, help="regularization weight (paper: 1e-4)")
parser.add_argument("--noise", type=float, default=0.01, help="Gaussian noise, relative to max c_mri(t2)")
parser.add_argument("--seed", type=int, default=0, help="seed of the noise")
parser.add_argument("--maxiter", type=int, default=200, help="L-BFGS iterations (all are run)")
parser.add_argument("--cells", type=int, default=48, help="mesh cells per side")
parser.add_argument("--cells-data", type=int, default=192, help="mesh cells per side for the synthetic data")
parser.add_argument("--taylor", action="store_true", help="run a Taylor test of the gradient first")
parser.add_argument("--output", default="results/synthetic/run", help="prefix of the .png and the ParaView .bp files")
parser.add_argument("--export", type=str, help="write data, results and metrics to this .npz")
args = parser.parse_args()

comm = MPI.COMM_WORLD
log = PETSc.Sys.Print  # prints on rank 0 only

PETSc.Log.begin()  # used at the end to count LU factorizations

# ---------------------------------------------------------------------------------------------
# Domain, time interval and diffusion coefficient
# ---------------------------------------------------------------------------------------------
L = 40.0  # mm
tau = 18.0  # h, t2 - t1, roughly the paper's "6h -> 24h" image pair
# D* = (D_gad / D_H2O) * MD per region, as in braintransport: a "gray matter" band of width
# cortex_width along the boundary (tag 1) around "white matter" (tag 2), with the cohort mean MD of
# each from braintransport, converted to mm^2/h. D* is a simple function: one dof per region.
D_gad, D_H2O = 0.000130, 0.001049
MD = {1: 0.00092582074369026, 2: 0.000867643624860488}  # mm^2/s, gray and white matter
cortex_width = 8.0  # mm


def setup(cells):
    """Mesh (cells x cells), space V of c (P1), D* and the boundary dofs of V. Used for the
    inversion and, on a finer grid, for the synthetic data."""
    mesh = dolfinx.mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [L, L]], [cells, cells])
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(num_cells, dtype=np.int32))
    in_cortex = (
        np.minimum.reduce([midpoints[:, 0], L - midpoints[:, 0], midpoints[:, 1], L - midpoints[:, 1]]) < cortex_width
    )
    regions = dolfinx.mesh.meshtags(mesh, tdim, np.arange(num_cells, dtype=np.int32), np.where(in_cortex, 1, 2))
    D = dolfinx_adjoint.Function(scifem.create_space_of_simple_functions(mesh, regions, list(MD)), name="D")
    D.x.array[:] = [D_gad / D_H2O * MD[tag] * 3600.0 for tag in MD]  # ~0.41 and ~0.39 mm^2/h
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, dolfinx.mesh.exterior_facet_indices(mesh.topology))
    return mesh, V, D, boundary_dofs


mesh, V, D, boundary_dofs = setup(args.cells)
Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,)))  # phi_true and pictures

# ---------------------------------------------------------------------------------------------
# Forward model: backward Euler for eq. (1) with boundary data from eq. (2)
#
#   (c^n - c^{n-1}) / dt - div(D* grad c^n) + div(c^n phi) = 0,      c^n = g^n on dOmega
#   g^n = (1 - n/N) c_start + (n/N) c_end                           (linear in time, eq. 2)
#
# The matrix A(phi) does not depend on n, so the forms are compiled once, before the loop, and
# one LU factorization of A (and, in the adjoint sweep, of A^T) serves all N steps (common.LU).
# ---------------------------------------------------------------------------------------------


def simulate(phi, c_start, c_end, n_steps, D=D, boundary_dofs=boundary_dofs):
    """Solve eq. (1) from t1 to t2 with phi; return c(t2) and the LinearProblem (which owns the solvers)."""
    V = c_start.function_space
    dt = tau / n_steps
    c_prev = dolfinx_adjoint.Function(V, name="c_prev")
    c = dolfinx_adjoint.Function(V, name="c")
    dolfinx_adjoint.assign(c_start, c_prev)  # c(t1) = c_mri(t1)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = ((u - c_prev) / dt * v + ufl.inner(D * ufl.grad(u), ufl.grad(v)) + ufl.div(u * phi) * v) * ufl.dx
    a, rhs = ufl.system(F)

    # dolfinx-adjoint 0.4.1 copies a bc's value when the bc is created, so assigning new values to
    # a Function used as the bc value never reaches the solve. Hence a new bc for every step.
    def boundary_data(n):  # c = c_mri(t_n) on dOmega, linear in time between the scans (eq. 2)
        theta = n / n_steps
        return [dolfinx_adjoint.dirichletbc((1 - theta) * c_start + theta * c_end, boundary_dofs, V=V)]

    problem = dolfinx_adjoint.LinearProblem(
        a, rhs, u=c, bcs=boundary_data(1), petsc_options=LU, adjoint_petsc_options=LU
    )
    for n in range(1, n_steps + 1):
        problem.bcs = boundary_data(n)
        problem.solve()
        dolfinx_adjoint.assign(c, c_prev)
    return c, problem


# ---------------------------------------------------------------------------------------------
# Synthetic data: a known velocity moves a tracer distribution for tau hours
# ---------------------------------------------------------------------------------------------
U = 0.25  # mm/h ~ 4 um/min, inside the paper's 1-8 um/min range


def cellular_flow(x):  # divergence-free
    return U * np.vstack([np.sin(np.pi * x[0] / L) * np.cos(np.pi * x[1] / L),
                          -np.cos(np.pi * x[0] / L) * np.sin(np.pi * x[1] / L)])  # fmt: skip


def tracer_t1(x):  # c_mri(t1): tracer that has entered from the CSF (boundary layer) plus a blob in the tissue
    return 0.3 * np.exp(-np.minimum.reduce([x[0], L - x[0], x[1], L - x[1]]) / 4.0) + np.exp(
        -((x[0] - 0.35 * L) ** 2 + (x[1] - 0.6 * L) ** 2) / (2 * 6.0**2)
    )


phi_true = dolfinx_adjoint.Function(Q, name="phi_true")
phi_true.interpolate(cellular_flow)
c_mri1 = dolfinx_adjoint.Function(V, name="c_mri1")
c_mri1.interpolate(tracer_t1)

with pyadjoint.stop_annotating():
    # The data come from a finer grid (--cells-data) and finer time step (--n-steps-data) than the
    # inversion uses, so that the inversion cannot reproduce them exactly (no "inverse crime").
    mesh_data, V_data, D_data, boundary_dofs_data = setup(args.cells_data)
    phi_data = dolfinx_adjoint.Function(dolfinx.fem.functionspace(mesh_data, ("Lagrange", 1, (2,))))
    phi_data.interpolate(cellular_flow)
    c1_data = dolfinx_adjoint.Function(V_data)
    c1_data.interpolate(tracer_t1)
    # CSF concentration halves over the interval
    c_data, _ = simulate(phi_data, c1_data, 0.5 * c1_data, args.n_steps_data, D_data, boundary_dofs_data)
    c_true = dolfinx.fem.Function(V)  # c_data at the vertices of the inversion grid
    cells = np.arange(mesh.topology.index_map(2).size_local + mesh.topology.index_map(2).num_ghosts, dtype=np.int32)
    c_true.interpolate_nonmatching(c_data, cells, dolfinx.fem.create_interpolation_data(V, V_data, cells))
    c_true.x.scatter_forward()
    # Seeded noise, one draw per vertex in the input numbering, so that it does not depend on the
    # partition. Each rank sets the dofs it owns; scatter_forward() copies them to the other ranks' ghosts.
    num_owned = V.dofmap.index_map.size_local
    vertex_of_dof = np.empty(num_owned + V.dofmap.index_map.num_ghosts, dtype=np.int64)
    vertex_of_dof[V.dofmap.list] = mesh.geometry.input_global_indices[mesh.geometry.dofmaps[0]]
    noise = np.random.default_rng(seed=args.seed).standard_normal(mesh.geometry.index_map().size_global)
    c_max = comm.allreduce(c_true.x.array[:num_owned].max(), op=MPI.MAX)
    c_mri2 = dolfinx_adjoint.Function(V, name="c_mri2")
    c_mri2.x.array[:num_owned] = c_true.x.array[:num_owned] + args.noise * c_max * noise[vertex_of_dof[:num_owned]]
    c_mri2.x.array[:num_owned] = np.maximum(c_mri2.x.array[:num_owned], 0.0)  # non_negativize(), as in braintransport
    c_mri2.x.scatter_forward()


# ---------------------------------------------------------------------------------------------
# The velocity: phi lies in H(div) (BDM_1, normal component continuous between cells) and is
# exactly divergence-free. The control m in BDM_1 is projected onto the divergence-free fields:
# find (phi, p) in BDM_1 x DG_0 with
#     (phi, w) - (p, div w) = (m, w)   for all w,        (div phi, q) = 0   for all q.
# div(BDM_1) lies in DG_0, so div phi = 0 in every cell. The projection's matrix does not depend
# on m, so its LU factorization is kept for the whole optimization.
# ---------------------------------------------------------------------------------------------
bdm = basix.ufl.element("BDM", mesh.basix_cell(), 1)
M = dolfinx.fem.functionspace(mesh, bdm)
m = dolfinx_adjoint.Function(M, name="m")  # control, initial guess 0
W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([bdm, basix.ufl.element("DG", mesh.basix_cell(), 0)]))
(phi_, p_), (w_, q_) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
projected = dolfinx_adjoint.Function(W, name="phi_p")
projection = dolfinx_adjoint.LinearProblem(
    (ufl.inner(phi_, w_) - p_ * ufl.div(w_) - ufl.div(phi_) * q_) * ufl.dx, ufl.inner(m, w_) * ufl.dx,
    u=projected, petsc_options=LU, adjoint_petsc_options=LU,
)  # fmt: skip
projection.solve()
phi = ufl.split(projected)[0]

# ---------------------------------------------------------------------------------------------
# Reduced functional  J(m) = 1/2 ||c_phi(t2) - c_mri(t2)||^2 + 1/2 beta |phi|^2_H1   (eq. 3, with
# the seminorm |phi|^2_H1 = ||grad phi||^2). It penalizes only variation of phi, not its size, so
# it does not pull the speed towards zero (the paper's full norm adds ||phi||^2). A BDM phi is only
# piecewise smooth, so its gradient is taken cell by cell, plus a penalty on the jumps between
# cells (only the tangential component can jump).
# ---------------------------------------------------------------------------------------------
c, problem = simulate(phi, c_mri1, c_mri2, args.n_steps)


def regularization_form(a, b):
    """The symmetric bilinear form of the regularization: regularization_form(phi, phi) = |phi|^2_H1."""
    h = ufl.avg(ufl.CellDiameter(mesh))
    return (ufl.inner(ufl.grad(a), ufl.grad(b)) * ufl.dx
            + 10.0 / h * ufl.inner(ufl.jump(a), ufl.jump(b)) * ufl.dS)  # fmt: skip


beta = dolfinx.fem.Constant(mesh, args.beta)
H1_squared = regularization_form(phi, phi)
misfit = dolfinx_adjoint.assemble_scalar(0.5 * (c - c_mri2) ** 2 * ufl.dx)
regularization = dolfinx_adjoint.assemble_scalar(0.5 * beta * H1_squared)
J = misfit + regularization

Jhat = reduced_functional(J, m, problem)

if args.taylor:
    phi0, dphi = dolfinx_adjoint.Function(M), dolfinx_adjoint.Function(M)
    phi0.interpolate(lambda x: 0.5 * U * np.vstack([np.cos(x[1] / L), np.sin(x[0] / L)]))
    dphi.interpolate(lambda x: 0.1 * U * np.vstack([np.sin(3 * x[1] / L), np.cos(2 * x[0] / L)]))
    rate = pyadjoint.taylor_test(Jhat, phi0, dphi)
    log(f"Taylor test: min convergence rate {rate:.3f} (expect 2)")

# ---------------------------------------------------------------------------------------------
# Optimize with L-BFGS (moola). L-BFGS turns the derivative dJ/dm (a covector) into a search
# direction through an inner product, the Riesz map. Ours is the inner product of the
# regularization term on the control m, plus an L2 term that makes it positive definite (the
# seminorm is zero for constant fields):
#     (u, v)_R = beta [ regularization_form(u, v) + w (u, v) / L^2 ],      w = 1e2.
# It matches the Hessian of J at high frequencies, where the misfit term is weak; the L2 term
# stands in for the misfit's Hessian at low frequencies. moola rescales the map after the first
# step, so only the ratio of the terms counts (w = 1e2 was best of 1, 1e2, 1e4, 1e6). Seen from
# phi = P m, the map is P R^-1 P, close enough to the inverse of R on divergence-free fields that
# the iteration count does not grow with the mesh here. One LU factorization of R for the run.
# ---------------------------------------------------------------------------------------------
w = 1e2
u_, v_ = ufl.TrialFunction(M), ufl.TestFunction(M)
R_matrix = dolfinx.fem.petsc.assemble_matrix(
    dolfinx.fem.form(args.beta * (regularization_form(u_, v_) + w * ufl.inner(u_, v_) / L**2 * ufl.dx))
)
R_matrix.assemble()
R_solver = PETSc.KSP().create(comm)
R_solver.setOperators(R_matrix)
R_solver.setType("preonly")
R_solver.getPC().setType("lu")
R_solver.getPC().setFactorSolverType("mumps")

log(f"J(phi=0) = {float(J):.4e}  (misfit {float(misfit):.4e})")
t_start = time.perf_counter()
m_opt, n_iterations = minimize(Jhat, M, R_matrix, R_solver, args.maxiter)
t_opt = time.perf_counter() - t_start

# ---------------------------------------------------------------------------------------------
# Quantities of interest: mean speed v = |Omega|^-1 int |phi| dx (paper, Methods) and errors
# ---------------------------------------------------------------------------------------------
with pyadjoint.stop_annotating():

    def integral(expr):
        return mesh.comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * ufl.dx)), op=MPI.SUM)

    volume = integral(dolfinx.fem.Constant(mesh, 1.0))
    mean_speed = lambda f: integral(ufl.sqrt(ufl.inner(f, f))) / volume  # noqa: E731
    l2 = lambda f: np.sqrt(integral(ufl.inner(f, f)))  # noqa: E731
    mm_per_h_to_um_per_min = 1000.0 / 60.0

    log(f"\nmoola L-BFGS: {n_iterations} iterations, {t_opt:.1f} s")
    m_true = dolfinx_adjoint.Function(M)
    m_true.interpolate(cellular_flow)  # projects to itself: its BDM interpolant is divergence-free too
    J_zero, J_true, J_opt = float(Jhat(dolfinx_adjoint.Function(M))), float(Jhat(m_true)), float(Jhat(m_opt))
    log(f"J(phi_opt) = {J_opt:.4e}   vs   J(phi_true) = {J_true:.4e}")
    c_opt = c.block_variable.saved_output  # c(t2) from the last tape replay, i.e. at m_opt
    phi_opt = projected.block_variable.saved_output.sub(0).collapse()
    misfit_relative = l2(c_opt - c_mri2) / l2(c_mri2)
    velocity_error = l2(phi_opt - phi_true) / l2(phi_true)
    log(f"misfit ||c - c_mri2|| / ||c_mri2||        = {misfit_relative:.3e}")
    noise_level = l2(c_true - c_mri2) / l2(c_mri2)
    log(f"noise  ||c_true - c_mri2|| / ||c_mri2||   = {noise_level:.3e}  (discrepancy principle: misfit ~ this)")
    log(f"velocity error ||phi - phi_true|| / ||phi_true|| = {velocity_error:.3f}")
    speed_true, speed_opt = mean_speed(phi_true), mean_speed(phi_opt)  # collective: on all ranks
    log(
        f"mean speed: true {speed_true * mm_per_h_to_um_per_min:.2f} um/min, "
        f"recovered {speed_opt * mm_per_h_to_um_per_min:.2f} um/min"
    )
    log(f"||div phi_opt||_L2 = {np.sqrt(integral(ufl.div(phi_opt) ** 2)):.3e} (phi_true is divergence-free)")
    n_factorizations = PETSc.Log.Event("MatLUFactorNum").getPerfInfo()["count"]
    log(f"LU factorizations: {n_factorizations} ({args.n_steps} steps per solve)")

    # For ParaView: all fields in discontinuous P1, which holds a BDM_1 field exactly (it is linear
    # in each cell). Velocities in um/min.
    DG_vector = dolfinx.fem.functionspace(mesh, ("Discontinuous Lagrange", 1, (mesh.geometry.dim,)))
    DG_scalar = dolfinx.fem.functionspace(mesh, ("Discontinuous Lagrange", 1))
    fields = []
    for space, f, name, scale in [
        (DG_vector, phi_true, "phi_true", mm_per_h_to_um_per_min),
        (DG_vector, phi_opt, "phi_opt", mm_per_h_to_um_per_min),
        (DG_vector, phi_opt - phi_true, "phi_error", mm_per_h_to_um_per_min),
        (DG_scalar, c_mri1, "c_mri1", 1.0),
        (DG_scalar, c_mri2, "c_mri2", 1.0),
        (DG_scalar, c_opt, "c_opt", 1.0),
    ]:
        g = dolfinx.fem.Function(space, name=name)
        g.interpolate(
            f if isinstance(f, dolfinx.fem.Function) else dolfinx.fem.Expression(f, space.element.interpolation_points)
        )
        g.x.array[:] *= scale
        fields.append(g)
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for path, group in [(f"{args.output}_phi.bp", fields[:3]), (f"{args.output}_c.bp", fields[3:])]:
        with dolfinx.io.VTXWriter(comm, path, group, engine="BP4") as vtx:
            vtx.write(0.0)
        log(f"wrote {path}")

    phi_opt_P1 = dolfinx.fem.Function(Q)  # for plotting
    phi_opt_P1.interpolate(phi_opt)

    def gather(f):
        """Coordinates and values of f's owned dofs, from all ranks, on rank 0 (None elsewhere)."""
        space = f.function_space
        n = space.dofmap.index_map.size_local
        x = comm.gather(space.tabulate_dof_coordinates()[:n, :2], root=0)
        values = comm.gather(owned(f).reshape(n, -1), root=0)
        return (np.concatenate(x), np.concatenate(values)) if comm.rank == 0 else (None, None)

    (xy, c1), (_, c2) = gather(c_mri1), gather(c_mri2)
    (xq, true), (_, opt) = gather(phi_true), gather(phi_opt_P1)

if comm.rank == 0:
    # Figure: data and true vs. recovered velocity
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
    for ax, values, title in [(axes[0], c1, "c_mri(t1)"), (axes[1], c2, "c_mri(t2)")]:
        tc = ax.tricontourf(xy[:, 0], xy[:, 1], values[:, 0], levels=20)
        fig.colorbar(tc, ax=ax)
        ax.set_title(title)
    for ax, values, title in [(axes[2], true, "phi_true"), (axes[3], opt, "phi recovered")]:
        values = values * mm_per_h_to_um_per_min
        tc = ax.tricontourf(xq[:, 0], xq[:, 1], np.linalg.norm(values, axis=1), levels=20, vmin=0)
        fig.colorbar(tc, ax=ax, label="um/min")
        every = max(1, len(xq) // 400)
        ax.quiver(xq[::every, 0], xq[::every, 1], values[::every, 0], values[::every, 1], color="w")
        ax.set_title(title)
    for ax in axes:
        ax.set_aspect("equal")
    fig.savefig(f"{args.output}.png", dpi=120)
    print(f"wrote {args.output}.png")

    if args.export:
        np.savez(
            args.export, L=L, cells=args.cells, tau=tau, D=D.x.array.copy(), cortex_width=cortex_width,
            beta=args.beta, n_steps=args.n_steps, x=xy, c_mri1=c1[:, 0], c_mri2=c2[:, 0], xq=xq,
            phi_true=true.ravel(), phi_opt=opt.ravel(), J_zero=J_zero, J_true=J_true, J_opt=J_opt,
            iterations=n_iterations, cells_data=args.cells_data, noise=args.noise,
            velocity_error=velocity_error, mean_speed_true=speed_true, mean_speed_opt=speed_opt,
            misfit_relative=misfit_relative,
        )  # fmt: skip
        print(f"wrote {args.export}")
