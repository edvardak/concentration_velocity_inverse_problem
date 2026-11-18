"""Velocity inversion of Vinje et al. (2023), Fluids Barriers CNS 20:62, in DOLFINx + dolfinx-adjoint.

Given two tracer "MRI" images c_mri(t1), c_mri(t2), find the velocity phi(x) that solves (paper eq. 3)

    min_phi  1/2 ||c_mri(t2) - c_phi(t2)||^2_L2  +  1/2 beta ||phi||^2_H1

where c = c_phi solves the transport equation (paper eq. 1, with alpha = 1, r = 0 as in the inversion)

    dc/dt - div(D* grad c) + div(c phi) = 0         in Omega x (t1, t2]
    c = c_mri(t)                                     on dOmega, linear in time between scans (eq. 2)
    c(t1) = c_mri(t1)                                in Omega

The data here are synthetic (2D square, known phi_true), so recovery can be measured.
Units: mm and hours, so phi is in mm/h (x 1000/60 gives um/min as reported in the paper).

Run:  pixi run python invert_velocity.py [--n-steps 1] [--taylor] ...
"""

import argparse
import time

from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
import matplotlib.pyplot as plt
import numpy as np
import pyadjoint
import scipy.optimize
import ufl

import dolfinx_adjoint

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--n-steps", type=int, default=16, help="backward Euler steps over (t1, t2]; the paper used 1")
parser.add_argument("--n-steps-data", type=int, default=72, help="steps used to generate the synthetic data")
parser.add_argument("--beta", type=float, default=1e-4, help="H1 regularization weight (paper: 1e-4)")
parser.add_argument("--noise", type=float, default=0.01, help="Gaussian noise, relative to max c_mri(t2)")
parser.add_argument("--maxiter", type=int, default=80, help="L-BFGS iterations (paper: 80)")
parser.add_argument("--optimizer", choices=["scipy", "moola"], default="scipy", help="scipy: as in the paper")
parser.add_argument("--inner-product", choices=["L2", "H1"], default="H1", help="Riesz map for --optimizer moola")
parser.add_argument("--cells", type=int, default=48, help="mesh cells per side")
parser.add_argument("--taylor", action="store_true", help="run a Taylor test of the gradient first")
parser.add_argument("--no-lu-reuse", action="store_true", help="refactorize at every time step (for checking)")
args = parser.parse_args()

PETSc.Log.begin()  # used at the end to count LU factorizations

# ---------------------------------------------------------------------------------------------
# Domain, time interval and diffusion coefficient
# ---------------------------------------------------------------------------------------------
L = 40.0  # mm
tau = 18.0  # h, t2 - t1, roughly the paper's "6h -> 24h" image pair
mesh = dolfinx.mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [L, L]], [args.cells, args.cells])
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))  # concentration c
Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,)))  # velocity phi (P1, as original)

# D* = (D_gad / D_H2O) * MD, with the gray-matter cohort mean MD from braintransport, converted to mm^2/h
D_gad, D_H2O, MD = 0.000130, 0.001049, 0.00092582074369026  # mm^2/s
D = dolfinx.fem.Constant(mesh, D_gad / D_H2O * MD * 3600.0)  # ~0.41 mm^2/h

mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
boundary_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
boundary_dofs = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim - 1, boundary_facets)

# ---------------------------------------------------------------------------------------------
# Forward model: backward Euler for eq. (1) with boundary data from eq. (2)
#
#   (c^n - c^{n-1}) / dt - div(D* grad c^n) + div(c^n phi) = 0,      c^n = g^n on dOmega
#   g^n = (1 - n/N) c_start + (n/N) c_end                           (linear in time, eq. 2)
#
# The matrix A(phi) does not depend on n, so the forms are compiled once, before the loop, and
# one LU factorization of A (and, in the adjoint sweep, of A^T) serves all N steps.
# DOLFINx reassembles A on every solve(), and a changed matrix normally makes PETSc
# refactorize. "ksp_reuse_preconditioner" keeps the factorization instead. That is only valid
# while phi is fixed, so the reduced functional drops the factors whenever phi changes (below).
# ---------------------------------------------------------------------------------------------
lu = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "ksp_error_if_not_converged": True}
if not args.no_lu_reuse:
    lu["ksp_reuse_preconditioner"] = True


def simulate(phi, c_start, c_end, n_steps):
    """Solve eq. (1) from t1 to t2 with phi; return c(t2) and the LinearProblem (which owns the solvers)."""
    dt = tau / n_steps
    c_prev = dolfinx_adjoint.Function(V, name="c_prev")
    c = dolfinx_adjoint.Function(V, name="c")
    g = dolfinx_adjoint.Function(V, name="g")  # boundary data c_mri(t) of eq. (2)
    dolfinx_adjoint.assign(c_start, c_prev)  # c(t1) = c_mri(t1)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = ((u - c_prev) / dt * v + ufl.inner(D * ufl.grad(u), ufl.grad(v)) + ufl.div(u * phi) * v) * ufl.dx
    a, rhs = ufl.system(F)
    bc = dolfinx_adjoint.dirichletbc(g, boundary_dofs)
    problem = dolfinx_adjoint.LinearProblem(a, rhs, u=c, bcs=[bc], petsc_options=lu, adjoint_petsc_options=lu)

    for n in range(1, n_steps + 1):
        theta = n / n_steps
        dolfinx_adjoint.assign((1 - theta) * c_start + theta * c_end, g)
        problem.solve()
        dolfinx_adjoint.assign(c, c_prev)
    return c, problem


def drop_lu_factors(ksp, controls):
    """phi changed, so A(phi) did too: discard the stored LU factors; the next solve refactorizes once."""
    A, P = ksp.getOperators()
    ksp.getPC().reset()
    ksp.setOperators(A, P)
    return controls


# ---------------------------------------------------------------------------------------------
# Synthetic data: a known velocity moves a tracer distribution for tau hours
# ---------------------------------------------------------------------------------------------
U = 0.25  # mm/h ~ 4 um/min, inside the paper's 1-8 um/min range
phi_true = dolfinx_adjoint.Function(Q, name="phi_true")  # a divergence-free cellular flow
phi_true.interpolate(
    lambda x: U * np.vstack([np.sin(np.pi * x[0] / L) * np.cos(np.pi * x[1] / L),
                             -np.cos(np.pi * x[0] / L) * np.sin(np.pi * x[1] / L)])
)  # fmt: skip

# c_mri(t1): tracer that has entered from the CSF (boundary layer) plus a blob in the tissue
c_mri1 = dolfinx_adjoint.Function(V, name="c_mri1")
c_mri1.interpolate(
    lambda x: 0.3 * np.exp(-np.minimum.reduce([x[0], L - x[0], x[1], L - x[1]]) / 4.0)
    + np.exp(-((x[0] - 0.35 * L) ** 2 + (x[1] - 0.6 * L) ** 2) / (2 * 6.0**2))
)

with pyadjoint.stop_annotating():
    # CSF concentration halves over the interval; a finer time step than the inversion avoids an inverse crime
    c_true, _ = simulate(phi_true, c_mri1, 0.5 * c_mri1, args.n_steps_data)
    c_mri2 = dolfinx_adjoint.Function(V, name="c_mri2")
    rng = np.random.default_rng(seed=0)
    c_mri2.x.array[:] = c_true.x.array + args.noise * c_true.x.array.max() * rng.standard_normal(c_true.x.array.size)
    c_mri2.x.array[:] = np.maximum(c_mri2.x.array, 0.0)  # non_negativize(), as in braintransport

# ---------------------------------------------------------------------------------------------
# Reduced functional  J(phi) = 1/2 ||c_phi(t2) - c_mri(t2)||^2 + 1/2 beta ||phi||^2_H1   (eq. 3)
# ---------------------------------------------------------------------------------------------
phi = dolfinx_adjoint.Function(Q, name="phi")  # control, initial guess phi = 0
c, problem = simulate(phi, c_mri1, c_mri2, args.n_steps)

beta = dolfinx.fem.Constant(mesh, args.beta)
misfit = dolfinx_adjoint.assemble_scalar(0.5 * (c - c_mri2) ** 2 * ufl.dx)
regularization = dolfinx_adjoint.assemble_scalar(
    0.5 * beta * (ufl.inner(phi, phi) + ufl.inner(ufl.grad(phi), ufl.grad(phi))) * ufl.dx
)
J = misfit + regularization

Jhat = pyadjoint.ReducedFunctional(
    J,
    pyadjoint.Control(phi),
    # Every evaluation/derivative may be at a new phi. _get_or_build_adjoint_solver() is private
    # dolfinx-adjoint API: the adjoint KSP shared by all time-step blocks of this problem.
    eval_cb_pre=lambda controls: drop_lu_factors(problem.solver, controls),
    derivative_cb_pre=lambda controls: drop_lu_factors(problem._get_or_build_adjoint_solver().solver, controls),
)

if args.taylor:
    phi0, dphi = dolfinx_adjoint.Function(Q), dolfinx_adjoint.Function(Q)
    phi0.interpolate(lambda x: 0.5 * U * np.vstack([np.cos(x[1] / L), np.sin(x[0] / L)]))
    dphi.interpolate(lambda x: 0.1 * U * np.vstack([np.sin(3 * x[1] / L), np.cos(2 * x[0] / L)]))
    rate = pyadjoint.taylor_test(Jhat, phi0, dphi)
    print(f"Taylor test: min convergence rate {rate:.3f} (expect 2)")

# ---------------------------------------------------------------------------------------------
# Optimize with L-BFGS. The two optimizers differ in the inner product that turns the derivative
# dJ/dphi (a covector) into a search direction:
#   scipy: Euclidean (l2) on the vector of phi's dofs, as in the paper. It weights dofs by count, not
#          by the volume they cover, which slows convergence on non-uniform meshes. (Serial only.)
#   moola: L2 or H1 on phi as a function, so the metric does not depend on the mesh. Costs extra
#          mass/stiffness solves (moola refactorizes that matrix on every call).
# ---------------------------------------------------------------------------------------------
phi_opt = dolfinx_adjoint.Function(Q, name="phi_opt")
print(f"J(phi=0) = {float(J):.4e}  (misfit {float(misfit):.4e})")
t_start = time.perf_counter()

if args.optimizer == "scipy":

    def J_numpy(x):
        phi_opt.x.array[:] = x
        return float(Jhat(phi_opt))

    def dJ_numpy(x):
        phi_opt.x.array[:] = x  # Jhat was just evaluated at x by scipy; derivative() reuses that forward state
        return Jhat.derivative().x.array.copy()

    result = scipy.optimize.minimize(
        J_numpy, np.zeros_like(phi_opt.x.array), jac=dJ_numpy, method="L-BFGS-B",
        options={"maxiter": args.maxiter, "gtol": 1e-12, "ftol": 1e-14},
    )  # fmt: skip
    phi_opt.x.array[:] = result.x
    n_iterations = result.nit
else:
    import moola
    from moola.adaptors import DolfinxPrimalVector

    solution = moola.BFGS(
        pyadjoint.MoolaOptimizationProblem(Jhat),
        DolfinxPrimalVector(dolfinx_adjoint.Function(Q), inner_product=args.inner_product),
        # tolerances 0: stop at maxiter, like the scipy run
        options={"maxiter": args.maxiter, "jtol": 0, "rjtol": 0, "gtol": 0, "rgtol": 0, "mem_lim": 10, "display": 1},
    ).solve()
    phi_opt.x.array[:] = solution["control"].data.x.array
    n_iterations = solution["iteration"]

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

    print(f"\n{args.optimizer} L-BFGS: {n_iterations} iterations, {t_opt:.1f} s")
    print(f"J(phi_opt) = {float(Jhat(phi_opt)):.4e}   vs   J(phi_true) = {float(Jhat(phi_true)):.4e}")
    Jhat(phi_opt)
    c_opt = c.block_variable.saved_output  # c(t2) from the last tape replay, i.e. at phi_opt
    print(f"misfit ||c - c_mri2|| / ||c_mri2||        = {l2(c_opt - c_mri2) / l2(c_mri2):.3e}")
    print(f"velocity error ||phi - phi_true|| / ||phi_true|| = {l2(phi_opt - phi_true) / l2(phi_true):.3f}")
    print(
        f"mean speed: true {mean_speed(phi_true) * mm_per_h_to_um_per_min:.2f} um/min, "
        f"recovered {mean_speed(phi_opt) * mm_per_h_to_um_per_min:.2f} um/min"
    )
    print(f"||div phi_opt||_L2 = {np.sqrt(integral(ufl.div(phi_opt) ** 2)):.3e} (phi_true is divergence-free)")
    n_factorizations = PETSc.Log.Event("MatLUFactorNum").getPerfInfo()["count"]
    print(f"LU factorizations: {n_factorizations} ({args.n_steps} steps per solve, reuse={not args.no_lu_reuse})")

    # Figure: data and true vs. recovered velocity
    xy = V.tabulate_dof_coordinates()[:, :2]
    xq = Q.tabulate_dof_coordinates()[:, :2]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
    for ax, f, title in [(axes[0], c_mri1, "c_mri(t1)"), (axes[1], c_mri2, "c_mri(t2)")]:
        tc = ax.tricontourf(xy[:, 0], xy[:, 1], f.x.array, levels=20)
        fig.colorbar(tc, ax=ax)
        ax.set_title(title)
    for ax, f, title in [(axes[2], phi_true, "phi_true"), (axes[3], phi_opt, "phi recovered")]:
        vals = f.x.array.reshape(-1, 2) * mm_per_h_to_um_per_min
        speed = np.linalg.norm(vals, axis=1)
        tc = ax.tricontourf(xq[:, 0], xq[:, 1], speed, levels=20, vmin=0)
        fig.colorbar(tc, ax=ax, label="um/min")
        every = max(1, len(xq) // 400)
        ax.quiver(xq[::every, 0], xq[::every, 1], vals[::every, 0], vals[::every, 1], color="w")
        ax.set_title(title)
    for ax in axes:
        ax.set_aspect("equal")
    fig.savefig("velocity_inversion.png", dpi=120)
    print("wrote velocity_inversion.png")
