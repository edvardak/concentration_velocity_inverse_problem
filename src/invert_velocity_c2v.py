"""Velocity inversion of Vinje et al. (2023) on the C2V_brain dataset (github.com/Vaezi92/C2V_brain).

Same method as invert_velocity.py. Given the tracer at two times t1 < t2, find phi(x) minimizing

    1/2 ||c_obs(t2) - c_phi(t2)||^2_L2  +  1/2 beta |phi|^2_H1                              (eq. 3)

where c_phi solves (eq. 1, alpha = 1, r = 0)

    dc/dt - div(D grad c) + div(c phi) = 0     in Omega x (t1, t2],     c(t1) = c_obs(t1),
    c = c_obs(t) on dOmega, linear in time between consecutive snapshots                   (eq. 2)

The velocity is H(div) and exactly divergence-free (BDM_1, default), the curl of a vector potential
(curl: phi = curl A, A in NCE_k, phi in NCF_k; divergence-free by construction, no projection), or
vector Q1 (CG, as in the paper). The regularization is the H1 seminorm (default) or the paper's full
H1 norm; see invert_velocity.py.

Configuration, as the C2V README asks to state it: the observations are the concentration snapshots
and the geometry, plus the dataset's diffusivity D (one constant, like the paper's D* from DTI).
Boundary values come from the data, as the paper takes them from MRI. The reference velocity is
used only for evaluation.

Mesh and data come from make_c2v_mesh.py (a VTKHDF file): one Q1 dof per data voxel, so there is
no interpolation. Units: mm and minutes. Snapshot c@t=k is taken as minute k; the CSV headers do
not state a unit.

Runs in parallel: io4dolfinx reads and distributes the mesh, and gives each rank the data of its
own dofs. The scipy optimizer runs identically on every rank, on the gathered dof vector.

Run:  pixi run python src/make_c2v_mesh.py [--stride 4]
      pixi run mpirun -n 4 python src/invert_velocity_c2v.py [--data data/C2V_brain/<...>_stride4.vtkhdf] [--taylor]
"""

import argparse
import hashlib
import pathlib
import time

from mpi4py import MPI
from petsc4py import PETSc

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import dolfinx_adjoint
import io4dolfinx
import matplotlib.pyplot as plt
import numpy as np
import pyadjoint
import scifem
import scipy.optimize
import ufl

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--data",
    type=pathlib.Path,
    default=pathlib.Path("data/C2V_brain/Realistic_permeableTwoSource_noVent_structured.vtkhdf"),
)
parser.add_argument("--t1", type=int, default=5, help="first snapshot (minute)")
parser.add_argument("--t2", type=int, default=30, help="second snapshot (minute)")
parser.add_argument("--n-steps", type=int, default=16, help="backward Euler steps over (t1, t2]; the paper used 1")
parser.add_argument("--velocity-space", choices=["BDM", "curl", "CG"], default="BDM",
                    help="BDM: H(div), divergence-free (by a projection); curl: phi = curl A, A in NCE_k, "
                         "divergence-free by construction; CG: vector Q1, as in the paper")  # fmt: skip
parser.add_argument("--curl-degree", type=int, default=2, help="k of --velocity-space curl")
parser.add_argument("--beta", type=float, default=10.0,
                    help="regularization weight; aim the misfit at the model error (10 at 0.4 mm)")  # fmt: skip
parser.add_argument("--regularization", choices=["H1-seminorm", "H1"], default="H1-seminorm",
                    help="H1-seminorm: ||grad phi||^2; H1: ||phi||^2 + ||grad phi||^2, as in the paper")  # fmt: skip
parser.add_argument("--maxiter", type=int, default=1000, help="L-BFGS iterations at most (paper: 80)")
parser.add_argument("--optimizer", choices=["scipy", "moola"], default="scipy", help="scipy: as in the paper")
parser.add_argument("--inner-product", choices=["L2", "H1", "regularization"], default="H1",
                    help="Riesz map for --optimizer moola; regularization: the inner product of the "
                         "regularization term (for BDM: on the control m, not on phi = P m)")  # fmt: skip
parser.add_argument("--riesz-weight", type=float, default=1e2,
                    help="weight w of the L2 term (phi, phi) / L^2 in --inner-product regularization")  # fmt: skip
parser.add_argument("--riesz-solver", choices=["lu", "amg"], default="lu",
                    help="for --inner-product regularization: lu (MUMPS) or amg (CG + BoomerAMG; BDM and CG "
                         "only: it scales to fine meshes)")  # fmt: skip
parser.add_argument("--taylor", action="store_true", help="run a Taylor test of the gradient first")
parser.add_argument("--check-forward", action="store_true", help="only compare phi = 0 and phi_true, then stop")
parser.add_argument("--no-lu-reuse", action="store_true", help="refactorize at every time step (for checking)")
parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("results/c2v"))
args = parser.parse_args()
if args.riesz_solver == "amg" and args.velocity_space == "curl":
    parser.error("--riesz-solver amg does not fit the curl map (4th order in A); use BDM")

comm = MPI.COMM_WORLD
log = PETSc.Sys.Print  # prints on rank 0 only
PETSc.Log.begin()  # used at the end to count LU factorizations
m_per_s_to_mm_per_min = 1e3 * 60

# ---------------------------------------------------------------------------------------------
# Mesh and data, read and distributed by io4dolfinx
# ---------------------------------------------------------------------------------------------
mesh = io4dolfinx.read_mesh(args.data, comm, backend="vtkhdf")
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))  # concentration c
Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,)))  # velocity phi
log(f"mesh: {mesh.topology.index_map(3).size_global} hexahedra, {mesh.topology.index_map(0).size_global} "
    f"vertices, on {comm.size} process(es)")  # fmt: skip


def read(space, name, time, scale=1.0):
    """Point data from the file as a Function on space (Q1, like the mesh, so the copy is exact)."""
    f = dolfinx_adjoint.Function(space, name=f"{name}_{time:g}")
    f.interpolate(io4dolfinx.read_point_data(args.data, name, mesh, time=float(time), backend="vtkhdf"))
    f.x.array[:] *= scale
    return f


def owned(f):
    """The dof values this rank owns (the rest of f.x.array are ghosts)."""
    index_map = f.function_space.dofmap.index_map
    return f.x.array[: index_map.size_local * f.function_space.dofmap.index_map_bs]


def norm(values):
    """Euclidean norm of a distributed dof vector, given each rank's owned values."""
    return np.sqrt(comm.allreduce(np.dot(values, values), op=MPI.SUM))


def norm_L2(expr):
    """L2 norm of a UFL expression over the brain."""
    return np.sqrt(comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(ufl.inner(expr, expr) * ufl.dx)),
                                  op=MPI.SUM))  # fmt: skip


c_obs = {t: read(V, "c", t) for t in range(args.t1, args.t2 + 1)}
phi_true = read(Q, "u", 0, scale=m_per_s_to_mm_per_min)  # evaluation only

# D is one constant in this dataset: a simple function with a single region (scifem), the form the
# paper's region-wise D* takes with one region; m^2/s -> mm^2/min
D_values = comm.allreduce(set(np.unique(owned(read(V, "D", 0)))), op=MPI.BOR)
assert len(D_values) == 1, f"D is not constant: {sorted(D_values)[:5]} ..."
num_cells = mesh.topology.index_map(3).size_local + mesh.topology.index_map(3).num_ghosts
regions = dolfinx.mesh.meshtags(mesh, 3, np.arange(num_cells, dtype=np.int32), np.ones(num_cells, dtype=np.int32))
D = dolfinx_adjoint.Function(scifem.create_space_of_simple_functions(mesh, regions, [1]), name="D")
D.x.array[:] = D_values.pop() * 1e6 * 60

mesh.topology.create_connectivity(2, 3)
boundary_dofs = dolfinx.fem.locate_dofs_topological(V, 2, dolfinx.mesh.exterior_facet_indices(mesh.topology))

# ---------------------------------------------------------------------------------------------
# Forward model: backward Euler for eq. (1) with boundary data from eq. (2). As in
# invert_velocity.py, A(phi) is the same at every step, so one LU factorization of A (and of A^T in
# the adjoint sweep) serves all steps, and is dropped whenever phi changes.
# ---------------------------------------------------------------------------------------------
lu = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "ksp_error_if_not_converged": True}
if not args.no_lu_reuse:
    lu["ksp_reuse_preconditioner"] = True


def simulate(phi, n_steps):
    """Solve eq. (1) from t1 to t2 with phi; return c(t2) and the LinearProblem (which owns the solvers)."""
    dt = (args.t2 - args.t1) / n_steps
    c_prev = dolfinx_adjoint.Function(V, name="c_prev")
    c = dolfinx_adjoint.Function(V, name="c")
    dolfinx_adjoint.assign(c_obs[args.t1], c_prev)  # c(t1) = c_obs(t1)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = ((u - c_prev) / dt * v + ufl.inner(D * ufl.grad(u), ufl.grad(v)) + ufl.div(u * phi) * v) * ufl.dx
    a, rhs = ufl.system(F)

    # dolfinx-adjoint 0.4.1 copies a bc's value when the bc is created, so assigning new values to
    # a Function used as the bc value never reaches the solve. Hence a new bc for every step.
    def boundary_data(n):  # c = c_obs(t_n) on dOmega, linear in time between snapshots (eq. 2)
        t = args.t1 + n * dt
        k = min(int(np.floor(t)), args.t2 - 1)  # snapshots k and k + 1 bracket t
        w = t - k
        return [dolfinx_adjoint.dirichletbc((1 - w) * c_obs[k] + w * c_obs[k + 1], boundary_dofs, V=V)]

    problem = dolfinx_adjoint.LinearProblem(
        a, rhs, u=c, bcs=boundary_data(1), petsc_options=lu, adjoint_petsc_options=lu
    )
    for n in range(1, n_steps + 1):
        problem.bcs = boundary_data(n)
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
# The velocity, as in invert_velocity.py. CG: phi is the control m, vector Q1. BDM: the control m
# in BDM_1 is projected onto divergence-free fields: (phi, p) in BDM_1 x DG_0 with
#     (phi, w) - (p, div w) = (m, w)   for all w,        (div phi, q) = 0   for all q,
# so div phi = 0 in every cell; one LU factorization of the projection for the whole optimization.
# On hexahedra BDM needs a variant for its interior (DPC) part.
#
# curl: on hexahedra the discrete de Rham complex Q_k --grad--> NCE_k --curl--> NCF_k --div--> DQ_k-1
# is exact up to the domain's topology, so the divergence-free fields of NCF_k (RT_k on hexahedra)
# are the curls of vector potentials A in NCE_k (edge elements, --curl-degree k):
#     phi = curl A,
# divergence-free by construction (no projection, no solve). The control is A; A + grad q gives the
# same phi, and J does not see these directions. Not a curl: a field with net flux through an inner
# boundary (a cavity). The 0.4 mm mesh has one cavity (19 mm^2), and the reference velocity's net
# flux through it is 0.3 % of its total |phi.n| on the boundary, so this loses nothing that matters.
# Unlike in 2D (curl P2 = the divergence-free part of BDM_1), no k gives BDM's space. The L2
# projection of the reference velocity onto each space at 0.4 mm has the relative error
#     divergence-free BDM_1: 0.20 (60k dofs),   curl NCE_1: 0.46 (22k),   curl NCE_2: 0.16 (160k),
# so k = 1 is too coarse (in a cell, phi_x is linear in x and constant in y and z, and so on) and
# k = 2 (the default) is the closest match.
# ---------------------------------------------------------------------------------------------
volume = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(domain=mesh))), op=MPI.SUM)
L = volume ** (1 / 3)  # mm, the length scale of the brain in the Riesz map (7.3 mm)
if args.velocity_space == "CG":
    M = Q
    m = dolfinx_adjoint.Function(M, name="phi")  # control, initial guess 0
    phi = m
elif args.velocity_space == "curl":
    M = dolfinx.fem.functionspace(mesh, ("N1curl", args.curl_degree))
    m = dolfinx_adjoint.Function(M, name="A")  # control, initial guess 0
    phi = ufl.curl(m)
    log(f"vector potential: {M.dofmap.index_map.size_global} NCE_{args.curl_degree} dofs")
else:
    bdm = basix.ufl.element("BDM", mesh.basix_cell(), 1, dpc_variant=basix.DPCVariant.legendre,
                            lagrange_variant=basix.LagrangeVariant.legendre)  # fmt: skip
    M = dolfinx.fem.functionspace(mesh, bdm)
    m = dolfinx_adjoint.Function(M, name="m")  # control, initial guess 0
    W = dolfinx.fem.functionspace(mesh, basix.ufl.mixed_element([bdm, basix.ufl.element("DG", mesh.basix_cell(), 0)]))
    (phi_, p_), (w_, q_) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    projected = dolfinx_adjoint.Function(W, name="phi_p")
    keep_lu = {**lu, "ksp_reuse_preconditioner": True}
    projection = dolfinx_adjoint.LinearProblem(
        (ufl.inner(phi_, w_) - p_ * ufl.div(w_) - ufl.div(phi_) * q_) * ufl.dx, ufl.inner(m, w_) * ufl.dx,
        u=projected, petsc_options=keep_lu, adjoint_petsc_options=keep_lu,
    )  # fmt: skip
    t_start = time.perf_counter()
    projection.solve()
    log(f"divergence-free projection: {M.dofmap.index_map.size_global} BDM dofs, {time.perf_counter() - t_start:.1f} s")
    phi = ufl.split(projected)[0]
m_true = dolfinx_adjoint.Function(M, name="m_true")  # the reference velocity, as a control value
if args.velocity_space == "curl":
    # The A whose curl is closest to phi_true in L2: (curl A, curl B) + eps (A, B) = (phi_true, curl B)
    # for all B. The small eps term only fixes the gradient part of A (the gauge).
    with pyadjoint.stop_annotating():
        u_, v_ = ufl.TrialFunction(M), ufl.TestFunction(M)
        A_true = dolfinx.fem.Function(M)
        dolfinx.fem.petsc.LinearProblem(
            (ufl.inner(ufl.curl(u_), ufl.curl(v_)) + 1e-6 / L**2 * ufl.inner(u_, v_)) * ufl.dx,
            ufl.inner(phi_true, ufl.curl(v_)) * ufl.dx,
            u=A_true, petsc_options=lu, petsc_options_prefix="A_true_",
        ).solve()  # fmt: skip
        m_true.x.array[:] = A_true.x.array
        lost = norm_L2(ufl.curl(A_true) - phi_true) / norm_L2(phi_true)
    log(f"reference velocity as a curl: ||curl A_true - phi_true|| / ||phi_true|| = {lost:.3f}")
else:
    m_true.interpolate(phi_true)

# ---------------------------------------------------------------------------------------------
# Reduced functional  J(m) = 1/2 ||c_phi(t2) - c_obs(t2)||^2 + 1/2 beta |phi|^2_H1   (eq. 3)
# For BDM: gradients cell by cell plus a penalty on the jumps between cells (see invert_velocity.py).
# ---------------------------------------------------------------------------------------------
t_start = time.perf_counter()
c, problem = simulate(phi, args.n_steps)
log(f"first forward solve ({args.n_steps} steps, recorded on the tape): {time.perf_counter() - t_start:.1f} s")


def regularization_form(a, b):
    """The symmetric bilinear form of the regularization: regularization_form(phi, phi) = |phi|^2_H1."""
    form = ufl.inner(ufl.grad(a), ufl.grad(b)) * ufl.dx
    if args.regularization == "H1":
        form += ufl.inner(a, b) * ufl.dx
    if args.velocity_space in ("BDM", "curl"):
        h = ufl.avg(ufl.CellDiameter(mesh))
        form += 10.0 / h * ufl.inner(ufl.jump(a), ufl.jump(b)) * ufl.dS
    return form


beta = dolfinx.fem.Constant(mesh, args.beta)
H1_squared = regularization_form(phi, phi)
misfit = dolfinx_adjoint.assemble_scalar(0.5 * (c - c_obs[args.t2]) ** 2 * ufl.dx)
regularization = dolfinx_adjoint.assemble_scalar(0.5 * beta * H1_squared)
J = misfit + regularization

Jhat = pyadjoint.ReducedFunctional(
    J,
    pyadjoint.Control(m),
    # _get_or_build_adjoint_solver() is private dolfinx-adjoint API: the adjoint KSP of this problem
    eval_cb_pre=lambda controls: drop_lu_factors(problem.solver, controls),
    derivative_cb_pre=lambda controls: drop_lu_factors(problem._get_or_build_adjoint_solver().solver, controls),
)

if args.check_forward:
    # Model consistency: with the reference velocity the forward model should reproduce c_obs(t2)
    # far better than with phi = 0. If not, the inversion will fit model error instead of velocity.
    with pyadjoint.stop_annotating():
        for label, candidate in [("phi = 0", dolfinx_adjoint.Function(M)), ("phi = phi_true", m_true)]:
            t_start = time.perf_counter()
            Jhat(candidate)
            c_sim = owned(c.block_variable.saved_output)
            error = norm(c_sim - owned(c_obs[args.t2])) / norm(owned(c_obs[args.t2]))
            log(f"{label:>15}: ||c - c_obs(t2)|| / ||c_obs(t2)|| = {error:.3f}, "
                f"misfit {float(misfit.block_variable.saved_output):.4e}, "
                f"1/2 |phi|^2 {float(regularization.block_variable.saved_output) / args.beta:.4e}  "
                f"({time.perf_counter() - t_start:.1f} s)")  # fmt: skip
    raise SystemExit

if args.taylor:
    phi0, dphi = dolfinx_adjoint.Function(M), dolfinx_adjoint.Function(M)
    phi0.x.array[:] = 0.5 * m_true.x.array
    dphi.interpolate(lambda x: 0.05 * np.vstack([np.sin(x[1]), np.cos(x[2]), np.sin(x[0])]))
    rate = pyadjoint.taylor_test(Jhat, phi0, dphi)
    log(f"Taylor test: min convergence rate {rate:.3f} (expect 2)")

# ---------------------------------------------------------------------------------------------
# Optimize with L-BFGS (see invert_velocity.py for scipy vs. moola).
#   --inner-product regularization (as invert_velocity.py): the Riesz map is the inner product of
#   the regularization term on the control m, plus lower-order terms that make it positive definite:
#       (u, v)_R = beta [ regularization_form(phi(u), phi(v)) + w (phi(u), phi(v)) / L^2
#                         + (u, v) / L^4 (curl only) ],
#   with L = |Omega|^(1/3), and phi(u) = u (CG and BDM) or curl u (curl).
#   curl: the (u, v) / L^4 term only fixes the gradient part of A, which J and the gradient do not
#     see. The map is of 4th order in A (grad curl A): LU only, ~15 min and 12 GB at 0.4 mm, too
#     much at 0.2 mm.
#   BDM: the map acts on m, not on phi = P m (P: the divergence-free projection above). Seen from
#     phi, it is then P R^-1 P, not the exact inverse R_0^-1 of R on divergence-free fields. By
#     Cauchy-Schwarz P R^-1 P >= R_0^-1, but the other bound grows like 1/h: the eigenvalues of
#     (P R^-1 P) R_0 are in [1, 5.7] at 0.4 mm and [1, 12.2] at 0.2 mm (w = 100). (Likely cause: P
#     adds tangential jumps, which the 10/h jump term punishes.) So this map is not fully mesh
#     independent, but far closer than l2 (scipy). It is of 2nd order, so CG + BoomerAMG solves it
#     (--riesz-solver amg): 28 iterations and 1 s at 0.4 mm, 50 and 25 s at 0.2 mm (one rank).
#     (The curl form gives the same P R^-1 P with three 2nd-order solves, two of them curl curl +
#     AMS, but at ~37 s per use at 0.4 mm.)
#   lu: one LU factorization for the whole optimization. amg: CG to a tight tolerance, so that the
#   map stays (nearly) the same linear operator, as L-BFGS needs.
# ---------------------------------------------------------------------------------------------
m_opt = dolfinx_adjoint.Function(M, name="m_opt")
log(f"J(phi=0) = {float(J):.4e}  (misfit {float(misfit):.4e})")
t_start = time.perf_counter()

if args.optimizer == "scipy":
    # scipy sees the global dof vector: the owned values of all ranks, in rank order. Every rank
    # holds a copy and runs the same iterations.
    counts = comm.allgather(owned(m_opt).size)
    start = sum(counts[: comm.rank])

    def set_control(x):
        owned(m_opt)[:] = x[start : start + counts[comm.rank]]
        m_opt.x.scatter_forward()

    def J_numpy(x):
        set_control(x)
        value = float(Jhat(m_opt))
        log(f"  J = {value:.6e}  ({time.perf_counter() - t_start:.0f} s)")
        return value

    def dJ_numpy(x):
        set_control(x)  # Jhat was just evaluated at x by scipy; derivative() reuses that forward state
        return np.concatenate(comm.allgather(owned(Jhat.derivative())))

    result = scipy.optimize.minimize(
        J_numpy, np.zeros(sum(counts)), jac=dJ_numpy, method="L-BFGS-B",
        options={"maxiter": args.maxiter, "gtol": 1e-8, "ftol": 1e-8},  # as compute_ocd_reduced.py
    )  # fmt: skip
    set_control(result.x)
    n_iterations = result.nit
    converged = result.status == 0
    log(f"L-BFGS-B: {result.message}")
else:
    import moola
    from moola.adaptors import DolfinxPrimalVector

    riesz_map = None  # moola's own L2 or H1 map
    if args.inner_product == "regularization":
        u_, v_ = ufl.TrialFunction(M), ufl.TestFunction(M)
        velocity = ufl.curl if args.velocity_space == "curl" else (lambda f: f)
        R = regularization_form(velocity(u_), velocity(v_))
        R += args.riesz_weight * ufl.inner(velocity(u_), velocity(v_)) / L**2 * ufl.dx
        if args.velocity_space == "curl":
            R += ufl.inner(u_, v_) / L**4 * ufl.dx
        R_matrix = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(args.beta * R))
        R_matrix.assemble()
        R_solver = PETSc.KSP().create(comm)
        R_solver.setOperators(R_matrix)
        R_solver.setErrorIfNotConverged(True)
        if args.riesz_solver == "lu":
            R_solver.setType("preonly")
            R_solver.getPC().setType("lu")
            R_solver.getPC().setFactorSolverType("mumps")
        else:
            R_solver.setType("cg")
            R_solver.setTolerances(rtol=1e-8, max_it=1000)
            R_solver.getPC().setType("hypre")
        t_setup = time.perf_counter()
        R_solver.setUp()
        log(f"Riesz map ({args.riesz_solver}): {M.dofmap.index_map.size_global} dofs, "
            f"set up in {time.perf_counter() - t_setup:.1f} s")  # fmt: skip

        class RieszMap:  # the interface moola's DolfinxVector expects
            def primal_map(self, x, b):  # x = R^-1 b
                R_solver.solve(b.petsc_vec, x.petsc_vec)
                x.scatter_forward()

            def dual_map(self, x):  # R x
                y = dolfinx.la.vector(M.dofmap.index_map, M.dofmap.index_map_bs)
                R_matrix.mult(x.petsc_vec, y.petsc_vec)
                y.scatter_forward()
                return y

        riesz_map = RieszMap()

    # pyadjoint caches J and dJ by hash(control), and moola hashes a vector by its identity. Each
    # line search starts from a copy of the current point, so without this J and dJ were computed
    # again there: one extra forward and adjoint solve per iteration. Hash by value instead, on all
    # ranks so that they all take the same branch. (On moola's class itself: its axpy needs both
    # vectors to be of the same class, so a subclass does not work.)
    def hash_by_value(vector):
        digest = hashlib.blake2b(owned(vector.data).tobytes(), digest_size=16).digest()
        return hash(tuple(comm.allgather(digest)))

    DolfinxPrimalVector.__hash__ = hash_by_value

    solution = moola.BFGS(
        pyadjoint.MoolaOptimizationProblem(Jhat),
        DolfinxPrimalVector(dolfinx_adjoint.Function(M), inner_product=args.inner_product, riesz_map=riesz_map),
        options={"maxiter": args.maxiter, "jtol": 0, "rjtol": 0, "gtol": 0, "rgtol": 0, "mem_lim": 10, "display": 2},
    ).solve()
    m_opt.x.array[:] = solution["control"].data.x.array
    n_iterations = solution["iteration"]
    converged = n_iterations < args.maxiter

t_opt = time.perf_counter() - t_start

# ---------------------------------------------------------------------------------------------
# Evaluation against the reference velocity, on the whole brain and where the tracer is
# ---------------------------------------------------------------------------------------------
with pyadjoint.stop_annotating():
    log(f"\n{args.optimizer} L-BFGS: {n_iterations} iterations, {t_opt:.1f} s")

    def relative_misfit():  # of the c(t2) from the last tape replay
        return norm(owned(c.block_variable.saved_output) - owned(c_obs[args.t2])) / norm(owned(c_obs[args.t2]))

    J_true = float(Jhat(m_true))
    misfit_true = relative_misfit()
    J_opt = float(Jhat(m_opt))  # replayed last, so the tape now holds the state at m_opt
    rel_misfit = relative_misfit()
    log(f"J(phi_opt) = {J_opt:.4e}   vs   J(phi_true) = {J_true:.4e}")
    log(f"misfit ||c - c_obs(t2)|| / ||c_obs(t2)|| (dof vectors) = {rel_misfit:.3e}, "
        f"at phi_true {misfit_true:.3e} (model error: the discrepancy principle aims for this)")  # fmt: skip
    c_opt = dolfinx.fem.Function(V, name="c_opt")  # c(t2) at m_opt
    c_opt.x.array[:] = c.block_variable.saved_output.x.array
    if args.velocity_space == "CG":
        phi_opt = m_opt
    elif args.velocity_space == "curl":  # curl of NCE_k lies in NCF_k: the interpolation is exact
        phi_opt = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("RTCF", args.curl_degree)), name="phi_opt")
        points = phi_opt.function_space.element.interpolation_points
        phi_opt.interpolate(dolfinx.fem.Expression(ufl.curl(m_opt), points))
    else:
        phi_opt = projected.block_variable.saved_output.sub(0).collapse()
    phi_opt_Q1 = dolfinx.fem.Function(Q, name="phi_opt")  # for pictures only
    phi_opt_Q1.interpolate(phi_opt)
    n_factorizations = PETSc.Log.Event("MatLUFactorNum").getPerfInfo()["count"]
    log(f"LU factorizations: {n_factorizations} ({args.n_steps} steps per solve, reuse={not args.no_lu_reuse})")

    # For ParaView (VTXWriter): fields in discontinuous Q1. A BDM_1 field on hexahedra is not exactly
    # in DG Q1 (nor is NCF_2), so this is an interpolation, for viewing only. Velocities in um/s.
    um_per_s = 1e3 / 60  # mm/min -> um/s
    args.output.mkdir(parents=True, exist_ok=True)
    DG_vector = dolfinx.fem.functionspace(mesh, ("Discontinuous Lagrange", 1, (3,)))
    DG_scalar = dolfinx.fem.functionspace(mesh, ("Discontinuous Lagrange", 1))
    vtx_fields = []
    for space, f, name, scale in [
        (DG_vector, phi_true, "phi_true", um_per_s),
        (DG_vector, phi_opt, "phi_opt", um_per_s),
        (DG_scalar, c_obs[args.t1], "c_obs_t1", 1.0),
        (DG_scalar, c_obs[args.t2], "c_obs_t2", 1.0),
        (DG_scalar, c_opt, "c_opt", 1.0),
    ]:
        g = dolfinx.fem.Function(space, name=name)
        g.interpolate(f)
        g.x.array[:] *= scale
        vtx_fields.append(g)
    for path, group in [(args.output / "phi.bp", vtx_fields[:2]), (args.output / "c.bp", vtx_fields[2:])]:
        with dolfinx.io.VTXWriter(comm, path, group, engine="BP4") as vtx:
            vtx.write(0.0)

    def gather(f):
        """Coordinates and values of f's owned dofs, from all ranks, on rank 0, sorted by coordinate
        (so that fields from different spaces line up). None on other ranks."""
        space = f.function_space
        n = space.dofmap.index_map.size_local
        x = comm.gather(space.tabulate_dof_coordinates()[:n], root=0)
        values = comm.gather(owned(f).reshape(n, -1), root=0)
        if comm.rank == 0:
            x, values = np.concatenate(x), np.concatenate(values)
            order = np.lexsort(np.round(x, 6).T)
            return x[order], values[order]
        return None, None

    # "Tracer present": the observed concentration exceeded 1% of its maximum at some time in [t1, t2].
    # Elsewhere grad c ~ 0 and the data carry no information about phi.
    c_max = dolfinx.fem.Function(V)
    c_max.x.array[:] = np.max([f.x.array for f in c_obs.values()], axis=0)
    seen = dolfinx.fem.Function(V)
    seen.x.array[:] = c_max.x.array > 0.01 * comm.allreduce(c_max.x.array.max(), op=MPI.MAX)

    # Volume integrals of phi itself (not of a vertex interpolation), so the same on any partition
    def integral(expr):
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(expr * ufl.dx)), op=MPI.SUM)

    def speed(f):
        return ufl.sqrt(ufl.inner(f, f))

    metrics = {"iterations": n_iterations, "converged": converged, "time": t_opt, "beta": args.beta,
               "misfit": rel_misfit, "misfit_true": misfit_true, "mesh": str(args.data)}  # fmt: skip
    for label, weight in [("whole brain", dolfinx.fem.Constant(mesh, 1.0)), ("tracer present", seen)]:
        volume = integral(weight)
        error = np.sqrt(integral(weight * ufl.inner(phi_opt - phi_true, phi_opt - phi_true))
                        / integral(weight * ufl.inner(phi_true, phi_true)))  # fmt: skip
        cosine = integral(weight * ufl.inner(phi_opt, phi_true) / (speed(phi_opt) * speed(phi_true) + 1e-12)) / volume
        fraction = volume / integral(dolfinx.fem.Constant(mesh, 1.0))
        speed_true = integral(weight * speed(phi_true)) / volume * um_per_s
        speed_opt = integral(weight * speed(phi_opt)) / volume * um_per_s
        log(
            f"{label:>15} ({fraction:.0%}): velocity error {error:.3f}, mean speed true {speed_true:.3f} um/s "
            f"recovered {speed_opt:.3f} um/s, mean cos(angle) {cosine:.2f}"
        )
        key = label.replace(" ", "_")
        metrics |= {f"{key}_fraction": fraction, f"{key}_error": error, f"{key}_cosine": cosine,
                    f"{key}_speed_true": speed_true, f"{key}_speed_opt": speed_opt}  # fmt: skip
    log(f"||div phi_opt||_L2 = {np.sqrt(integral(ufl.div(phi_opt) ** 2)):.2e}")

    points, c_t1 = gather(c_obs[args.t1])  # for the picture
    _, c_t2 = gather(c_obs[args.t2])
    _, phi_true_points = gather(phi_true)  # mm/min
    _, phi_opt_points = gather(phi_opt_Q1)

if comm.rank == 0:
    # A mid-height slice through the voxel grid
    spacing = np.diff(np.unique(np.round(points[:, 0], 6))).min()
    voxel = np.rint((points - points.min(axis=0)) / spacing).astype(int)
    z = np.unique(voxel[:, 2])[len(np.unique(voxel[:, 2])) // 2]
    on_slice = voxel[:, 2] == z
    shape = voxel.max(axis=0)[:2] + 1
    fields = [
        (c_t1[:, 0], f"c_obs(t={args.t1})", None),
        (c_t2[:, 0], f"c_obs(t={args.t2})", None),
        (np.linalg.norm(phi_true_points, axis=1) * um_per_s, "|phi_true| (um/s)", "log"),
        (np.linalg.norm(phi_opt_points, axis=1) * um_per_s, "|phi recovered| (um/s)", "log"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), constrained_layout=True)
    for ax, (values, title, scale) in zip(axes, fields):
        image = np.full(shape, np.nan)
        image[voxel[on_slice, 0], voxel[on_slice, 1]] = values[on_slice]
        if scale == "log":
            image = np.where(image > 0, image, np.nan)
        im = ax.imshow(image.T, origin="lower", norm=scale)
        fig.colorbar(im, ax=ax)
        ax.set_title(f"{title}, z = {z}")
    fig.savefig(args.output / "slice.png", dpi=110)
    np.savez(args.output / "slice.npz", shape=shape, voxel=voxel[on_slice, :2], z=z,
             c_t1=c_t1[on_slice, 0], c_t2=c_t2[on_slice, 0], speed_true=fields[2][0][on_slice],
             speed_opt=fields[3][0][on_slice], **metrics)  # fmt: skip
    print(f"wrote {args.output}/phi.bp, c.bp, slice.png and slice.npz (metrics and the slice)")
