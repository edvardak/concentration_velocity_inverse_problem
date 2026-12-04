"""Solver plumbing shared by invert_velocity.py (2D test case) and invert_velocity_c2v.py (C2V 3D).

Only workarounds and glue live here, no equations: the forward model, the projection, J and the
Riesz map's matrix stay in each script, so each reads as the method. (invert_velocity_paper.py is
standalone and does not use this.)

    LU                    PETSc options: MUMPS LU, factors kept between solves
    owned(f)              the dof values this rank owns
    reduced_functional    pyadjoint's J(m), dropping the kept LU factors whenever m changes
    minimize              moola L-BFGS with our Riesz map (and a fix of moola's vector hash)
"""

import hashlib

import dolfinx
import dolfinx_adjoint
import moola
import pyadjoint
from moola.adaptors import DolfinxPrimalVector

# The transport matrix A(phi) is the same at every time step, so one LU factorization of A (and, in
# the adjoint sweep, of A^T) serves all steps. DOLFINx reassembles A on every solve(), and a changed
# matrix normally makes PETSc refactorize; "ksp_reuse_preconditioner" keeps the factorization
# instead. That is only valid while phi is fixed, so reduced_functional() drops the factors whenever
# the control changes. Also used for the divergence-free projection, whose matrix never changes.
LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
      "ksp_error_if_not_converged": True, "ksp_reuse_preconditioner": True}  # fmt: skip


def owned(f):
    """The dof values this rank owns (the rest of f.x.array are ghosts)."""
    return f.x.array[: f.function_space.dofmap.index_map.size_local * f.function_space.dofmap.index_map_bs]


def drop_lu_factors(ksp, controls):
    """phi changed, so A(phi) did too: discard the stored LU factors; the next solve refactorizes once."""
    A, P = ksp.getOperators()
    ksp.getPC().reset()
    ksp.setOperators(A, P)
    return controls


def reduced_functional(J, m, problem):
    """J as a function of the control m. problem: the time-stepping LinearProblem, whose forward and
    adjoint solvers keep their LU factors (LU above)."""
    return pyadjoint.ReducedFunctional(
        J,
        pyadjoint.Control(m),
        # Every evaluation/derivative may be at a new phi. _get_or_build_adjoint_solver() is private
        # dolfinx-adjoint API: the adjoint KSP shared by all time-step blocks of this problem.
        eval_cb_pre=lambda controls: drop_lu_factors(problem.solver, controls),
        derivative_cb_pre=lambda controls: drop_lu_factors(problem._get_or_build_adjoint_solver().solver, controls),
    )


def minimize(Jhat, M, R_matrix, R_solver, maxiter):
    """L-BFGS (moola) from m = 0 in the inner product (u, v)_R = u^T R v on the control space M.
    R_solver applies R^-1 (any PETSc KSP set up on R_matrix). Runs all maxiter iterations, or fewer
    if J has converged to round-off.
    Returns the minimizer m_opt and the number of iterations."""
    comm = M.mesh.comm

    class RieszMap:  # the interface moola's DolfinxVector expects
        def primal_map(self, x, b):  # x = R^-1 b
            R_solver.solve(b.petsc_vec, x.petsc_vec)
            x.scatter_forward()

        def dual_map(self, x):  # R x
            y = dolfinx.la.vector(M.dofmap.index_map, M.dofmap.index_map_bs)
            R_matrix.mult(x.petsc_vec, y.petsc_vec)
            y.scatter_forward()
            return y

    # pyadjoint caches J and dJ by hash(control), and moola hashes a vector by its identity. Each line
    # search starts from a copy of the current point, so without this J and dJ were computed again
    # there: one extra forward and adjoint solve per iteration. Hash by value instead, on all ranks so
    # that they all take the same branch. (On moola's class itself: its axpy needs both vectors to be
    # of the same class, so a subclass does not work.)
    def hash_by_value(vector):
        digest = hashlib.blake2b(owned(vector.data).tobytes(), digest_size=16).digest()
        return hash(tuple(comm.allgather(digest)))

    DolfinxPrimalVector.__hash__ = hash_by_value

    solver = moola.BFGS(
        pyadjoint.MoolaOptimizationProblem(Jhat),
        DolfinxPrimalVector(dolfinx_adjoint.Function(M), inner_product="regularization", riesz_map=RieszMap()),
        # tolerances 0: run maxiter iterations (moola's stopping tests differ from scipy's)
        options={"maxiter": maxiter, "jtol": 0, "rjtol": 0, "gtol": 0, "rgtol": 0, "mem_lim": 10,
                 "display": 2 if comm.rank == 0 else 0},
    )  # fmt: skip
    # Once J has converged to round-off, moola's line search finds no step that changes J and raises
    # a Warning ("xtol test satisfied"). Then keep the last iterate: solver.data holds it.
    try:
        solver.solve()
    except Warning as warning:
        if comm.rank == 0:
            print(f"moola stopped after {solver.data['iteration']} iterations: {warning} (J converged)", flush=True)
    solution = solver.data
    m_opt = dolfinx_adjoint.Function(M, name="m_opt")
    m_opt.x.array[:] = solution["control"].data.x.array
    return m_opt, solution["iteration"]
