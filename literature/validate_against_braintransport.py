"""Run the original velocity inversion on the synthetic case of src/invert_velocity_paper.py, and compare.

The original is compute_ocd_reduced() from braintransport/optimal_velocity/compute_ocd_reduced.py
(legacy FEniCS 2019 + dolfin-adjoint), imported and called unchanged. It takes one backward Euler
step over tau, so the port is run with --n-steps 1 for the comparison:

    pixi run python src/invert_velocity_paper.py --n-steps 1 --maxiter 80 \
        --output results/validation/synthetic_1step --export results/validation/synthetic_1step.npz
    pixi run -e legacy python literature/validate_against_braintransport.py path/to/braintransport \
        results/validation/synthetic_1step.npz

Both use the same mesh (a 'right'-diagonal rectangle) and the same data, mapped between the two
codes by vertex coordinates. D is passed in mm^2/h, i.e. without the unit slip of the original
(see literature/check_original_tau.py), so that both solve the same equations.
"""

import argparse
import csv
import pathlib
import sys
import tempfile

import numpy as np
from dolfin import FunctionSpace, MeshFunction, Point, VectorFunctionSpace, assemble, cells, dx, inner

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("braintransport", type=pathlib.Path, help="path to a clone of bzapf/braintransport")
parser.add_argument("export", type=pathlib.Path, help=".npz written by src/invert_velocity_paper.py --export")
args = parser.parse_args()

sys.path.insert(0, str(args.braintransport / "optimal_velocity"))
from compute_ocd_reduced import compute_ocd_reduced  # noqa: E402
from dolfin_adjoint import Function, RectangleMesh  # noqa: E402  (the original works on dolfin-adjoint types)

port = np.load(args.export)
assert int(port["n_steps"]) == 1, "the original takes one time step: export with --n-steps 1"
assert str(port["velocity_space"]) == "CG", "the original uses vector P1: export from src/invert_velocity_paper.py"
L, n = float(port["L"]), int(port["cells"])

# ---------------------------------------------------------------------------------------------
# The port's data on the legacy mesh, matched by vertex coordinates
# ---------------------------------------------------------------------------------------------
mesh = RectangleMesh(Point(0.0, 0.0), Point(L, L), n, n, "right")
C = FunctionSpace(mesh, "CG", 1)
Q = VectorFunctionSpace(mesh, "CG", 1)


def key(points):
    return [tuple(p) for p in np.round(points, 8)]


def from_port(space, points, values):
    """A legacy Function with the port's values, matched by dof coordinates."""
    f = Function(space)
    index = {k: i for i, k in enumerate(key(points))}
    num_components = values.size // len(points)
    coordinates = space.tabulate_dof_coordinates()
    if num_components == 1:
        order = [index[k] for k in key(coordinates)]
        f.vector().set_local(values[order])
    else:  # legacy vector dofs come one component at a time, each with its own coordinate
        local = np.empty(len(coordinates))
        for component in range(num_components):
            dofs = space.sub(component).dofmap().dofs()
            order = [index[k] for k in key(coordinates[dofs])]
            local[dofs] = values.reshape(-1, num_components)[order, component]
        f.vector().set_local(local)
    f.vector().apply("insert")
    return f


c0 = from_port(C, port["x"], port["c_mri1"])
c1 = from_port(C, port["x"], port["c_mri2"])
phi_port = from_port(Q, port["xq"], port["phi_opt"])
phi_true = from_port(Q, port["xq"], port["phi_true"])

# ---------------------------------------------------------------------------------------------
# The original, unchanged. Its regularization weight is called alpha; the paper calls it beta.
# D goes in as the original's run scripts pass it, per subdomain: ((D1, D2, ...), subdomains).
# (Its branch for a single D raises UnboundLocalError: dx is assigned only in the other branch.)
# ---------------------------------------------------------------------------------------------
# The port's regions: gray matter (1) within cortex_width of the boundary, white matter (2) inside,
# decided by cell midpoint as in src/invert_velocity.py
subdomains = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)
for cell in cells(mesh):
    p = cell.midpoint()
    subdomains[cell] = 1 if min(p.x(), L - p.x(), p.y(), L - p.y()) < float(port["cortex_width"]) else 2
D_regions = []
for value in port["D"]:  # as the original's no-DTI branch builds D1, D2, D3
    Di = Function(FunctionSpace(mesh, "DG", 0))
    Di.vector()[:] = float(value)
    D_regions.append(Di)
D = (tuple(D_regions), subdomains)
results_dir = pathlib.Path(tempfile.mkdtemp(prefix="braintransport_"))
with open(results_dir / "counter.csv", "w") as f:  # the original's callback expects this file
    csv.writer(f).writerow((0,))
c_orig, phi_orig = compute_ocd_reduced(c0, c1, float(port["tau"]), D, float(port["beta"]), str(results_dir))
with open(results_dir / "opts" / "optimization_values.csv") as f:
    evaluations = list(csv.reader(f))

# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------
J_values = [float(row[0]) for row in evaluations if row and row[0] != "j"]
J_orig = 0.5 * assemble((c_orig - c1) ** 2 * dx) + 0.5 * float(port["beta"]) * assemble(
    (inner(phi_orig, phi_orig) + inner(phi_orig.dx(0), phi_orig.dx(0)) + inner(phi_orig.dx(1), phi_orig.dx(1))) * dx
)


def l2(f):
    return np.sqrt(assemble(inner(f, f) * dx))


print("\n" + "=" * 80)
print(f"{'':32} {'original':>14} {'port':>14}")
print(f"{'J(phi = 0)':32} {J_values[0]:14.8e} {float(port['J_zero']):14.8e}")
print(f"{'J(phi_opt)':32} {J_orig:14.8e} {float(port['J_opt']):14.8e}")
print(f"{'functional evaluations / its':32} {len(J_values):14d} {int(port['iterations']):14d} (iterations)")
print(f"{'||phi_opt - phi_true|| / ||phi_true||':32} {l2(phi_orig - phi_true) / l2(phi_true):14.4f} "
      f"{l2(phi_port - phi_true) / l2(phi_true):14.4f}")  # fmt: skip
print(f"||phi_opt(original) - phi_opt(port)|| / ||phi_opt(port)|| = {l2(phi_orig - phi_port) / l2(phi_port):.3e}")
