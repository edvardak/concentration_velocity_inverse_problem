"""Dimensionless groups of the velocity inversion (Vinje et al. 2023, eq. 1 and 3), for the paper's
human data and for the C2V_brain dataset.

The groups are found as in sumfem (github.com/scientificcomputing/sumfem,
src/sumfem/symbolic/units.py, MIT): with ufl-units, from the semi-discrete equation, whose time
derivative is measured against a reference time t_ref, by the method of repeating variables. The
function repeating_groups() below is sumfem's _repeating_groups(), copied.

    storage + diffusion + advection:   c/t_ref v  +  D grad c . grad v  +  div(c phi) v

With the length L, the concentration scale c_ref and D as repeating quantities, the groups are
    Pe = U L / D          advection over diffusion, U the velocity scale
    Fo = D t_ref / L^2    diffusion over the reference time
Taking L = h (mesh size) and t_ref = dt gives the cell Peclet and the step Fourier numbers, which
decide whether a plain Galerkin discretization (as in the paper) resolves the transport.

The H1 regularization of eq. (3), ||phi||^2 + ||grad phi||^2, adds terms of different dimension:
ufl-units rejects it below. It is only defined once a length unit is fixed, so beta's meaning
depends on the units of the mesh (mm in the paper).

Run:  pixi run python literature/pi_groups.py
"""

import basix.ufl
import numpy as np
import sympy
import sympy.physics.units as syu
import ufl
import ufl_units
from ufl_units import InconsistentDimensions, Quantity


def repeating_groups(by_symbol, symbols):
    """The groups of each other quantity with the repeating ones (copied from sumfem).

    Each group is ``q_j prod(r_i ** a_i)``, with the exponents ``a`` solving
    ``D_r a = -d_j`` for the dimension matrix ``D_r`` of the repeating
    quantities and the dimensions ``d_j`` of ``q_j``.

    Returns:
        The quantities, the repeating ones first, and the exponents of each
        group in that order.
    """
    others = [s for s in by_symbol if s not in symbols]
    quantities = [by_symbol[s] for s in symbols + others]
    matrix, _ = ufl_units.dimension_matrix(quantities)
    count = len(symbols)
    repeating = matrix[:, :count]
    assert repeating.rank() == count, f"{symbols} are not dimensionally independent"
    assert repeating.rank() == matrix.rank(), f"{symbols} do not make up the dimensions of the others"
    exponents = []
    for j in range(count, len(quantities)):
        solution, _ = repeating.gauss_jordan_solve(-matrix[:, j])
        group = [sympy.nsimplify(e) for e in solution] + [sympy.Integer(0)] * len(others)
        group[j] = sympy.Integer(1)
        exponents.append(group)
    return quantities, exponents


def pi_groups(L, h, U, D, t_ref, dt, label):
    """Print Pe, Fo on the domain scale (L, t_ref) and on the discretization scale (h, dt)."""
    mesh = ufl.Mesh(basix.ufl.element("P", "tetrahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(mesh, basix.ufl.element("P", "tetrahedron", 1))
    Q = ufl.FunctionSpace(mesh, basix.ufl.element("P", "tetrahedron", 1, shape=(3,)))
    c, v, phi = ufl.TrialFunction(V), ufl.TestFunction(V), ufl.Coefficient(Q)

    print(f"\n=== {label}")
    for length, time, scale in [(L, t_ref, "domain"), (h, dt, "discretization")]:
        q = {
            "L": Quantity(mesh, length[0], length[1], "L"),
            "c_ref": Quantity(mesh, 1.0, syu.mol / syu.m**3, "c_ref"),
            "D": Quantity(mesh, D[0], D[1], "D"),
            "U": Quantity(mesh, U[0], U[1], "U"),
            "t_ref": Quantity(mesh, time[0], time[1], "t_ref"),
        }
        residual = (
            c / q["t_ref"] * v * ufl.dx  # semi-discrete storage, measured against t_ref
            + ufl.inner(q["D"] * ufl.grad(c), ufl.grad(v)) * ufl.dx
            + ufl.div(c * phi) * v * ufl.dx
        )
        mapping = {mesh: q["L"], c: q["c_ref"] * c, v: q["c_ref"] * v, phi: q["U"] * phi}
        quantities = ufl_units.collect_quantities(residual, mapping=mapping)
        ufl_units.get_dimension(residual, quantities, mapping=mapping)  # raises if inconsistent
        by_symbol = {str(quantity.symbol): quantity for quantity in quantities}
        quantities, exponents = repeating_groups(by_symbol, ["L", "c_ref", "D"])
        for group in exponents:
            expression = sympy.Mul(*[qq.symbol**e for qq, e in zip(quantities, group) if e != 0])
            value = np.prod([float(qq.factor) ** float(e) for qq, e in zip(quantities, group)])
            print(f"  {scale:>14}: {expression!s:>16} = {value:10.4g}")


mm, um, minute, hour, second = syu.millimeter, syu.micrometer, syu.minute, syu.hour, syu.second
D_paper = 0.000130 / 0.001049 * 0.00092582074369026  # mm^2/s, gray matter (braintransport)
for U_um_min in [1.0, 8.0]:
    pi_groups(L=(100.0, mm), h=(5.0, mm), U=(U_um_min, um / minute), D=(D_paper, mm**2 / second),
              t_ref=(18.0, hour), dt=(18.0, hour),
              label=f"paper, |phi| = {U_um_min:g} um/min, D* as intended, one step over 18 h")  # fmt: skip
    pi_groups(L=(100.0, mm), h=(5.0, mm), U=(U_um_min, um / minute), D=(D_paper, mm**2 / hour),
              t_ref=(18.0, hour), dt=(18.0, hour),
              label=f"paper, |phi| = {U_um_min:g} um/min, D* as coded (mm^2/s read as mm^2/h)")  # fmt: skip
for name, U_um_s in [("median", 0.805), ("mean", 3.427), ("95th percentile", 15.91), ("max", 526.1)]:
    pi_groups(L=(10.0, mm), h=(0.1, mm), U=(U_um_s, um / second), D=(2.4e-10, syu.m**2 / second),
              t_ref=(25.0, minute), dt=(25.0 / 16, minute),
              label=f"C2V_brain, {name} |u| = {U_um_s:g} um/s, t2 - t1 = 25 min in 16 steps")  # fmt: skip

# The H1 regularization of eq. (3)
mesh = ufl.Mesh(basix.ufl.element("P", "tetrahedron", 1, shape=(3,)))
phi = ufl.Coefficient(ufl.FunctionSpace(mesh, basix.ufl.element("P", "tetrahedron", 1, shape=(3,))))
L, U = Quantity(mesh, 1.0, mm, "L"), Quantity(mesh, 1.0, mm / hour, "U")
beta = Quantity(mesh, 1e-4, None, "beta")  # the paper gives beta as a bare number
regularization = beta * (ufl.inner(phi, phi) + ufl.inner(ufl.grad(phi), ufl.grad(phi))) * ufl.dx
print("\n=== H1 regularization of eq. (3): beta (||phi||^2 + ||grad phi||^2)")
try:
    mapping = {mesh: L, phi: U * phi}
    ufl_units.get_dimension(
        regularization, ufl_units.collect_quantities(regularization, mapping=mapping), mapping=mapping
    )
except InconsistentDimensions as error:
    print(f"  rejected: {error}")
