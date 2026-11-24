"""Check tau in the original velocity inversion: braintransport/optimal_velocity/compute_ocd_reduced.py.

Two independent checks, both run on the original repository's own code and data:

1. Units (ufl-units). The original variational form is rebuilt term by term with units attached.
   The form is dimensionally consistent, so a dimension check alone cannot see a mix of hours and
   seconds. What ufl-units can do is reduce every quantity to the units the code computes in
   (mm and hours) and give the dimensionless groups of the form. That shows which numbers the form
   must hold, and how far the numbers the code holds are from them.

2. Calendar arithmetic (no units involved). The original find_image_pair() and the line computing
   tau are executed verbatim on the image times in the repository's results/times_per_patient.csv.

Run:  git clone https://github.com/bzapf/braintransport  (checked at commit 870c7ee)
      pixi run python literature/check_original_tau.py path/to/braintransport
"""

import argparse
import ast
import csv
import datetime
import logging
import os
import pathlib
import sys
import warnings

import basix.ufl
import sympy.physics.units as syu
import ufl

import ufl_units
from ufl_units import Quantity

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("braintransport", type=pathlib.Path, help="path to a clone of bzapf/braintransport")
args = parser.parse_args()
source_file = args.braintransport / "optimal_velocity" / "compute_ocd_reduced.py"
source = source_file.read_text()

logging.basicConfig(format="%(message)s", stream=sys.stdout)
logging.getLogger("ufl_units").setLevel(logging.INFO)

# =============================================================================================
# 1. Units of the original form
# =============================================================================================
print("=" * 100 + "\n1. Units of the form in compute_ocd_reduced.py\n" + "=" * 100)

# The form, verbatim from compute_ocd_reduced.py (diffusion() is from compute_ocdr.py):
#     F = (1.0/tau*(c - c_)*d + div(c*phi)*d)*dx() + diffusion(D, c, d)
#     diffusion(D, c, d) = inner(Di*grad(c), grad(d))*dx(i)         with Di = Dstar * MD_i
# and the numbers fed into it:
#     tau = dt.seconds/(60*60)  # Compute rate in hours
#     D_H20 = 0.001049 # mm^2      D_gad = 0.000130 # mm^2      Dstar = D_gad/D_H20
#     D1.vector()[:] = Dstar * 0.00092582074369026 # Diffusion coefficient in gray matter
# The mesh is in mm (FreeSurfer), and phi is reported in "mm/h" (postprocess_phi.py,
# plot_ocd_averages.py), so the code computes in mm and hours.
assert "F = (1.0/tau*(c - c_)*d + div(c*phi)*d)*dx() + diffusion(D, c, d)" in source
assert "tau = dt.seconds/(60*60) # Compute rate in hours" in source
assert "Dstar * 0.00092582074369026" in source

# A unit system with the code's base units, so that a Quantity's factor is the number the code
# must hold for it (see the ufl-units README, "Binding values").
code_units = syu.UnitSystem(
    base_units=[syu.millimeter, syu.hour, syu.mole],
    dimension_system=syu.DimensionSystem(base_dims=[syu.length, syu.time, syu.amount_of_substance]),
    name="mm_h",
)

mesh = ufl.Mesh(basix.ufl.element("P", "tetrahedron", 1, shape=(3,)))
C = ufl.FunctionSpace(mesh, basix.ufl.element("P", "tetrahedron", 1))
Q = ufl.FunctionSpace(mesh, basix.ufl.element("P", "tetrahedron", 1, shape=(3,)))
c, d = ufl.TrialFunction(C), ufl.TestFunction(C)
c_, phi = ufl.Coefficient(C), ufl.Coefficient(Q)

Dstar = 0.000130 / 0.001049  # ratio of two diffusivities: dimensionless, stays a number
tau_hours = 18.0  # a typical 6h -> 24h image pair


def analyse(MD_unit, label):
    """Build the original form with MD read in MD_unit, and print its dimensionless groups."""
    l_ref = Quantity(mesh, 1.0, syu.millimeter, "l_ref", unit_system=code_units)  # mesh unit
    c_ref = Quantity(mesh, 1.0, syu.mol / syu.m**3, "c_ref", unit_system=code_units)  # mmol/L
    phi_ref = Quantity(mesh, 1.0, syu.millimeter / syu.hour, "phi_ref", unit_system=code_units)
    tau = Quantity(mesh, tau_hours, syu.hour, "tau", unit_system=code_units)
    MD = Quantity(mesh, 0.00092582074369026, MD_unit, "MD", unit_system=code_units)

    terms = {
        "time derivative": 1.0 / tau * (c - c_) * d * ufl.dx,
        "advection": ufl.div(c * phi) * d * ufl.dx,
        "diffusion": ufl.inner(Dstar * MD * ufl.grad(c), ufl.grad(d)) * ufl.dx,
    }
    mapping = {mesh: l_ref, c: c_ref * c, c_: c_ref * c_, d: c_ref * d, phi: phi_ref * phi}
    quantities = [l_ref, tau, c_ref, phi_ref, MD]

    print(f"\n--- {label} ---")
    dimension = ufl_units.get_dimension(sum(terms.values(), ufl.Form([])), quantities, mapping=mapping)
    print(f"All three terms have dimension {dimension}: consistent.")
    print(f"MD as a number in the code's mm^2/h: {MD.factor:.6g}   (the code holds 0.000925821)")
    terms = ufl_units.factorize(terms, quantities, mapping=mapping)
    ufl_units.normalize(terms, "time derivative", quantities)  # logs the table of factors
    return float(Dstar * MD.factor * tau.factor / l_ref.factor**2)


# MD is a DTI mean diffusivity of brain water. The same three constants are used with time in
# seconds in diffusion_reaction_simulations/optimal_ra.py (which asserts T > 3600 s), and brain
# water diffuses at ~1e-3 mm^2/s, i.e. ~3.6 mm^2/h.
fourier_intended = analyse(syu.millimeter**2 / syu.second, "As intended: MD in mm^2/s")
# The code puts the raw number into a form whose time unit is the hour.
fourier_coded = analyse(syu.millimeter**2 / syu.hour, "As coded: the same number, read in the code's mm^2/h")

print(f"\nDiffusion / time-derivative group D* tau / l_ref^2 over tau = {tau_hours:g} h:")
print(f"  intended {fourier_intended:.4g},  coded {fourier_coded:.4g},  ratio {fourier_intended / fourier_coded:.0f}")
print(f"  diffusion length sqrt(4 D* tau): intended {(4 * fourier_intended) ** 0.5:.2f} mm, "
      f"coded {(4 * fourier_coded) ** 0.5:.3f} mm")  # fmt: skip

# =============================================================================================
# 2. tau from the image times
# =============================================================================================
print("\n" + "=" * 100 + "\n2. tau = dt.seconds/(60*60) on the repository's own image times\n" + "=" * 100)

# Execute find_image_pair() and the tau line exactly as written in compute_ocd_reduced.py
with warnings.catch_warnings():  # the original has strings like "\\max c", invalid escapes
    warnings.simplefilter("ignore", SyntaxWarning)
    tree = ast.parse(source)
functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
namespace = {"datetime": datetime, "os": os, "info": lambda *a: None}
exec(ast.get_source_segment(source, functions["find_image_pair"]), namespace)
tau_line = next(
    ast.get_source_segment(source, node)
    for node in ast.walk(functions["read_image_pair"])
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "tau"
)
print(f"Executing find_image_pair() and `{tau_line}` from {source_file.name}\n")


def find_image_pair(filenames, key):
    try:
        return namespace["find_image_pair"](filenames, key)
    except (SystemExit, UnboundLocalError):  # the original calls exit() when no pair is found
        return None


# Image times in hours since the first scan, written by misc.py with dt.total_seconds()/3600.
# Turn them back into the original "YYYYMMDD_HHMMSS_*.mgz" filenames (any start date gives the same tau).
start = datetime.datetime(2021, 1, 4, 8, 0, 0)
print(f"{'subject':>7} {'pair':>4}  {'t1 (h)':>7} {'t2 (h)':>7}  {'t2 - t1 (h)':>11}  {'tau in code (h)':>15}")
wrong = []
with open(args.braintransport / "optimal_velocity" / "results" / "times_per_patient.csv") as f:
    for row in csv.reader(f):
        if len(row) < 2:
            continue
        subject, hours = row[0], [float(h) for h in row[1:]]
        stamps = [start + datetime.timedelta(seconds=round(h * 3600)) for h in hours]
        filenames = [s.strftime("%Y%m%d_%H%M%S_image.mgz") for s in stamps]
        for key in ["0h", "6h", "24h"]:
            pair = find_image_pair(filenames, key)
            if pair is None:
                continue
            _, _, dt = pair
            tau = eval(tau_line.split("=", 1)[1])  # the original right-hand side, with this dt
            t1 = hours[filenames.index(pair[0])]
            t2 = t1 + dt.total_seconds() / 3600
            flag = "  <-- wrong" if abs(tau - dt.total_seconds() / 3600) > 1e-9 else ""
            if flag:
                wrong.append((subject, key))
            print(f"{subject:>7} {key:>4}  {t1:7.2f} {t2:7.2f}  {dt.total_seconds() / 3600:11.2f}  {tau:15.2f}{flag}")

print(f"\n{len(wrong)} image pairs get a wrong tau, all with t2 - t1 >= 24 h: {wrong}")
print("timedelta.seconds is the seconds part of the interval only (0..86399); whole days are in .days.")

# =============================================================================================
# 3. Did the published runs use these tau? Compare with the published 24-48 h speeds
# =============================================================================================
print("\n" + "=" * 100 + "\n3. Published brain-wide speeds, 24-48 h (results/ocd_averages_24h.py)\n" + "=" * 100)

# The file is `phi_averages_24h = OrderedDict([(subject, [brain, gray, white, stem]), ...])` in mm/h
averages_source = (args.braintransport / "optimal_velocity" / "results" / "ocd_averages_24h.py").read_text()
call = next(node for node in ast.walk(ast.parse(averages_source)) if isinstance(node, ast.Call))
speeds = {subject: values[0] * 1000 / 60 for subject, values in ast.literal_eval(call.args[0])}  # um/min

# plot_ocd_averages.py, which makes the paper's Fig. 5E, drops these subjects at 24-48 h
plot_source = (args.braintransport / "optimal_velocity" / "plot_ocd_averages.py").read_text()
excluded = ast.literal_eval(plot_source.split("excludes = ", 1)[1].split("\n", 1)[0])

wrong_24h = {subject.zfill(3) for subject, key in wrong if key == "24h"}
print(f"{'rank':>4} {'subject':>7} {'speed (um/min)':>14}")
for rank, (subject, speed) in enumerate(sorted(speeds.items(), key=lambda item: -item[1]), start=1):
    notes = ("wrong tau" if subject in wrong_24h else "") + (", excluded from paper" if subject in excluded else "")
    print(f"{rank:>4} {subject:>7} {speed:14.2f}  {notes.strip(', ')}")
print(f"\nThe {len(wrong_24h)} subjects with a wrong tau are the {len(wrong_24h)} fastest of {len(speeds)}, "
      f"and the shorter their wrong tau, the faster. plot_ocd_averages.py excludes {excluded}.")  # fmt: skip
