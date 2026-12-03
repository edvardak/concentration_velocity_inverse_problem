"""Figures and LaTeX tables for note/note.tex (written to note/figures/), from the runs below (each writes .npz files).

Synthetic, beta x grid, H1 seminorm (results/synthetic/beta_grid):
    pixi run python src/invert_velocity.py --cells N --beta B \
        --output results/synthetic/beta_grid/nN_betaB --export results/synthetic/beta_grid/nN_betaB.npz
Synthetic, the paper's full H1 norm (results/synthetic/full_H1):
    pixi run python src/invert_velocity.py --regularization H1 --beta B \
        --output results/synthetic/full_H1/n48_betaB --export results/synthetic/full_H1/n48_betaB.npz
Synthetic, moola with the H1 Riesz map, 200 iterations (results/synthetic/moola):
    pixi run python src/invert_velocity.py --optimizer moola --inner-product H1 --cells N --maxiter 200 \
        --output results/synthetic/moola/nN_beta1e-2 --export results/synthetic/moola/nN_beta1e-2.npz
Synthetic, phi = curl psi, moola with the regularization's inner product, 200 iterations (results/synthetic/curl):
    pixi run python src/invert_velocity.py --velocity-space curl --optimizer moola --inner-product regularization \
        --cells N --maxiter 200 --output results/synthetic/curl/nN_beta1e-2 \
        --export results/synthetic/curl/nN_beta1e-2.npz
The same with the weight W of the Riesz map's L2 term, 40 iterations, N = 24, 96 (results/synthetic/riesz_weight):
    pixi run python src/invert_velocity.py --velocity-space curl --optimizer moola --inner-product regularization \
        --riesz-weight W --cells N --maxiter 40 --output results/synthetic/riesz_weight/nN_wW \
        --export results/synthetic/riesz_weight/nN_wW.npz
Synthetic, BDM with the regularization's inner product on m as Riesz map, 200 iterations (results/synthetic/bdm_riesz):
    pixi run python src/invert_velocity.py --velocity-space BDM --optimizer moola --inner-product regularization \
        --cells N --maxiter 200 --output results/synthetic/bdm_riesz/nN_beta1e-2 \
        --export results/synthetic/bdm_riesz/nN_beta1e-2.npz
C2V_brain at 0.4 mm, clean data (results/c2v/clean/stride4):
    pixi run mpirun -n 2 python src/invert_velocity_c2v.py --data data/C2V_brain/<...>_stride4.vtkhdf --beta B \
        --output results/c2v/clean/stride4/betaB
C2V_brain optimizers at beta = 10 (make c2v-curl c2v-bdm-riesz c2v-02; the commands are in the Makefile):
    0.4 mm: scipy (above), curl + Riesz map (LU), BDM + Riesz map on m (AMG). 0.2 mm: scipy, BDM + map (AMG).
    The 0.2 mm scipy run was stopped by hand after 550 evaluations: only its log is read.

Run:  pixi run python src/make_figures.py
"""

import pathlib
import re

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

out = pathlib.Path("note/figures")
mm_per_h_to_um_per_min = 1000.0 / 60.0
no_date = {"CreationDate": None}  # the same figure gives the same file (no git diff)


def power(b):
    """'1e-3' -> '10^{-3}', '3e-2' -> '3\\cdot 10^{-2}' (LaTeX)"""
    mantissa, exponent = b.split("e")
    return (f"{mantissa}\\cdot " if mantissa != "1" else "") + f"10^{{{int(exponent)}}}"


def noise_level(log):
    """||c_true - c_mri2|| / ||c_mri2||, printed by invert_velocity.py"""
    line = next(s for s in log.read_text().splitlines() if s.startswith("noise"))
    return float(line.split("=")[1].split()[0])


def its(r):
    return f"{int(r['iterations'])}" + ("" if bool(r["converged"]) else r"$^\dagger$")


# ---------------------------------------------------------------------------------------------
# Synthetic: beta x grid (H1 seminorm), and the full H1 norm on 48 x 48
# ---------------------------------------------------------------------------------------------
folder = pathlib.Path("results/synthetic/beta_grid")
grids, betas = [24, 48, 96], ["1e-3", "1e-2", "1e-1"]
runs = {(n, b): np.load(folder / f"n{n}_beta{b}.npz") for n in grids for b in betas}
noise = {n: noise_level(folder / f"n{n}_beta{betas[0]}.log") for n in grids}

lines = [
    r"\begin{tabular}{l" + "rrrr" * len(grids) + "}",
    r"\toprule",
    " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{${n}\times{n}$}}" for n in grids) + r" \\",
    " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(grids))),
    r"$\beta$" + r" & error & speed & misfit & its" * len(grids) + r" \\",
    r"\midrule",
]
for b in betas:
    cells = [
        f"{float(r['velocity_error']):.2f} & {float(r['mean_speed_opt']) * mm_per_h_to_um_per_min:.2f}"
        f" & {float(r['misfit_relative']):.4f} & {its(r)}"
        for r in (runs[n, b] for n in grids)
    ]
    lines.append(f"${power(b)}$ & " + " & ".join(cells) + r" \\")
lines += [
    r"\midrule",
    r"noise & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{noise[n]:.4f}}}" for n in grids) + r" \\",
    r"\bottomrule",
    r"\end{tabular}",
]
(out / "synthetic_beta_grid_table.tex").write_text("\n".join(lines) + "\n")

full = {b: np.load(f"results/synthetic/full_H1/n48_beta{b}.npz") for b in ["1e-4", "1e-3", "1e-2"]}
lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"regularization & $\beta$ & error & speed & misfit & its \\", r"\midrule"]  # fmt: skip


def norm_row(regularization, b, r):
    speed = float(r["mean_speed_opt"]) * mm_per_h_to_um_per_min
    return (f"{regularization} & ${power(b)}$ & {float(r['velocity_error']):.2f} & {speed:.2f} & "
            f"{float(r['misfit_relative']):.4f} & {its(r)} \\\\")  # fmt: skip


lines += [norm_row(r"$\|\varphi\|^2_{H^1}$ (paper)", b, r) for b, r in full.items()]
lines += [norm_row(r"$|\varphi|^2_{H^1}$", b, runs[48, b]) for b in betas]
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "synthetic_norm_table.tex").write_text("\n".join(lines) + "\n")

# Optimizers: iterations until J is within 0.1 % of scipy's converged J (moola logs J per iteration).
# BDM with scipy and with moola's H1 map; curl with the regularization's inner product as Riesz map;
# BDM with that inner product on m (the control, not phi = P m).


def J_history(log):
    """J at iterations 0, 1, ... from a moola log (with MPI each rank prints them: keep one copy)"""
    found = dict(re.findall(r"iteration = (\d+):\s*objective = ([0-9.eE+-]+)", log.read_text()))
    return [float(found[str(k)]) for k in range(len(found))]


def iterations_to(history, J_target):
    k = next((k for k, J in enumerate(history) if J <= J_target), None)
    return f"{k}" if k is not None else f"$>{len(history) - 1}$"


J_star = {n: float(runs[n, "1e-2"]["J_opt"]) for n in grids}  # scipy, BDM, converged
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{iterations} & \multicolumn{4}{c}{error} \\",
         r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
         r"grid & scipy & moola $H^1$ & curl, $R$ & BDM, $R$ & scipy & moola $H^1$ & curl, $R$ & BDM, $R$ \\",
         r"\midrule"]  # fmt: skip
moola_folders = ("moola", "curl", "bdm_riesz")
for n in grids:
    scipy_run = runs[n, "1e-2"]
    moola_runs = [np.load(f"results/synthetic/{d}/n{n}_beta1e-2.npz") for d in moola_folders]
    moola_its = [
        iterations_to(J_history(pathlib.Path(f"results/synthetic/{d}/n{n}_beta1e-2.log")), 1.001 * J_star[n])
        for d in moola_folders
    ]
    errors = [f"{float(r['velocity_error']):.3f}" for r in [scipy_run, *moola_runs]]
    lines.append(f"${n}\\times{n}$ & {its(scipy_run)} & " + " & ".join(moola_its) + " & " + " & ".join(errors)
                 + r" \\")  # fmt: skip
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "synthetic_optimizer_table.tex").write_text("\n".join(lines) + "\n")

# The weight w of the L2 term in the Riesz map R: (J - J*) / J* after k iterations, on 24 x 24 and 96 x 96
weights, weight_grids, checkpoints = ["1e0", "1e2", "1e4", "1e6"], [24, 96], [10, 20, 40]
lines = [r"\begin{tabular}{l" + "rrr" * len(weight_grids) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{${n}\times{n}$}}" for n in weight_grids) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(weight_grids))),
         "$w$" + "".join(f" & $k = {k}$" for k in checkpoints) * len(weight_grids) + r" \\",
         r"\midrule"]  # fmt: skip
for w in weights:
    cells = []
    for n in weight_grids:
        history = J_history(pathlib.Path(f"results/synthetic/riesz_weight/n{n}_w{w}.log"))
        cells += [f"{(history[k] - J_star[n]) / J_star[n]:.3f}" for k in checkpoints]
    lines.append(f"${power(w)}$ & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "synthetic_riesz_weight_table.tex").write_text("\n".join(lines) + "\n")

# |phi| with arrows. Rows: beta. Columns: phi_true, then the recovered phi per grid.
vmax = 4.5  # um/min, above the true peak 4.17
levels = np.linspace(0.0, vmax, 19)
fig, axes = plt.subplots(len(betas), len(grids) + 1, figsize=(10.5, 7.8), constrained_layout=True)


def draw(ax, x, values, title):
    values = values.reshape(len(x), -1)[:, :2] * mm_per_h_to_um_per_min
    tc = ax.tricontourf(x[:, 0], x[:, 1], np.linalg.norm(values, axis=1), levels=levels, cmap="Blues", extend="max")
    lattice = np.linspace(2.0, 38.0, 12)  # arrows at the same points in every panel
    pick = [np.argmin(np.sum((x - [px, py]) ** 2, axis=1)) for px in lattice for py in lattice]
    ax.quiver(x[pick, 0], x[pick, 1], values[pick, 0], values[pick, 1], color="#1a1a1a", width=0.004, scale=60)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return tc


for i, b in enumerate(betas):
    reference = runs[grids[-1], b]
    tc = draw(axes[i, 0], reference["xq"], reference["phi_true"], "true" if i == 0 else "")
    axes[i, 0].set_ylabel(rf"$\beta = {power(b)}$", fontsize=10)
    for j, n in enumerate(grids):
        r = runs[n, b]
        draw(axes[i, j + 1], r["xq"], r["phi_opt"], f"{n} x {n}, error {float(r['velocity_error']):.2f}")
fig.colorbar(tc, ax=axes, shrink=0.6, label="|phi| (um/min)", ticks=np.arange(0, vmax + 0.01, 1.0))
fig.savefig(out / "synthetic_beta_grid.pdf", metadata=no_date)
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# C2V_brain at 0.4 mm: beta sweep
# ---------------------------------------------------------------------------------------------
folder = pathlib.Path("results/c2v/clean/stride4")
c2v_betas = ["1e-3", "1e-2", "1e-1", "1e0", "3e0", "1e1"]
c2v = {b: np.load(folder / f"beta{b}" / "slice.npz") for b in c2v_betas}
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"$\beta$ & its & misfit & error & $\overline{\cos}$ & speed (true) \\", r"\midrule"]  # fmt: skip
for b, r in c2v.items():
    lines.append(
        f"${power(b)}$ & {its(r)} & {float(r['misfit']):.3f} & {float(r['whole_brain_error']):.2f} & "
        f"{float(r['whole_brain_cosine']):.2f} & {float(r['whole_brain_speed_opt']):.2f} "
        f"({float(r['whole_brain_speed_true']):.2f}) \\\\"
    )
lines += [r"\midrule", rf"$\varphi_\text{{true}}$ & & {float(c2v[c2v_betas[0]]['misfit_true']):.3f} & & & \\",
          r"\bottomrule", r"\end{tabular}"]  # fmt: skip
(out / "c2v_stride4_table.tex").write_text("\n".join(lines) + "\n")

# Optimizers at beta = 10: steps until J is within 20, 10, 5, 1 % of J* (the lowest J of scipy + BDM on that
# mesh). A step is one scipy evaluation (one forward and one adjoint solve) or one moola iteration (~1.04 of
# them, plus 3 uses of the Riesz map). Time per step: wall time / steps (1 rank at 0.4 mm; 3 at 0.2 mm, two
# runs at once).


def scipy_history(log):
    """J and wall time at each evaluation, from 'J = ... (t s)' in a scipy log; the first is J(phi=0)"""
    found = re.findall(r"J = ([0-9.eE+-]+)\s+\((\d+) s\)", log.read_text())
    return [float(J) for J, _ in found], float(found[-1][1])


def moola_time(log):
    return float(re.search(r"moola L-BFGS: \d+ iterations, ([0-9.]+) s", log.read_text()).group(1))


optimizer_runs = [  # mesh, label, folder, optimizer
    ("0.4", "scipy, BDM", "stride4", "scipy"),
    ("0.4", "moola, curl, $R$ (LU)", "stride4_curl", "moola"),
    ("0.4", "moola, BDM, $R$ (AMG)", "stride4_bdm_riesz", "moola"),
    ("0.2", "scipy, BDM", "stride2", "scipy"),
    ("0.2", "moola, BDM, $R$ (AMG)", "stride2_bdm_riesz", "moola"),
]
levels_J = [1.2, 1.1, 1.05, 1.01]
histories, step_times = {}, {}
for _, _, folder, optimizer in optimizer_runs:
    log = pathlib.Path(f"results/c2v/clean/{folder}/beta1e1.log")
    if optimizer == "scipy":
        histories[folder], wall = scipy_history(log)
    else:
        histories[folder], wall = J_history(log), moola_time(log)
    step_times[folder] = wall / (len(histories[folder]) - 1)
J_best = {mesh: min(min(histories[f]) for m, _, f, o in optimizer_runs if m == mesh and o == "scipy")
          for mesh in ("0.4", "0.2")}  # fmt: skip
lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{steps to $J \le$} & & & & \\", r"\cmidrule(lr){3-6}",
         r"mesh & optimizer, map" + "".join(f" & ${q:g}\\,J^*$" for q in levels_J)
         + r" & steps & s/step & $J_\text{end}/J^*$ & error \\", r"\midrule"]  # fmt: skip
for i, (mesh, label, folder, _) in enumerate(optimizer_runs):
    if i > 0 and mesh != optimizer_runs[i - 1][0]:
        lines.append(r"\midrule")
    history = histories[folder]
    result = pathlib.Path(f"results/c2v/clean/{folder}/beta1e1/slice.npz")
    r = np.load(result) if result.exists() else None  # the 0.2 mm scipy run was stopped: no result file
    steps = f"{len(history) - 1}" + ("" if r is not None and bool(r["converged"]) else r"$^\dagger$")
    error = f"{float(r['whole_brain_error']):.3f}" if r is not None else "--"
    lines.append(f"\\SI{{{mesh}}}{{mm}} & {label} & "
                 + " & ".join(iterations_to(history, q * J_best[mesh]) for q in levels_J)
                 + f" & {steps} & {step_times[folder]:.0f} & {history[-1] / J_best[mesh]:.3f}"
                 + f" & {error} \\\\")  # fmt: skip
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "c2v_optimizer_table.tex").write_text("\n".join(lines) + "\n")

# Mid-height slice: c_obs(t1), c_obs(t2), |phi_true|, then |phi| per beta (log colour scale)
first = c2v[c2v_betas[0]]


def image(r, values):
    picture = np.full(tuple(r["shape"]), np.nan)
    picture[r["voxel"][:, 0], r["voxel"][:, 1]] = values
    return picture.T


panels = [(image(first, first["c_t1"]), f"c_obs(t1), max {first['c_t1'].max():.0f}", None),
          (image(first, first["c_t2"]), f"c_obs(t2), max {first['c_t2'].max():.0f}", None),
          (image(first, first["speed_true"]), "|phi_true|", "speed")]  # fmt: skip
panels += [
    (image(r, r["speed_opt"]), f"beta = {b}, error {float(r['whole_brain_error']):.2f}", "speed")
    for b, r in c2v.items()
]
speed_norm = matplotlib.colors.LogNorm(vmin=0.05, vmax=50)  # um/s
fig, axes = plt.subplots(3, 3, figsize=(11, 5.6), constrained_layout=True)
for ax, (picture, title, kind) in zip(axes.flat, panels):
    if kind == "speed":
        im_speed = ax.imshow(picture, origin="lower", norm=speed_norm, cmap="Blues")
    else:  # each concentration on its own scale, white = 0, black = its maximum
        ax.imshow(picture, origin="lower", cmap="Greys")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im_speed, ax=axes, shrink=0.6, label="|phi| (um/s)")
fig.savefig(out / "c2v_stride4_slices.pdf", metadata=no_date)
plt.close(fig)
print(f"wrote figures and tables to {out}/")
