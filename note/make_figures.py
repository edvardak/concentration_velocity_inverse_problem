"""Tables and figures of note/note.tex (written to note/figures/), from the runs of the main method:

    make test     results/main/test/n{24,48,96}_beta1e-2.npz (and .log): synthetic 2D test case
    make c2v      results/main/c2v/clean/stride4/beta1e1/slice.npz (and .log): C2V at 0.4 mm, beta 10

and the beta and noise studies (Makefile: TEST_BETA, TEST_NOISE, C2V_BETA):

    results/main/test/n{24,48,96}_beta{1e-3,1e-2,1e-1}.npz, n48_beta1e0.npz   2D, noise 1 %
    results/main/noise/noise{0.03,0.1}_beta{1e-3,1e-2,1e-1,1e0}.npz           2D, 48 x 48
    results/main/c2v/{clean,gaussian,outlier}/stride4/beta<b>/slice.npz       C2V at 0.4 mm

and Darcy flow with the permeability and the sources as unknowns (not in the Makefile; commands in
experiments_ran.md, 15 and 16):

    results/permeability/closed{,_h1}_n48*.npz          synthetic 2D, closed domain, 48 x 48, one beta
    results/permeability/grid_m<beta_m>_f<beta_f>.npz   the same, separate weights, H1 on f
    results/permeability/c2v/beta1e-3.npz               C2V at 0.4 mm

`make figures` makes the runs if they are missing, then runs this. (The comparisons of the earlier
note are at git tag experiments-2026-12, with their own make_figures.py; see experiments_ran.md.)

Run:  pixi run python note/make_figures.py
"""

import pathlib
import re

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

out = pathlib.Path("note/figures")
out.mkdir(exist_ok=True)
no_date = {"CreationDate": None}  # the same figure gives the same file (no git diff)
mm_per_h_to_um_per_min = 1000.0 / 60.0


def J_history(log):
    """J at iterations 0, 1, ... from a moola log"""
    found = dict(re.findall(r"iteration = (\d+):\s*objective = ([0-9.eE+-]+)", log.read_text()))
    return [float(found[str(k)]) for k in range(len(found))]


def first_line(log, start):
    return next(s for s in log.read_text().splitlines() if s.lstrip().startswith(start))


def iterations_close(log):
    """The first iteration with J within 0.1 % of the final J"""
    history = J_history(log)
    return next(k for k, J in enumerate(history) if J <= 1.001 * history[-1])


def noise_level(log):
    """The relative misfit of the noise-free data, which the discrepancy principle aims for (2D logs)"""
    return float(first_line(log, "noise").split("=")[1].split()[0])


def power(b):
    """'1e-3' -> '10^{-3}', '3e1' -> '3\\cdot 10^{1}', '1e0' -> '1' (LaTeX, math mode)"""
    mantissa, exponent = b.split("e")
    if int(exponent) == 0:
        return mantissa
    return f"10^{{{int(exponent)}}}" if mantissa == "1" else f"{mantissa}\\cdot 10^{{{int(exponent)}}}"


def wall_time(log):
    return float(re.search(r"moola L-BFGS: \d+ iterations, ([0-9.]+) s", log.read_text()).group(1))


# ---------------------------------------------------------------------------------------------
# Synthetic 2D test case: one row per grid; |phi| with arrows, true and recovered
# ---------------------------------------------------------------------------------------------
grids = [24, 48, 96]
folder = pathlib.Path("results/main/test")
runs = {n: np.load(folder / f"n{n}_beta1e-2.npz") for n in grids}
logs = {n: folder / f"n{n}_beta1e-2.log" for n in grids}

lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"grid & its to $1.001\,J_\text{end}$ & misfit (noise) & error & speed (true) \\",
         r"\midrule"]  # fmt: skip
for n, r in runs.items():
    history = J_history(logs[n])
    its = next(k for k, J in enumerate(history) if J <= 1.001 * history[-1])
    noise = float(first_line(logs[n], "noise").split("=")[1].split()[0])
    lines.append(
        f"${n}\\times{n}$ & {its} & {float(r['misfit_relative']):.4f} ({noise:.4f}) & "
        f"{float(r['velocity_error']):.2f} & {float(r['mean_speed_opt']) * mm_per_h_to_um_per_min:.2f} "
        f"({float(r['mean_speed_true']) * mm_per_h_to_um_per_min:.2f}) \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "test_table.tex").write_text("\n".join(lines) + "\n")

vmax = 4.5  # um/min, above the true peak 4.17
levels = np.linspace(0.0, vmax, 19)
fig, axes = plt.subplots(1, len(grids) + 1, figsize=(12, 3.4), constrained_layout=True)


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


tc = draw(axes[0], runs[grids[-1]]["xq"], runs[grids[-1]]["phi_true"], "true")
for ax, (n, r) in zip(axes[1:], runs.items()):
    draw(ax, r["xq"], r["phi_opt"], f"{n} x {n}, error {float(r['velocity_error']):.2f}")
fig.colorbar(tc, ax=axes, shrink=0.8, label="|phi| (um/min)", ticks=np.arange(0, vmax + 0.01, 1.0))
fig.savefig(out / "test_velocity.pdf", metadata=no_date)
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# C2V at 0.4 mm, beta 10: metrics, and a mid-height slice
# ---------------------------------------------------------------------------------------------
folder = pathlib.Path("results/main/c2v/clean/stride4")
r = np.load(folder / "beta1e1" / "slice.npz")
log = folder / "beta1e1.log"
history = J_history(log)
its = next(k for k, J in enumerate(history) if J <= 1.001 * history[-1])
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"region & volume & error & $\overline{\cos}$ & speed (true) \\", r"\midrule"]  # fmt: skip
for key, label in [("whole_brain", "whole brain"), ("tracer_present", "tracer present")]:
    volume = f"{float(r[f'{key}_fraction']) * 100:.0f}\\,\\%"
    lines.append(
        f"{label} & {volume} & {float(r[f'{key}_error']):.2f} & {float(r[f'{key}_cosine']):.2f} & "
        f"{float(r[f'{key}_speed_opt']):.2f} ({float(r[f'{key}_speed_true']):.2f}) \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "c2v_table.tex").write_text("\n".join(lines) + "\n")
# numbers quoted in the text: one line of LaTeX macros
(out / "c2v_numbers.tex").write_text(
    f"\\newcommand{{\\cvIts}}{{{int(r['iterations'])}}}\n"
    f"\\newcommand{{\\cvItsClose}}{{{its}}}\n"
    f"\\newcommand{{\\cvTime}}{{{wall_time(log) / 60:.0f}}}\n"
    f"\\newcommand{{\\cvMisfit}}{{{float(r['misfit']):.3f}}}\n"
    f"\\newcommand{{\\cvMisfitTrue}}{{{float(r['misfit_true']):.3f}}}\n"
)


def image(values):
    picture = np.full(tuple(r["shape"]), np.nan)
    picture[r["voxel"][:, 0], r["voxel"][:, 1]] = values
    return picture.T


panels = [(image(r["c_t1"]), "c_obs(t1)", None), (image(r["c_t2"]), "c_obs(t2)", None),
          (image(r["speed_true"]), "|phi_true|", "speed"),
          (image(r["speed_opt"]), f"|phi|, error {float(r['whole_brain_error']):.2f}", "speed")]  # fmt: skip
speed_norm = matplotlib.colors.LogNorm(vmin=0.05, vmax=50)  # um/s
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), constrained_layout=True)
for ax, (picture, title, kind) in zip(axes, panels):
    if kind == "speed":
        im_speed = ax.imshow(picture, origin="lower", norm=speed_norm, cmap="Blues")
    else:  # each concentration on its own scale, white = 0, black = its maximum
        ax.imshow(picture, origin="lower", cmap="Greys")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im_speed, ax=axes, shrink=0.8, label="|phi| (um/s)")
fig.savefig(out / "c2v_slice.pdf", metadata=no_date)
plt.close(fig)
# ---------------------------------------------------------------------------------------------
# Synthetic 2D: beta x grid at the default noise (1 %); |phi| per beta (rows) and grid (columns)
# ---------------------------------------------------------------------------------------------
test = pathlib.Path("results/main/test")
betas = ["1e-3", "1e-2", "1e-1"]
beta_runs = {(n, b): np.load(test / f"n{n}_beta{b}.npz") for n in grids for b in betas}
lines = [r"\begin{tabular}{l" + "rrrr" * len(grids) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{${n}\times{n}$}}" for n in grids) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(grids))),
         r"$\beta$" + " & error & speed & misfit & its" * len(grids) + r" \\", r"\midrule"]  # fmt: skip
for b in betas:
    cells = []
    for n in grids:
        r = beta_runs[n, b]
        cells += [f"{float(r['velocity_error']):.2f}", f"{float(r['mean_speed_opt']) * mm_per_h_to_um_per_min:.2f}",
                  f"{float(r['misfit_relative']):.4f}", str(iterations_close(test / f"n{n}_beta{b}.log"))]  # fmt: skip
    lines.append(f"${power(b)}$ & " + " & ".join(cells) + r" \\")
noise = {n: noise_level(test / f"n{n}_beta1e-2.log") for n in grids}
lines += [r"\midrule", "noise & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{noise[n]:.4f}}}" for n in grids) + r" \\",
          r"\bottomrule", r"\end{tabular}"]  # fmt: skip
(out / "test_beta_table.tex").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(len(betas), len(grids) + 1, figsize=(12, 3.1 * len(betas)), constrained_layout=True)
for i, b in enumerate(betas):
    tc = draw(axes[i, 0], beta_runs[grids[-1], b]["xq"], beta_runs[grids[-1], b]["phi_true"], "true")
    axes[i, 0].set_ylabel(rf"$\beta = {power(b)}$", fontsize=10)
    for ax, n in zip(axes[i, 1:], grids):
        r = beta_runs[n, b]
        draw(ax, r["xq"], r["phi_opt"], f"{n} x {n}, error {float(r['velocity_error']):.2f}")
fig.colorbar(tc, ax=axes, shrink=0.6, label="|phi| (um/min)", ticks=np.arange(0, vmax + 0.01, 1.0))
fig.savefig(out / "test_beta.pdf", metadata=no_date)
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# Synthetic 2D, 48 x 48: noise level x beta. The discrepancy principle picks the largest beta whose
# misfit stays at or below the noise level (marked).
# ---------------------------------------------------------------------------------------------
noise_levels = ["0.01", "0.03", "0.1"]
noise_betas = ["1e-3", "1e-2", "1e-1", "1e0"]


def noise_run(p, b):  # 1 % is the default noise: the 48 x 48 runs of the beta study
    return test / f"n48_beta{b}" if p == "0.01" else pathlib.Path("results/main/noise") / f"noise{p}_beta{b}"


noise_runs = {(p, b): np.load(noise_run(p, b).with_suffix(".npz")) for p in noise_levels for b in noise_betas}
noise = {p: noise_level(noise_run(p, noise_betas[0]).with_suffix(".log")) for p in noise_levels}
picked = {}
for p in noise_levels:
    fitting = [b for b in noise_betas if float(noise_runs[p, b]["misfit_relative"]) <= noise[p]]
    picked[p] = fitting[-1] if fitting else None
lines = [r"\begin{tabular}{lr" + "rr" * len(noise_betas) + "}", r"\toprule",
         " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$\beta = {power(b)}$}}" for b in noise_betas) + r" \\",
         " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(noise_betas))),
         r"noise & target" + " & misfit & error" * len(noise_betas) + r" \\", r"\midrule"]  # fmt: skip
for p in noise_levels:
    cells = []
    for b in noise_betas:
        r = noise_runs[p, b]
        misfit, error = f"{float(r['misfit_relative']):.4f}", f"{float(r['velocity_error']):.2f}"
        cells += [rf"\textbf{{{misfit}}}", rf"\textbf{{{error}}}"] if b == picked[p] else [misfit, error]
    lines.append(f"{float(p) * 100:.0f}\\,\\% & {noise[p]:.4f} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "test_noise_table.tex").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(len(noise_levels), len(noise_betas) + 1, figsize=(14.5, 3.0 * len(noise_levels)),
                         constrained_layout=True)  # fmt: skip
for i, p in enumerate(noise_levels):
    r = noise_runs[p, noise_betas[0]]
    data = axes[i, 0].tricontourf(r["x"][:, 0], r["x"][:, 1], r["c_mri2"], levels=20, cmap="Greys")
    axes[i, 0].set_title("c_mri(t2)", fontsize=9)
    axes[i, 0].set_ylabel(f"noise {float(p) * 100:.0f} %", fontsize=10)
    axes[i, 0].set_aspect("equal")
    axes[i, 0].set_xticks([])
    axes[i, 0].set_yticks([])
    for ax, b in zip(axes[i, 1:], noise_betas):
        r = noise_runs[p, b]
        mark = " (picked)" if b == picked[p] else ""
        tc = draw(ax, r["xq"], r["phi_opt"], f"$\\beta = {power(b)}${mark}, error {float(r['velocity_error']):.2f}")
fig.colorbar(tc, ax=axes[:, 1:], shrink=0.6, label="|phi| (um/min)", ticks=np.arange(0, vmax + 0.01, 1.0))
fig.savefig(out / "test_noise.pdf", metadata=no_date)
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# C2V at 0.4 mm: the clean beta sweep, and the noisy variants (Gaussian 10 %, outliers 1 %)
# ---------------------------------------------------------------------------------------------
c2v = pathlib.Path("results/main/c2v")
c2v_betas = ["1e-3", "1e-2", "1e-1", "1e0", "3e0", "1e1"]
noisy_betas = {"gaussian": ["3e0", "1e1", "3e1"], "outlier": ["1e1", "1e2"]}


def c2v_run(variant, b):
    return np.load(c2v / variant / "stride4" / f"beta{b}" / "slice.npz")


def c2v_row(r, first, target=False):
    misfit = f"{float(r['misfit']):.3f}" + (f" ({float(r['misfit_true']):.3f})" if target else "")
    return (f"{first} & {misfit} & {float(r['whole_brain_error']):.2f} & "
            f"{float(r['whole_brain_cosine']):.2f} & {float(r['whole_brain_speed_opt']):.2f} "
            f"({float(r['whole_brain_speed_true']):.2f}) \\\\")  # fmt: skip


def slice_image(r, values):
    picture = np.full(tuple(r["shape"]), np.nan)
    picture[r["voxel"][:, 0], r["voxel"][:, 1]] = values
    return picture.T


def show(ax, picture, title, speed):
    if speed:
        im = ax.imshow(picture, origin="lower", norm=speed_norm, cmap="Blues")
    else:  # each concentration on its own scale
        im = ax.imshow(picture, origin="lower", cmap="Greys")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


clean = {b: c2v_run("clean", b) for b in c2v_betas}
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"$\beta$ & its & misfit & error & $\overline{\cos}$ & speed (true) \\", r"\midrule"]  # fmt: skip
for b, r in clean.items():
    its = iterations_close(c2v / "clean" / "stride4" / f"beta{b}.log")
    lines.append(c2v_row(r, f"${power(b)}$ & {its}"))
lines += [r"\midrule", rf"$\varphi_\text{{true}}$ & & {float(clean['1e1']['misfit_true']):.3f} & & & \\",
          r"\bottomrule", r"\end{tabular}"]  # fmt: skip
(out / "c2v_beta_table.tex").write_text("\n".join(lines) + "\n")

r0 = clean["1e1"]
fig, axes = plt.subplots(3, 3, figsize=(9.5, 7.6), constrained_layout=True)
show(axes[0, 0], slice_image(r0, r0["c_t1"]), "c_obs(t1)", False)
show(axes[0, 1], slice_image(r0, r0["c_t2"]), "c_obs(t2)", False)
im = show(axes[0, 2], slice_image(r0, r0["speed_true"]), "|phi_true|", True)
for ax, (b, r) in zip(axes[1:].flat, clean.items()):
    show(ax, slice_image(r, r["speed_opt"]), f"$\\beta = {power(b)}$: cos {float(r['whole_brain_cosine']):.2f}", True)
fig.colorbar(im, ax=axes, shrink=0.6, label="|phi| (um/s)")
fig.savefig(out / "c2v_beta.pdf", metadata=no_date)
plt.close(fig)

lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"data & $\beta$ & misfit (target) & error & $\overline{\cos}$ & speed (true) \\", r"\midrule"]  # fmt: skip
labels = {"clean": "clean", "gaussian": r"Gaussian 10\,\%", "outlier": r"outliers 1\,\%"}
for variant, bs in [("clean", ["1e1"]), *noisy_betas.items()]:
    for b in bs:
        r = c2v_run(variant, b)
        lines.append(c2v_row(r, f"{labels[variant]} & ${power(b)}$", target=True))
    lines.append(r"\midrule" if variant != "outlier" else r"\bottomrule")
lines.append(r"\end{tabular}")
(out / "c2v_noise_table.tex").write_text("\n".join(lines) + "\n")

columns = 1 + max(len(bs) for bs in noisy_betas.values())
fig, axes = plt.subplots(len(noisy_betas), columns, figsize=(3.0 * columns, 2.6 * len(noisy_betas)),
                         constrained_layout=True)  # fmt: skip
for i, (variant, bs) in enumerate(noisy_betas.items()):
    r = c2v_run(variant, bs[0])
    show(axes[i, 0], slice_image(r, r["c_t2"]), f"c_obs(t2), {labels[variant].replace(chr(92) + ',', ' ')}", False)
    for j in range(1, columns):
        if j > len(bs):
            axes[i, j].axis("off")
            continue
        r = c2v_run(variant, bs[j - 1])
        title = f"$\\beta = {power(bs[j - 1])}$: cos {float(r['whole_brain_cosine']):.2f}"
        im = show(axes[i, j], slice_image(r, r["speed_opt"]), title, True)
fig.colorbar(im, ax=axes, shrink=0.6, label="|phi| (um/s)")
fig.savefig(out / "c2v_noise.pdf", metadata=no_date)
plt.close(fig)
# ---------------------------------------------------------------------------------------------
# Darcy flow in a closed domain with unknown sources (src/invert_permeability.py, synthetic 2D,
# 48 x 48; experiments_ran.md, 15) and its first run on the brain (invert_permeability_c2v.py, 16)
# ---------------------------------------------------------------------------------------------
darcy = pathlib.Path("results/permeability")
darcy_runs = [("L2", "1e-3", "closed_n48"), ("L2", "1e-4", "closed_n48_beta1e-4"),
              ("L2", "1e-5", "closed_n48_beta1e-5"), ("H1", "1e-4", "closed_h1_n48_beta1e-4"),
              ("H1", "1e-5", "closed_h1_n48_beta1e-5"), ("H1", "1e-6", "closed_h1_n48_beta1e-6")]  # fmt: skip
lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"term on $f$ & $\beta$ & its & misfit & error $\log\kappa$ & error $f$ & error $u$ & speed \\",
         r"\midrule"]  # fmt: skip
for norm, b, stem in darcy_runs:
    r = np.load(darcy / f"{stem}.npz")
    lines.append(
        f"{norm} & ${power(b)}$ & {int(r['iterations'])} & {float(r['misfit_relative']):.4f} & "
        f"{float(r['log_kappa_error']):.2f} & {float(r['source_error']):.2f} & {float(r['velocity_error']):.2f} & "
        f"{float(r['mean_speed_opt']) * mm_per_h_to_um_per_min:.2f} \\\\"
    )
r = np.load(darcy / "closed_n48.npz")
lines += [r"\midrule",
          f"\\multicolumn{{3}}{{l}}{{truth}} & {float(r['misfit_true']):.4f} & & & & "
          f"{float(r['mean_speed_true']) * mm_per_h_to_um_per_min:.2f} \\\\",
          f"\\multicolumn{{3}}{{l}}{{noise}} & {float(r['noise_level']):.4f} & & & & \\\\",
          r"\bottomrule", r"\end{tabular}"]  # fmt: skip
(out / "darcy_table.tex").write_text("\n".join(lines) + "\n")

# The grid of separate weights beta_m x beta_f, H1 on f: misfit and the errors of log kappa, f, u
beta_ms, beta_fs = ["1e-5", "1e-4", "1e-3"], ["1e-7", "1e-6", "1e-5"]
lines = [r"\begin{tabular}{l" + "rrrr" * len(beta_fs) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{$\beta_f = {power(b)}$}}" for b in beta_fs) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(beta_fs))),
         r"$\beta_m$" + r" & misfit & $\kappa$ & $f$ & $u$" * len(beta_fs) + r" \\", r"\midrule"]  # fmt: skip
for bm in beta_ms:
    cells = []
    for bf in beta_fs:
        g = np.load(darcy / f"grid_m{bm}_f{bf}.npz")
        cells += [f"{float(g['misfit_relative']):.4f}", f"{float(g['log_kappa_error']):.2f}",
                  f"{float(g['source_error']):.2f}", f"{float(g['velocity_error']):.2f}"]  # fmt: skip
    lines.append(f"${power(bm)}$ & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(out / "darcy_grid_table.tex").write_text("\n".join(lines) + "\n")

r = np.load(darcy / "grid_m1e-5_f1e-7.npz")  # the best of the grid, in the figure
brain = np.load(darcy / "c2v" / "beta1e-3.npz")
(out / "darcy_numbers.tex").write_text(
    f"\\newcommand{{\\dySpeedMax}}{{{float(r['speed_max']):.2f}}}\n"
    f"\\newcommand{{\\dyBestSpeed}}{{{float(r['mean_speed_opt']) * mm_per_h_to_um_per_min:.2f}}}\n"
    f"\\newcommand{{\\dyTrueSpeed}}{{{float(r['mean_speed_true']) * mm_per_h_to_um_per_min:.2f}}}\n"
    f"\\newcommand{{\\dyBrainIts}}{{{int(brain['iterations'])}}}\n"
    f"\\newcommand{{\\dyBrainTime}}{{{float(brain['time']) / 60:.0f}}}\n"
    f"\\newcommand{{\\dyBrainMisfit}}{{{float(brain['misfit_relative']):.3f}}}\n"
    f"\\newcommand{{\\dyBrainMisfitTrue}}{{{float(brain['misfit_true']):.3f}}}\n"
    f"\\newcommand{{\\dyBrainMisfitZero}}{{{float(brain['misfit_zero']):.3f}}}\n"
    f"\\newcommand{{\\dyBrainVelocityError}}{{{float(brain['velocity_error']):.2f}}}\n"
    f"\\newcommand{{\\dyBrainCosine}}{{{float(brain['cosine']):.2f}}}\n"
    f"\\newcommand{{\\dyBrainCorrelation}}{{{float(brain['correlation_log_k']):.2f}}}\n"
)
side, f_top, speed_top = float(r["L"]), float(r["f_max"]), float(r["speed_max"]) * mm_per_h_to_um_per_min
panels = [
    ("log10_kappa_true_over_kappa0", r"$\log_{10}\kappa/\kappa_0$, true", "RdBu_r", (-1.6, 1.6), 1.0),
    ("log10_kappa_opt_over_kappa0", r"$\log_{10}\kappa/\kappa_0$, recovered", "RdBu_r", (-1.6, 1.6), 1.0),
    ("f_true_per_h", r"$f$ true (1/h)", "PuOr_r", (-f_top, f_top), 1.0),
    ("f_opt_per_h", r"$f$ recovered (1/h)", "PuOr_r", (-f_top, f_top), 1.0),
    ("speed_true_mm_per_h", r"$|u|$ true (um/min)", "viridis", (0, speed_top), mm_per_h_to_um_per_min),
    ("speed_opt_mm_per_h", r"$|u|$ recovered (um/min)", "viridis", (0, speed_top), mm_per_h_to_um_per_min),
    ("d2", r"data $d_2$ at $t_2$ (noisy)", "magma", (0, None), 1.0),
    ("c_opt", r"$c(t_2)$ recovered", "magma", (0, None), 1.0),
]
fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
for ax, (key, title, cmap, (vmin, vmax), scale) in zip(axes.flat, panels):
    shown = ax.imshow(r[key] * scale, origin="lower", extent=[0, side, 0, side], cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(shown, ax=ax, shrink=0.85)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 20, 40])
fig.savefig(out / "darcy_test.pdf", metadata=no_date)
plt.close(fig)

print(f"wrote figures and tables to {out}/")
