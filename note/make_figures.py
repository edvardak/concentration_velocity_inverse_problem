"""Tables and figures of note/note.tex (written to note/figures/), from the runs of the main method:

    make test     results/main/test/n{24,48,96}_beta1e-2.npz (and .log): synthetic 2D test case
    make c2v      results/main/c2v/clean/stride4/beta1e1/slice.npz (and .log): C2V at 0.4 mm, beta 10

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
print(f"wrote figures and tables to {out}/")
