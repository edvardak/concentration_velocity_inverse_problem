# Velocity from tracer concentration

Port of the velocity inversion of Vinje et al. (2023, *Fluids Barriers CNS* 20:62;
[braintransport](https://github.com/bzapf/braintransport)) to DOLFINx and dolfinx-adjoint, applied
to the [C2V_brain](https://github.com/Vaezi92/C2V_brain) dataset, to compare with rOMT and MR-AIV.

Given the tracer concentration at two times, find the velocity φ that minimizes

    J(φ) = ½‖c_φ(t₂) − c_obs(t₂)‖²  +  ½β|φ|²_H¹

where c_φ solves the advection–diffusion equation from t₁ to t₂. The **main method** (the one we
recommend): φ in BDM₁ and exactly divergence-free, |φ|²_H¹ the H¹ seminorm, and L-BFGS (moola) in the
inner product of the regularization, which keeps the iteration count about flat as the mesh is refined.
The paper's method, with the errors we found in the original code fixed, is a separate script.

**Read first: [`note/note.pdf`](note/note.pdf)**: the main method, its verification, and results.
**[`experiments_ran.md`](experiments_ran.md)** lists every comparison we ran to choose it (the paper's
choices, other optimizers and Riesz maps, the curl form, ...), with the commands to run each again; the
earlier note that discusses them is at git tag `experiments-2026-12`.

## Files

| file | what it does |
|---|---|
| `src/invert_velocity.py` | Main method on a synthetic 2D test case with a known velocity (the main script to read) |
| `src/invert_velocity_c2v.py` | Main method on the 3D C2V_brain data |
| `src/common.py` | Solver plumbing shared by the two main scripts (LU reuse, moola with the Riesz map); no equations |
| `src/invert_velocity_paper.py` | The paper's method (vector P1, full H¹ norm, scipy L-BFGS-B), errors fixed; synthetic 2D |
| `src/make_c2v_mesh.py` | C2V voxel data (CSV) → hexahedral mesh + data in one VTKHDF file |
| `note/make_figures.py` | Tables and figures of the note (into `note/figures/`) from `make test` and `make c2v` |
| `Makefile` | Install, the main method, the paper script and the note; `make` lists the targets |

`literature/` holds the comparison with previous work: the paper, and one-off checks of the
original code. Their results are in the note, and you do not need them to run the inversion:

| file | what it does |
|---|---|
| `literature/og_paper.pdf` | Vinje et al. (2023), the paper this code ports |
| `literature/validate_against_braintransport.py` | Runs the original code on the synthetic case and compares (legacy FEniCS) |
| `literature/check_original_tau.py` | Shows the τ (time interval) bug and the D units in the original code |
| `literature/pi_groups.py` | Péclet and Fourier numbers for the paper's data and for C2V (ufl-units) |

The scripts are single files without classes. The comments map each section to the equations in
the paper. Run all of them from the repository root.

## Setup

DOLFINx is not on PyPI, so the environment is managed with [pixi](https://pixi.sh). pixi takes
conda-forge for the compiled stack and uv for the PyPI packages.

    pixi install                      # DOLFINx 0.11, dolfinx-adjoint 0.4, io4dolfinx, scifem, ...
    pixi install -e legacy            # only for literature/validate_against_braintransport.py (FEniCS 2019)

C2V data (git LFS, about 1.6 GB), and the meshes (`make c2v` and `make check-forward` do this themselves):

    git clone https://github.com/Vaezi92/C2V_brain ../C2V_brain      # needs git-lfs; checked at f49169e
    mkdir -p data/C2V_brain && cp ../C2V_brain/Synthetic_data/* data/C2V_brain/
    pixi run python src/make_c2v_mesh.py --stride 4    # 0.4 mm, 6k cells: tests
    pixi run python src/make_c2v_mesh.py --stride 2    # 0.2 mm, 56k cells
    pixi run python src/make_c2v_mesh.py               # 0.1 mm (the data's resolution), 474k cells

## Run

A run is made only when its result file is missing.

    make                                   # list the targets
    make install                           # the pixi environment
    make test                              # main method, synthetic 2D test case on 24, 48, 96 (minutes)
    make c2v NP=2                          # main method, C2V at 0.4 mm, beta 10 (downloads the data first)
    make c2v STRIDE=2 BETA=3e0 NP=3        # the same at 0.2 mm
    make check-forward STRIDE=2            # the misfit at the reference velocity: the target for beta
    make paper                             # the paper's method (fixed), synthetic 2D
    make figures                           # the note's tables and figures (makes the runs first if missing)
    make note                              # note/note.pdf from the committed tables and figures
    make lint                              # ruff check and format check (settings in ruff.toml)

The comparisons that chose the main method used options the scripts no longer have. They ran with
the scripts at git tag `experiments-2026-12`; `experiments_ran.md` (appendix A) has the commands to
repeat them and to rebuild the earlier note.

Single runs by hand:

    # Main method, synthetic test case (under a minute on 48 x 48). Writes <output>.png and <output>_{phi,c}.bp (ParaView)
    pixi run python src/invert_velocity.py --cells 48 --beta 1e-2 --output results/main/run
    pixi run python src/invert_velocity.py --taylor --maxiter 1          # gradient check
    # The paper's method (fixed); --n-steps 1 gives the original's single time step
    pixi run python src/invert_velocity_paper.py --cells 48 --output results/paper/run

    # C2V at 0.4 mm (MPI is optional; results do not depend on the number of ranks)
    pixi run mpirun -n 2 python src/invert_velocity_c2v.py \
        --data data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_stride4.vtkhdf \
        --beta 10 --output results/main/c2v/clean/stride4/beta1e1
    pixi run python src/invert_velocity_c2v.py --data <...> --check-forward   # φ = 0 vs. the reference velocity

To view the `.bp` files in ParaView, open the `.bp` folder and choose the ADIOS2VTXReader.

## Things to know

- **β depends on the units and on the data scale.** It has to be chosen per dataset, for example
  by the discrepancy principle: the relative misfit should reach the noise level (synthetic) or the
  misfit of the reference velocity (C2V). Both scripts print that target.
- **The number of iterations** grows with the mesh with scipy's L-BFGS (about ×2 per refinement).
  The main method's Riesz map keeps it about flat in 2D (about 55 iterations on every grid). In 3D
  it is solved by CG + BoomerAMG, but it is not yet cheap: at 0.2 mm one use costs ~23 s, and scipy
  was faster in wall time there. This is the main open problem before 0.1 mm (`experiments_ran.md`, 10).
- **One thread per process.** pixi sets `OMP_NUM_THREADS=1`. With threaded BLAS, several runs on
  one machine were 10× slower.
- **dolfinx-adjoint 0.4.1** copies a Dirichlet value when the boundary condition is created. The
  scripts therefore build a new boundary condition at every time step. Don't "optimize" this away.
- **One LU factorization per forward solve** (and one per adjoint solve). It is kept through
  `ksp_reuse_preconditioner` and dropped by the reduced functional's callbacks when φ changes.
