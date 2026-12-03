# Velocity from tracer concentration

Port of the velocity inversion of Vinje et al. (2023, *Fluids Barriers CNS* 20:62;
[braintransport](https://github.com/bzapf/braintransport)) to DOLFINx and dolfinx-adjoint, applied
to the [C2V_brain](https://github.com/Vaezi92/C2V_brain) dataset, to compare with rOMT and MR-AIV.

Given the tracer concentration at two times, find the velocity φ that minimizes

    J(φ) = ½‖c_φ(t₂) − c_obs(t₂)‖²  +  ½β|φ|²_H¹

where c_φ solves the advection–diffusion equation from t₁ to t₂. φ is in BDM₁ and exactly
divergence-free. The paper's setup (vector P1, full H¹ norm, one time step) is still available by flags.

**Read first: [`note/note.pdf`](note/note.pdf)**: method, verification, findings in the original code,
and results.

## Files

| file | what it does |
|---|---|
| `src/invert_velocity.py` | Inversion on a synthetic 2D case with a known velocity (the main script to read) |
| `src/invert_velocity_c2v.py` | The same inversion on the 3D C2V_brain data |
| `src/make_c2v_mesh.py` | C2V voxel data (CSV) → hexahedral mesh + data in one VTKHDF file |
| `src/make_figures.py` | Figures and tables of the note (into `note/figures/`) from the runs |
| `Makefile` | All runs, figures and the note; `make` lists the targets |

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

C2V data (git LFS, about 1.6 GB), and the meshes (`make c2v` does the first three steps itself):

    git clone https://github.com/Vaezi92/C2V_brain ../C2V_brain      # needs git-lfs; checked at f49169e
    mkdir -p data/C2V_brain && cp ../C2V_brain/Synthetic_data/* data/C2V_brain/
    pixi run python src/make_c2v_mesh.py --stride 4    # 0.4 mm, 6k cells: tests
    pixi run python src/make_c2v_mesh.py --stride 2    # 0.2 mm, 56k cells
    pixi run python src/make_c2v_mesh.py               # 0.1 mm (the data's resolution), 474k cells

## Run

The `Makefile` holds every run in the note. A run is made only when its result file is missing, so
`make note` on a fresh clone repeats all of them (hours), and on this machine only rebuilds the note.

    make                     # list the targets
    make -j 6 c2v            # the C2V beta sweep at 0.4 mm, six runs at once (about an hour)
    make -j 8 synthetic      # the synthetic runs
    make note                # figures, tables and note/note.pdf
    make taylor              # gradient check (seconds)
    make validate            # compare with the original code (clones braintransport to ../)
    make lint                # ruff check and format check (settings in ruff.toml)

Single runs by hand:

    # Synthetic (about 5 min on 48 x 48). Writes <output>.png and <output>_{phi,c}.bp (ParaView)
    pixi run python src/invert_velocity.py --cells 48 --beta 1e-2 --output results/synthetic/run
    pixi run python src/invert_velocity.py --taylor --maxiter 1          # gradient check
    # The paper's setup
    pixi run python src/invert_velocity.py --velocity-space CG --regularization H1 --beta 1e-4 --n-steps 1 --maxiter 80

    # C2V at 0.4 mm (MPI is optional; results do not depend on the number of ranks)
    pixi run mpirun -n 2 python src/invert_velocity_c2v.py \
        --data data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_stride4.vtkhdf \
        --beta 10 --output results/c2v/clean/stride4/beta1e1
    pixi run python src/invert_velocity_c2v.py --data <...> --check-forward   # φ = 0 vs. the reference velocity
    # The same with φ = curl A and the regularization's Riesz map
    pixi run python src/invert_velocity_c2v.py --data <...> --velocity-space curl --optimizer moola \
        --inner-product regularization --maxiter 100 --output results/c2v/clean/stride4_curl/beta1e1

To view the `.bp` files in ParaView, open the `.bp` folder and choose the ADIOS2VTXReader.

## Things to know

- **β depends on the units and on the data scale.** It has to be chosen per dataset, for example
  by the discrepancy principle: the relative misfit should reach the noise level (synthetic) or the
  misfit of the reference velocity (C2V). Both scripts print that target.
- **The number of iterations grows with the mesh** (about ×2 per refinement with scipy's L-BFGS).
  This is the main cost. In 2D, `--velocity-space curl --optimizer moola --inner-product regularization`
  (velocity as the curl of a stream function, the regularization's inner product as Riesz map) keeps the
  count flat; see the note. `invert_velocity_c2v.py` has the same options in 3D: φ = curl A with A in
  Nédélec edge elements of degree 2 (`--curl-degree`; degree 1 is too coarse to represent the reference
  velocity). `make c2v-curl` runs it at 0.4 mm. Its Riesz map uses one LU factorization, which will
  not scale to 0.1 mm. The scalable option is BDM with the same map on the control m
  (`--inner-product regularization --riesz-solver amg`): one 2nd-order solve per use, close to the
  exact map but not fully mesh independent (see the comments in the script).
- **One thread per process.** pixi sets `OMP_NUM_THREADS=1`. With threaded BLAS, several runs on
  one machine were 10× slower.
- **dolfinx-adjoint 0.4.1** copies a Dirichlet value when the boundary condition is created. The
  scripts therefore build a new boundary condition at every time step. Don't "optimize" this away.
- **One LU factorization per forward solve** (and one per adjoint solve). It is kept through
  `ksp_reuse_preconditioner` and dropped by the reduced functional's callbacks when φ changes.
