# Experiments ran

A record of every comparison made in this project: the question, the setup, how to run it again, and
what we found. The note (`note/note.pdf`) describes only the main method. The earlier note, with
these comparisons and their discussion, is at the tag below (`git show
experiments-2026-12:note/note.pdf > note_experiments.pdf`; A.5 rebuilds it). This file also keeps the
runs and prototypes that were in no note.

## The scripts and the git tag

The scripts in `src/` now hold only two methods:

- `invert_velocity_paper.py`: the paper's method (vector P1, full H1 norm, scipy L-BFGS-B), with the
  errors below fixed. Synthetic 2D.
- `invert_velocity.py` (synthetic 2D) and `invert_velocity_c2v.py` (C2V 3D): the main method.
  It has a divergence-free BDM_1 velocity, the H1 seminorm with a jump term, and moola L-BFGS with the
  regularization's Riesz map on the control m.

All runs below were made with the scripts at git tag **`experiments-2026-12`**. Those scripts still
had all the options we compared (`--velocity-space BDM|curl|CG`, `--regularization`,
`--optimizer scipy|moola`, `--inner-product L2|H1|regularization`, `--riesz-weight`,
`--riesz-solver lu|amg`, `--curl-degree`, `--no-lu-reuse`). Appendix A has the commands that
write them to `build/experiments-2026-12/` and repeat every run below, and A.5 rebuilds the earlier
note from their results. Times are on the 15-core laptop unless stated.

Words used below:
- **error**: ||phi - phi_true|| / ||phi_true||.
- **misfit**: ||c(t2) - c_obs(t2)|| / ||c_obs(t2)||.
- **cos**: the mean cosine of the angle between phi and phi_true.
- **speed**: the mean |phi|.
- **J\***: the converged J of scipy + BDM on the same mesh.

---

## 1. Validation against the original code (braintransport)

- **Question:** does the port give the same result as the original `compute_ocd_reduced` (FEniCS
  2019)?
- **Setup:** the paper's choices (P1, full H1, beta 1e-4, one time step, 80 iterations) on the same
  mesh and data.
- **Run:** A.4. It uses `src/invert_velocity_paper.py --n-steps 1 --maxiter 80`, which gives
  bit-identical results to the tagged script.
- **Result:** J(0) = 2.00759899 and J(phi_opt) = 5.31322204e-3 in both. The velocities differ by
  2e-10 (relative).

## 2. Errors in the original code

- **Run:** A.4 (`literature/check_original_tau.py`), and the note's section "Findings in the
  original code".
- **tau drops whole days:** `dt.seconds/3600` uses `timedelta.seconds`. Subjects 172, 191, 205 and 228
  get tau = 0.06, 0.32, 1.05 and 3.45 h instead of 24.06–27.45 h. Subject 228 is not excluded, and its
  8.39 um/min is the top of the paper's range. Without it the sleep comparison stays significant
  (p = 0.0057 → 0.0065).
- **D\* in mm²/s with time in hours:** diffusion is 3600x too weak.
- **One time step over tau:** the time-stepping error at the true velocity is 0.40 (relative). With
  16 steps it is 0.0016.
- **The scalar-D branch** of `diffusion()` raises `UnboundLocalError`.
- **Fixed in `invert_velocity_paper.py`:** tau and D\* in hours, and 16 steps by default.

## 3. Full H1 norm vs H1 seminorm (synthetic 2D, 48 × 48)

- **Run:** A.2; results in `results/synthetic/full_H1/` and `beta_grid/`. scipy + BDM for the
  seminorm, scipy + BDM with the full norm (`--regularization H1`).

| regularization | beta | error | speed (true 2.82 um/min) | misfit | its |
|---|---|---|---|---|---|
| full norm (paper) | 1e-4 | 0.67 | 2.30 | 0.0165 | 175 |
| full norm (paper) | 1e-3 | 0.62 | 1.83 | 0.0184 | 104 |
| full norm (paper) | 1e-2 | 0.74 | 1.28 | 0.0275 | 113 |
| seminorm | 1e-3 | 0.27 | 2.72 | 0.0174 | 289 |
| seminorm | 1e-2 | 0.19 | 2.70 | 0.0181 | 450 |
| seminorm | 1e-1 | 0.28 | 2.50 | 0.0197 | 574 |

- **Conclusion:** the L2 part of the full norm acts as a penalty on speed. The seminorm gives a 3x
  smaller error and nearly the true speed. → Main method: seminorm.

## 4. beta and grid (synthetic 2D, seminorm, scipy + BDM)

- **Run:** A.2 (`results/synthetic/beta_grid/`). Noise level (the target misfit): 0.0189.

| beta | 24: error / its | 48: error / its | 96: error / its |
|---|---|---|---|
| 1e-3 | 0.40 / 248 | 0.27 / 289 | 0.26 / 527 |
| 1e-2 | 0.24 / 244 | 0.19 / 450 | 0.21 / 864 |
| 1e-1 | 0.30 / 309 | 0.28 / 574 | 0.29 / 1000† |

- **Conclusion:** 48 and 96 give the same error. The discrepancy principle picks beta between 1e-2
  and 1e-1. **scipy's iteration count grows with the mesh** (244 → 450 → 864): its L-BFGS works in the
  Euclidean inner product of the dof vector.

## 5. Optimizers and Riesz maps (synthetic 2D, beta 1e-2)

- **Run:** A.2. Results in `results/synthetic/{beta_grid,moola,curl,bdm_riesz}/`, 200
  moola iterations each.
- **Columns:**
  - **moola H1:** BDM with moola's built-in H1 map on m (`--optimizer moola --inner-product H1`).
  - **curl, R:** phi = curl psi, psi in P2, with the regularization's inner product pulled back to psi
    (`--velocity-space curl --optimizer moola --inner-product regularization`).
  - **BDM, R:** the same map on the BDM control m (`--velocity-space BDM ...`).
- **Measure:** iterations until J ≤ 1.001 J\*.

| grid | scipy | moola H1 | curl, R | BDM, R |
|---|---|---|---|---|
| 24 | 244 | 67 | 56 | 57 |
| 48 | 450 | 96 | 58 | 53 |
| 96 | 864 | 195 | 51 | 53 |

- **Error:** the same in all columns (0.242, 0.193–0.195, 0.208–0.209).
- **Conclusion:** the regularization's Riesz map makes the count mesh independent, and the gain comes
  from the map, not from the curl parametrization. → Main method: BDM + R on m (it carries over to 3D;
  the curl form does not, see 9).
- **Times** (quiet machine, after the hash fix in 11): curl 30.0 s (428 LUs), BDM 31.6 s (434 LUs) on
  96 × 96. Older logs show 211–263 s: half of that was the double solves of 11, the rest was load from
  parallel runs.

## 6. The weight w of the Riesz map's L2 term (synthetic 2D)

- **Run:** A.2 (`results/synthetic/riesz_weight/`). curl + R, 40 iterations, beta 1e-2.
- **Measure:** (J − J\*)/J\* after k iterations.

| w | 24: k=10 | k=20 | k=40 | 96: k=10 | k=20 | k=40 |
|---|---|---|---|---|---|---|
| 1 | 1.642 | 0.433 | 0.090 | 1.206 | 0.265 | 0.028 |
| 1e2 | 0.597 | 0.089 | 0.009 | 0.463 | 0.053 | 0.005 |
| 1e4 | 0.614 | 0.181 | 0.026 | 0.543 | 0.135 | 0.016 |
| 1e6 | 0.725 | 0.221 | 0.046 | 1.464 | 0.689 | 0.190 |

- **Conclusion:** w = 1e2 is best (fixed in the main method). A large w turns the map into L2, and the
  count grows with the mesh again.

## 7. C2V clean data, beta sweep at 0.4 mm (scipy + BDM)

- **Run:** A.3 (`results/c2v/clean/stride4/`), 6k hexahedra, 60k BDM dofs.
- **check-forward** (`make check-forward STRIDE=4|2`): the misfit at the reference velocity is 0.078 at 0.4 mm and 0.047 at 0.2 mm. With
  phi = 0 it is 0.52 and 0.65.

| beta | its | misfit | error | cos | speed (true 2.80 um/s) |
|---|---|---|---|---|---|
| 1e-3 | 1000† | 0.003 | 0.91 | 0.38 | 1.93 |
| 1e-2 | 1000† | 0.009 | 0.87 | 0.50 | 2.10 |
| 1e-1 | 961 | 0.022 | 0.87 | 0.57 | 1.93 |
| 1 | 656 | 0.044 | 0.91 | 0.62 | 1.70 |
| 3 | 589 | 0.059 | 0.93 | 0.62 | 1.67 |
| 10 | 285 | 0.078 | 0.95 | 0.61 | 1.65 |

- **Conclusion:** the discrepancy principle picks beta ≈ 10 at 0.4 mm. The L2 error stays high
  because a few fast voxels dominate it, and one 0.4 mm cell spans 4 voxels.

## 8. C2V noisy variants at 0.4 mm (scipy + BDM; not in the note)

- **Run:** A.3, 4 runs (gaussian beta 10, 30; outlier beta 10, 100). The planned sweep over the six
  betas of section 7 was not made.
- **Gaussian 10 %:** target misfit 0.092. beta 10 hits it, with error 0.96, cos 0.61, speed 1.62 um/s,
  the same as clean. beta 30 over-smooths (misfit 0.112, cos 0.59).
- **Outliers 1 %:** target misfit 0.68, nearly that of phi = 0 (0.69), so the L2 misfit cannot see the
  signal.
  - beta 10: error 1.30, cos 0.09, speed 3.97 (it fits the outliers).
  - beta 100: error 1.02, cos 0.15.
  - Needs a robust misfit (Huber or L1).

## 9. The curl form in 3D (0.4 mm, beta 10)

- **Run:** A.3 (`results/c2v/clean/stride4_curl/`). phi = curl A, A in NCE_2, phi in
  RTCF_2, moola + the map pulled back to A (LU), 100 iterations, 63 min.
- **Why degree 2:** the L2 error of the reference velocity in each space at 0.4 mm:

  | space | L2 error | dofs |
  |---|---|---|
  | divergence-free BDM_1 | 0.20 | 60k |
  | curl NCE_1 | 0.46 | 22k |
  | curl NCE_2 | 0.16 | 160k |

- **Topology:** the mesh has one cavity (19 mm²). The net flux of phi_true through it is 0.3 % of the
  total, so the missing harmonic field does not matter. Taylor test: rate 2.00.
- **Result:**
  - J 48.42 (BDM J\* 49.56; the space is richer), misfit 0.0764 (its own target 0.0815), error 0.952, cos 0.61, speed 1.58 um/s.
  - 1.01 J\* after 60 iterations (scipy 109).
- **Cost:**
  - The map is 4th order in A. Its interior-facet term takes ~13 min to assemble, and its MUMPS LU
    takes 12 GB. It will not fit at 0.2 mm.
  - AMS does not fit a 4th-order operator.
  - C^T K C with `discrete_curl` assembles in 20 s but has 305 M nonzeros.
- **Conclusion:** a dead end for fine meshes. → Not in the main method.

## 10. 3D optimizers at 0.4 and 0.2 mm (beta 10)

- **Runs:**
  - A.3, `stride4_bdm_riesz`: 0.4 mm, BDM + R on m, CG + BoomerAMG, 100 iterations.
  - A.3, `stride2` and `stride2_bdm_riesz`: 0.2 mm, scipy and BDM + R (AMG), 200 iterations, two runs
    at once with 3 ranks each.
  - The 0.2 mm scipy run was stopped by hand after 550 evaluations (4.9 h), with J still falling by
    ~1e-4 per evaluation. It has no result file; the tagged `make_figures.py` reads only its log.
- **Measure:** steps to J ≤ q J\*. A step is one scipy evaluation, or one moola iteration (~1.04
  evaluations plus 3 map uses). The table is `note/figures/c2v_optimizer_table.tex` at the tag.

| mesh | run | 1.2 J\* | 1.1 J\* | 1.05 J\* | 1.01 J\* | steps | s/step | J_end/J\* |
|---|---|---|---|---|---|---|---|---|
| 0.4 | scipy, BDM | 44 | 57 | 70 | 109 | 292 | 10 | 1.000 |
| 0.4 | moola, curl, R (LU) | 36 | 45 | 51 | 60 | 100† | 38 | 0.977 |
| 0.4 | moola, BDM, R (AMG) | 38 | 47 | 56 | 89 | 100† | 8 | 1.005 |
| 0.2 | scipy, BDM | 95 | 201 | 268 | 346 | 549† | 32 | 1.000 |
| 0.2 | moola, BDM, R (AMG) | 69 | 120 | >200 | >200 | 200† | 106 | 1.064 |

- **0.4 mm:** BDM + AMG is the fastest: 1.01 J\* after ~670 s, scipy after 1280 s. The curl run's
  38 s/step was measured before the fix in 11.
- **0.2 mm:**
  - The map still saves steps at first, but its tail is slow, and a step costs 106 s against 32 s.
    One map use costs ~23 s on 3 ranks, the same as on one rank.
  - scipy wins in wall time: 1.1 J\* after 1.8 h against 3.5 h.
  - The moola run took 21 239 s of compute; the laptop slept overnight in between.
- **All runs give the same velocity:** error 0.95, cos 0.57–0.61, speed 1.58–1.65 um/s.
- **beta at 0.2 mm:** beta 10 gives misfit 0.078 against the target 0.047, so it over-smooths. A beta
  sweep is still to do; likely beta ~ 1–3.
- **0.2 mm check-forward** (NP=4, alone): 55 593 hexahedra, 522k BDM dofs, projection 36 s, forward
  solve 6.3 s, 3.2 GB.
- **Open:** a cheaper map at fine meshes. Find where the 23 s go, then try a loose CG tolerance or a
  single V-cycle.

## 11. moola's double solves (bug found and fixed)

- **Symptom:** ~4 LUs per moola iteration instead of ~2.
- **Cause:** pyadjoint caches J and dJ by `hash(control)`, and moola hashes a vector by its identity.
  Each line search starts from a copy of the current point, so J and dJ were computed again there.
- **Fix:** in both main scripts, `DolfinxPrimalVector.__hash__` hashes the values (with an
  allgather, so all ranks agree). A subclass does not work, because moola's `axpy` checks the exact
  class.
- **Check:** 2D curl, 24, 10 iterations: the iterates are identical, with 30 instead of ~60 LUs.
  200 iterations: 434 instead of 828 LUs.

## 12. Prototypes not kept (scratchpad only, 2026-12-02)

- **hypre AMS from petsc4py:** `setHYPRESetInterpolations(dim, None, None, Pi, None)` segfaults. Pass
  the x, y, z parts of Pi too. Then AMS works for NCE_1..3: 12, 13 and 20 CG iterations on a cube.
- **The ideal Riesz map in three 2nd-order solves** (0.4 mm):
  - The steps: curl-curl + AMS, a K' solve constrained to divergence-free fields, and a lift.
  - Correctness: symmetric, positive, and within 0.2–0.5 % of R^-1.
  - Cost: the constrained solve needed 1170 MINRES iterations (BoomerAMG + pressure mass), ~4 min per
    use.
  - Without the constraint the map becomes P K'^-1 P, at ~37 s per use (AMS on NCE_2: 33 iterations,
    13 s per solve).
  - Too slow either way, with 3 uses per iteration.
- **Spectrum of the BDM map:** P K'^-1 P is exactly the metric of BDM + R on m.
  - Eigenvalues relative to the ideal map, on divergence-free fields (Lanczos, LU): [1, 5.7] at
    0.4 mm and [1, 12.2] at 0.2 mm.
  - The lower bound is exact. The upper bound grows like 1/h, likely from the tangential jumps that
    P adds and the 10/h term weights.
  - The 0.2 mm test took 70 min and 14.5 GB.
- **CG + BoomerAMG on K' to 1e-8:** 28 iterations / 1 s at 0.4 mm, 50 / 25 s at 0.2 mm (one rank).
  Tuned HMIS/ext+i: 67 iterations, 17 s.
- **Ideas for an exactly mesh-independent map:** a better Brinkman preconditioner (the w/L² mass term
  makes the pressure-mass Schur approximation poor), or a gentler jump term.

## 13. Practical lessons

- **MPICH ranks spin** and keep ~2 cores busy each, so keep 2 × NP × (runs at once) below the core
  count. With NP=4 × 2 runs on 15 cores, the forward solve took 33 s instead of 6 s; NP=3 gave 12 s.
- **`OMP_NUM_THREADS=1`:** threaded BLAS with several runs made them ~10x slower.
- **The laptop sleeps when the lid closes,** and the runs stop. `time.perf_counter` on macOS does not
  count sleep. Use `caffeinate` on mains power, or eX3, for long runs.
- **With redirected output, moola's lines are block-buffered** and appear late. In the tagged 3D
  script every rank prints them; the main scripts print on rank 0 only.

## 14. Darcy flow: the permeability as the unknown (synthetic 2D, 2026-12-03; known boundary pressure, superseded by 15)

- **Question:** the C2V data were made with Darcy flow (Toscano et al. 2026, MR-AIV; the CSV holds k
  and p). Can we control the permeability and get the velocity from Darcy's law instead?
  - Check of the C2V ground truth: cos(u, -grad p) is 0.9999 (median, interior voxels), with
    mu = 0.69 mPa s.
- **Script:** `src/invert_permeability.py` as it was then, kept as
  `results/permeability/invert_permeability_known_pressure.py` (not in git; the script now has the
  closed model of section 15). Run that copy instead of `src/invert_permeability.py` to repeat this.
  - Darcy in mixed form, RT_1 x DG_0, with p = p_D on the boundary.
  - The control is m = log(kappa / kappa_0) in DG_0, with an L2 term on m.
  - The misfit is the one-point centroid rule on DG_0 voxel data (quadrilateral cells = voxels).
  - The equations are made dimensionless with ufl-units.
- **Command** (48 x 48, beta 1e-3, dP = 2000 Pa, about 1.5 min):

      pixi run python src/invert_permeability.py --output results/permeability/n48 \
          --export results/permeability/n48.npz > results/permeability/n48.log 2>&1

- **Results:**
  - 109 iterations; moola stops when J no longer changes.
  - Misfit 0.042 (at kappa_true: 0.047; noise: 0.025).
  - Error of log kappa: 0.87. Velocity error: 0.60. Mean speed 2.89 um/min (true 2.90).
  - The channel is found where the tracer passes. The two islands (no tracer near them) stay at kappa_0.
  - Smoke test on 24 x 24: Taylor rate 2.000.
- **Lessons:**
  - moola normalizes its first step to unit length in the Riesz map's norm. With the map beta M the
    step changed m by hundreds, and the Darcy matrix became singular (MUMPS INFOG(1) = -10). The map
    is now s M, with s chosen so that the first step changes m by at most 1 per cell.
  - With dP = 500 Pa the signal was too weak on 24 x 24 (misfit 7 % at kappa_0, 6.3 % at kappa_true).
- **Conclusion:**
  - The formulation works where there is tracer.
  - beta is too small: the misfit target is the misfit at kappa_true, not the noise level, because the
    model error is larger.
  - The cell Peclet number reaches 2.6 in the channel.
  - In the note (section 5), figure from `note/make_figures.py`.

## 15. Closed domain with unknown sources (synthetic 2D, 2026-12-03)

- **Question:** as 14, but with the model we use for the brain. The domain is closed (u . n = 0 on
  the whole boundary), so the flow comes from an unknown source density f inside. The controls are
  z = (log(kappa / kappa_0), f / F), both in DG_0.
- **Truth:** kappa as in 14. A Gaussian source at the left end of the channel and a sink at its
  right end (width 1.6 mm, 1.5 mm^2/h each). Largest true speed 0.94 mm/h; cell Peclet 1.0.
- **Implementation:**
  - Darcy on a `ufl.MixedFunctionSpace`, so u . n = 0 is a bc on the RT_1 space.
  - The constant-pressure null space is given to PETSc. MUMPS has ICNTL(24) = 1 (null pivots).
  - dolfinx-adjoint 0.4.1 cannot differentiate a blocked problem with respect to a control (its
    ufl.adjoint call swaps only one of the three arguments). So the Darcy solve is a custom pyadjoint
    Block, with the adjoint written by hand. It reuses the forward LU, since A is symmetric.
- **Command** (48 x 48, beta 1e-3, about 30 s):

      pixi run python src/invert_permeability.py --f-norm L2 --output results/permeability/closed_n48 \
          --export results/permeability/closed_n48.npz > results/permeability/closed_n48.log 2>&1

  (`--f-norm L2`: these runs had only the L2 term on f. The script's default is now H1, see below.
  The Riesz map now uses LU instead of Jacobi on the same diagonal matrix, so the iterates can
  differ at round-off level.)

- **Results:**
  - 51 iterations; moola stops when J no longer changes.
  - Misfit 0.0445 (at z_true: 0.0356; noise: 0.0286).
  - Errors: log kappa 0.97, f 0.77, u 0.90. Mean speed 0.73 um/min (true 0.59).
  - The source is found at the right place, but weaker and smeared. The sink is weak and spread
    along the channel. The channel shows only faintly in kappa.
  - Taylor test on 24 x 24: rate 2.000.
- **beta sweep** (same command with `--f-norm L2 --beta $b`, output `results/permeability/closed_n48_beta$b`; about
  1 min each):

  | beta | iterations | misfit | error log kappa | error f | error u | mean speed (um/min) |
  |---|---|---|---|---|---|---|
  | 1e-3 | 51 | 0.0445 | 0.97 | 0.77 | 0.90 | 0.73 |
  | 1e-4 | 185 | 0.0309 | 0.93 | 0.74 | 0.80 | 0.85 |
  | 1e-5 | 200 (cap) | 0.0274 | 0.88 | 1.26 | 0.63 | 0.96 |

  The true mean speed is 0.59 um/min. The target misfit (at z_true) is 0.0356.
- **What the figures show:**
  - beta 1e-4: the source is in place and the sink appears. The channel's first half is found.
  - beta 1e-5: the whole channel is found, and the velocity is the best of the three. But f is
    noise at the cell scale, mostly near the boundary.
  - The islands are not found at any beta (no tracer reaches them).
- **Conclusion:**
  - The discrepancy principle puts beta between 1e-4 and 1e-3 (near 3e-4).
  - kappa and f want different regularization: kappa improves with smaller beta, while f becomes
    noise. Next: a separate weight for f, or a smoothness (H1) term on f instead of L2.
- **H1 term on f** (`--f-norm H1`, now the default):
  - The term is sum_F 1/h_F int_F [f*]^2 ds (f is DG_0), added to the L2 term, with the same beta as m.
  - The Riesz map is this form (one MUMPS LU per run). Taylor rate 2.000.
  - Command: as above, with `--beta $b`, output `results/permeability/closed_h1_n48_beta$b`. About
    1 min each; all ran 200 iterations.

  | beta | misfit | error log kappa | error f | error u | mean speed (um/min) |
  |---|---|---|---|---|---|
  | 1e-4 | 0.0578 | 1.21 | 0.93 | 0.99 | 0.82 |
  | 1e-5 | 0.0375 | 1.58 | 0.88 | 1.42 | 1.14 |
  | 1e-6 | 0.0309 | 1.79 | 0.80 | 1.27 | 1.26 |

  - f is smooth, but much too weak at every beta: the H1 seminorm of the narrow true source is
    large (J(z_true) = 3.9e-2 at beta 1e-3, almost all from it).
  - So kappa does the work. It builds thin high- and low-kappa "pipes" (along the walls, around
    the inlet and outlet) that carry the flow from the weak, spread-out source. m has only L2, so
    such pipes are cheap. The true channel is found, but so are many false pipes.
  - **Conclusion:** worse than L2 on f. One beta cannot balance m and f: the f term must not be
    much stronger than the m term, or kappa makes up for it with pipes. Next: separate weights
    beta_m and beta_f (and maybe a smoothness or TV term on m against the pipes).
- **Separate weights** (`--beta-m`, `--beta-f`; both default to `--beta`), with H1 on f:
  - The Riesz map holds both weights: moola rescales it by one number only, so their ratio matters.
    Taylor rate 2.000.
  - Command (9 runs one after another, about 50-80 s each):

        for bm in 1e-5 1e-4 1e-3; do for bf in 1e-7 1e-6 1e-5; do n=results/permeability/grid_m${bm}_f${bf}
          pixi run python src/invert_permeability.py --beta-m $bm --beta-f $bf --output $n --export $n.npz > $n.log 2>&1
        done; done

  - Each cell is misfit / error log kappa / error f / error u (target misfit 0.0356):

    | beta_m \ beta_f | 1e-7 | 1e-6 | 1e-5 |
    |---|---|---|---|
    | 1e-5 | 0.0299 / 0.88 / 0.65 / 0.53 | 0.0323 / 1.09 / 0.74 / 0.66 | 0.0375 / 1.58 / 0.88 / 1.43 |
    | 1e-4 | 0.0313 / 0.94 / 0.86 / 0.87 | 0.0346 / 0.91 / 0.73 / 0.70 | 0.0431 / 0.97 / 0.81 / 0.69 |
    | 1e-3 | 0.0321 / 0.99 / 1.04 / 0.97 | 0.0392 / 0.98 / 0.87 / 0.95 | 0.0532 / 0.96 / 0.84 / 0.90 |

  - All runs used 200 iterations, except (1e-3, 1e-5): 109.
  - **Best: beta_m 1e-5, beta_f 1e-7.**
    - The source and the sink are found at the right places, with about the right shape.
    - The whole channel is found without false pipes. Velocity error 0.53, the lowest of all runs.
    - Mean speed 0.95 um/min (true 0.59): the spread-out source drives a little flow everywhere.
    - The islands are still not found.
  - **Conclusion:**
    - beta_f must be about 100 times smaller than beta_m. A larger beta_f weakens f, and kappa makes
      up for it with false pipes.
    - The best misfit (0.0299) is below the target (0.0356), and the pair is at the corner of the
      grid. Next: a finer search at beta_f / beta_m = 1e-2, aimed at the target.
    - In the note (section 5): the table and Figure 3.

## 16. C2V brain, closed with unknown sources, 0.4 mm (2026-12-03)

- **Question:** the model of 15 on the brain. Controls (log(kappa / kappa_0), f / F) in DG_0, with
  kappa_0 = 1e-16 m^2 (MR-AIV's literature value), U = 1 um/s, L = 10 mm, and t1 = 5, t2 = 30 min in
  16 steps.
- **Data:** `src/make_c2v_voxel_mesh.py --stride 4`: one hexahedron per 4^3 voxel block (kept if at
  least half is in the brain; 7884 cells), with block means as DG_0 data.
- **Script:** `src/invert_permeability_c2v.py`, with the same Darcy block and null space as 15.
- **Reference misfits:** u = 0 gives 0.788. The true velocity (block means, projected onto
  divergence-free RT_1) gives 0.131, the target for beta.
  - A plain RT interpolation of the block means gave 0.62: that field is far from divergence-free.
- **Commands** (the run takes about 20 min):

      pixi run python src/make_c2v_voxel_mesh.py --stride 4
      caffeinate -i pixi run python src/invert_permeability_c2v.py --output results/permeability/c2v/beta1e-3 \
          --export results/permeability/c2v/beta1e-3.npz > results/permeability/c2v/beta1e-3.log 2>&1

- **Results** (beta 1e-3):
  - 200 iterations, 1189 s.
  - Misfit 0.062, half the target (0.131).
  - Velocity error 1.16, mean cosine 0.29. Mean speed 1.58 um/s (true 3.34).
  - Correlation of log kappa with the truth: 0.20. The found kappa is noise at the cell scale, from
    1e-20 to 1e-8 m^2.
  - Largest source at (3.7, 8.2, 7.5) mm, close to the true inlet (2.4, 7.7, 6.9) mm. Largest sink at
    (8.5, 9.4, 6.3) mm, not at the true outlet (12.8, 7.6, 3.6) mm.
  - Smoke test: Taylor rate 2.000.
- **Conclusion:** strong overfit, unlike 2D at the same beta.
  - The misfit is not scaled by the data: C2V concentrations are about 10-90, against about 0.5 in
    2D, so the same beta is about 400 times weaker relative to the misfit.
  - Next: a beta sweep (about 1e-1 to 1e1), or scale the misfit by |d2|^2 so that beta means the
    same on both data sets. Also the separate weight or H1 term on f from 15.

---

## Appendix A: commands to repeat the runs

Run from the repository root, in bash or zsh. Each run writes its result (`.npz`, or a folder with
`slice.npz`) and a `.log` beside it; A.5 then rebuilds the earlier note's tables. The times are the
total of each block on one machine; independent runs can go in parallel (mind the MPI note in 13).

### A.1 The scripts at the tag, and helpers

    OLD=build/experiments-2026-12
    mkdir -p $OLD
    for s in invert_velocity invert_velocity_c2v; do git show experiments-2026-12:src/$s.py > $OLD/$s.py; done
    run2d() { out=$1; shift; mkdir -p $(dirname $out)
              pixi run python $OLD/invert_velocity.py "$@" --output $out --export $out.npz > $out.log 2>&1; }
    run3d() { out=$1; shift; mkdir -p $out
              pixi run mpirun -n ${NP:-1} python $OLD/invert_velocity_c2v.py "$@" --output $out > $out.log 2>&1; }
    MESH=data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_stride4.vtkhdf   # make check-forward builds it
    MESH02=data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_stride2.vtkhdf # ... STRIDE=2

### A.2 Synthetic 2D (sections 3–6; hours in total, most of it the 96 x 96 scipy runs)

    for n in 24 48 96; do for b in 1e-3 1e-2 1e-1; do
        run2d results/synthetic/beta_grid/n${n}_beta$b --cells $n --beta $b; done; done
    for b in 1e-4 1e-3 1e-2; do
        run2d results/synthetic/full_H1/n48_beta$b --regularization H1 --cells 48 --beta $b; done
    for n in 24 48 96; do
        run2d results/synthetic/moola/n${n}_beta1e-2 --optimizer moola --inner-product H1 --maxiter 200 \
            --cells $n --beta 1e-2
        run2d results/synthetic/curl/n${n}_beta1e-2 --velocity-space curl --optimizer moola \
            --inner-product regularization --maxiter 200 --cells $n --beta 1e-2
        run2d results/synthetic/bdm_riesz/n${n}_beta1e-2 --velocity-space BDM --optimizer moola \
            --inner-product regularization --maxiter 200 --cells $n --beta 1e-2
    done
    for n in 24 96; do for w in 1e0 1e2 1e4 1e6; do
        run2d results/synthetic/riesz_weight/n${n}_w$w --velocity-space curl --optimizer moola \
            --inner-product regularization --riesz-weight $w --maxiter 40 --cells $n --beta 1e-2; done; done

### A.3 C2V 3D (sections 7–10)

    # beta sweep, clean, 0.4 mm (up to an hour per run)
    for b in 1e-3 1e-2 1e-1 1e0 3e0 1e1; do run3d results/c2v/clean/stride4/beta$b --data $MESH --beta $b; done
    # noisy variants (meshes: make check-forward VARIANT=gaussian|outlier)
    G=data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_Gaussian_Noisy10_seed42_stride4.vtkhdf
    O=data/C2V_brain/Realistic_permeableTwoSource_noVent_structured_outlier_Noisy1_seed42_stride4.vtkhdf
    for b in 1e1 3e1; do run3d results/c2v/gaussian/stride4/beta$b --data $G --beta $b; done
    for b in 1e1 1e2; do run3d results/c2v/outlier/stride4/beta$b --data $O --beta $b; done
    # optimizers at 0.4 mm, beta 10: curl + R (63 min, 12 GB), BDM + R with AMG (13 min)
    run3d results/c2v/clean/stride4_curl/beta1e1 --data $MESH --beta 1e1 --velocity-space curl \
        --optimizer moola --inner-product regularization --maxiter 100
    run3d results/c2v/clean/stride4_bdm_riesz/beta1e1 --data $MESH --beta 1e1 --optimizer moola \
        --inner-product regularization --riesz-solver amg --maxiter 100
    # 0.2 mm, beta 10, both at once with 3 ranks each (~6 h). The scipy run was stopped by hand
    # after 550 evaluations; make_figures.py reads only its log.
    NP=3 run3d results/c2v/clean/stride2/beta1e1 --data $MESH02 --beta 1e1 &
    NP=3 run3d results/c2v/clean/stride2_bdm_riesz/beta1e1 --data $MESH02 --beta 1e1 --optimizer moola \
        --inner-product regularization --riesz-solver amg --maxiter 200 &

### A.4 The original code (sections 1–2; current scripts)

    git clone https://github.com/bzapf/braintransport ../braintransport && git -C ../braintransport checkout 870c7ee
    pixi install -e legacy                                       # FEniCS 2019
    pixi run python src/invert_velocity_paper.py --n-steps 1 --maxiter 80 \
        --output results/validation/synthetic_1step --export results/validation/synthetic_1step.npz
    pixi run -e legacy python literature/validate_against_braintransport.py ../braintransport \
        results/validation/synthetic_1step.npz
    pixi run python literature/check_original_tau.py ../braintransport   # tau and D units
    pixi run python literature/pi_groups.py                              # Peclet and Fourier numbers

### A.5 The earlier note (its tables and figures, from the results above)

In a worktree of the tag, with this checkout's `results/` and pixi environment (git-ignored `build/`):

    git worktree add build/experiments-note experiments-2026-12
    ln -s "$PWD/results" build/experiments-note/results
    PY="$PWD/.pixi/envs/default/bin/python"
    (cd build/experiments-note && $PY src/make_figures.py && cd note && latexmk -pdf note.tex)
    # build/experiments-note/note/note.pdf; afterwards: git worktree remove --force build/experiments-note
