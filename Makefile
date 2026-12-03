# Runs, figures and note. `make` lists the targets.
#
# The runs take long (synthetic: minutes to an hour each; C2V 0.4 mm: up to an hour each), so a run is
# only made when its result file is missing. Changing a script does NOT start the runs again: delete the
# results (or use `make -B <target>`) to repeat them. Independent runs go in parallel with `make -j N`.

PYTHON = pixi run python
# MPI ranks per C2V run
NP ?= 1
# github.com/Vaezi92/C2V_brain (git LFS)
C2V_REPO ?= ../C2V_brain
# github.com/bzapf/braintransport, checked at 870c7ee
BRAINTRANSPORT ?= ../braintransport

# C2V data (C2V_brain/Synthetic_data): clean, 10 % Gaussian noise, 1 % outliers. The noisy data are
# used as they are, without denoising, as the comparison asks.
C2V_DATA = data/C2V_brain
C2V_STEM = Realistic_permeableTwoSource_noVent_structured
CSV_clean = $(C2V_DATA)/$(C2V_STEM).csv
CSV_gaussian = $(C2V_DATA)/$(C2V_STEM)_Gaussian_Noisy10_seed42.csv
CSV_outlier = $(C2V_DATA)/$(C2V_STEM)_outlier_Noisy1_seed42.csv
# 0.4 mm meshes (with the data)
MESH_clean = $(CSV_clean:.csv=_stride4.vtkhdf)
MESH_gaussian = $(CSV_gaussian:.csv=_stride4.vtkhdf)
MESH_outlier = $(CSV_outlier:.csv=_stride4.vtkhdf)
# 0.2 mm mesh (clean data only)
MESH_clean_02 = $(CSV_clean:.csv=_stride2.vtkhdf)

# The runs in note/note.pdf (src/make_figures.py reads them)
GRIDS = 24 48 96
BETAS = 1e-3 1e-2 1e-1
BETA_GRID = $(foreach n,$(GRIDS),$(foreach b,$(BETAS),results/synthetic/beta_grid/n$(n)_beta$(b).npz))
FULL_H1 = $(foreach b,1e-4 1e-3 1e-2,results/synthetic/full_H1/n48_beta$(b).npz)
MOOLA = $(foreach n,$(GRIDS),results/synthetic/moola/n$(n)_beta1e-2.npz)
CURL = $(foreach n,$(GRIDS),results/synthetic/curl/n$(n)_beta1e-2.npz)
BDM_RIESZ = $(foreach n,$(GRIDS),results/synthetic/bdm_riesz/n$(n)_beta1e-2.npz)
RIESZ_WEIGHTS = 1e0 1e2 1e4 1e6
RIESZ = $(foreach n,24 96,$(foreach w,$(RIESZ_WEIGHTS),results/synthetic/riesz_weight/n$(n)_w$(w).npz))
C2V_BETAS = 1e-3 1e-2 1e-1 1e0 3e0 1e1
c2v_runs = $(foreach b,$(C2V_BETAS),results/c2v/$(1)/stride4/beta$(b)/slice.npz)

# n48_beta1e-2 -> 48 and 1e-2
cells = $(word 1,$(subst _beta, ,$(1)))
beta = $(word 2,$(subst _beta, ,$(1)))
# 24_w1e2 -> 24 and 1e2
w_cells = $(word 1,$(subst _w, ,$(1)))
weight = $(word 2,$(subst _w, ,$(1)))

.PHONY: help install synthetic c2v c2v-noisy c2v-curl c2v-bdm-riesz c2v-02 figures note taylor check-forward validate check-tau pi-groups lint clean

help:
	@echo "make install        pixi environment"
	@echo "make synthetic      synthetic 2D runs of the note (results/synthetic/)"
	@echo "make c2v            C2V beta sweep at 0.4 mm, clean data (results/c2v/clean/); NP=<ranks> per run"
	@echo "make c2v-noisy      the same on the two noisy variants (results/c2v/{gaussian,outlier}/)"
	@echo "make c2v-curl       C2V 0.4 mm, clean, beta 10: phi = curl A with the regularization's Riesz map"
	@echo "make c2v-bdm-riesz  the same with BDM and the map on m, solved by AMG"
	@echo "make c2v-02         C2V 0.2 mm, beta 10: scipy against BDM + AMG map (NP=3)"
	@echo "make figures        tables and figures of the note, from the runs"
	@echo "make note           note/note.pdf (makes the runs and figures first if missing)"
	@echo "make taylor         Taylor test of the gradient (synthetic, quick)"
	@echo "make check-forward  C2V: misfit with phi = 0 and with the reference velocity; VARIANT=gaussian|outlier"
	@echo "make validate       compare with the original braintransport code (literature/)"
	@echo "make check-tau      the tau and D-units findings in the original code (literature/)"
	@echo "make pi-groups      Peclet and Fourier numbers (literature/)"
	@echo "make lint           ruff check and format check (settings in ruff.toml)"
	@echo "make clean          LaTeX auxiliary files"
	@echo "Example: make -j 6 c2v   (six C2V runs at once, about an hour)"
	@echo "         make -j 12 c2v-noisy   (twelve runs at once)"

install:
	pixi install

# --- Synthetic 2D (src/invert_velocity.py) ---------------------------------------------------------
synthetic: $(BETA_GRID) $(FULL_H1) $(MOOLA) $(CURL) $(BDM_RIESZ) $(RIESZ)

results/synthetic/beta_grid/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --cells $(call cells,$*) --beta $(call beta,$*) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

results/synthetic/full_H1/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --regularization H1 --cells $(call cells,$*) --beta $(call beta,$*) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

results/synthetic/moola/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --optimizer moola --inner-product H1 --maxiter 200 \
		--cells $(call cells,$*) --beta $(call beta,$*) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

# phi = curl psi (no projection), moola with the regularization's inner product as Riesz map
results/synthetic/curl/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --velocity-space curl --optimizer moola --inner-product regularization \
		--maxiter 200 --cells $(call cells,$*) --beta $(call beta,$*) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

# Control: BDM (phi = P m) with the same Riesz map on m, not on phi
results/synthetic/bdm_riesz/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --velocity-space BDM --optimizer moola --inner-product regularization \
		--maxiter 200 --cells $(call cells,$*) --beta $(call beta,$*) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

# The weight of the L2 term in that Riesz map: 40 iterations each
results/synthetic/riesz_weight/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --velocity-space curl --optimizer moola --inner-product regularization \
		--riesz-weight $(call weight,$*) --maxiter 40 --cells $(call w_cells,$*) --beta 1e-2 \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

taylor:
	$(PYTHON) src/invert_velocity.py --taylor --maxiter 1 --output results/synthetic/taylor

# --- C2V_brain 3D (src/invert_velocity_c2v.py) -----------------------------------------------------
c2v: $(call c2v_runs,clean)
c2v-noisy: $(call c2v_runs,gaussian) $(call c2v_runs,outlier)

# One run: results/c2v/<variant>/stride4/beta<B>/, log in .../beta<B>.log. $(1) is the mesh.
c2v_run = mkdir -p $(@D) && pixi run mpirun -n $(NP) python src/invert_velocity_c2v.py --data $(1) --beta $* \
	--output $(@D) > $(@D).log 2>&1

results/c2v/clean/stride4/beta%/slice.npz: | $(MESH_clean) src/invert_velocity_c2v.py
	$(call c2v_run,$(MESH_clean))
results/c2v/gaussian/stride4/beta%/slice.npz: | $(MESH_gaussian) src/invert_velocity_c2v.py
	$(call c2v_run,$(MESH_gaussian))
results/c2v/outlier/stride4/beta%/slice.npz: | $(MESH_outlier) src/invert_velocity_c2v.py
	$(call c2v_run,$(MESH_outlier))

# phi = curl A (A in NCE_2), moola with the regularization's inner product as Riesz map, 100 iterations
c2v-curl: results/c2v/clean/stride4_curl/beta1e1/slice.npz
results/c2v/clean/stride4_curl/beta%/slice.npz: | $(MESH_clean) src/invert_velocity_c2v.py
	mkdir -p $(@D) && pixi run mpirun -n $(NP) python src/invert_velocity_c2v.py --data $(MESH_clean) --beta $* \
		--velocity-space curl --optimizer moola --inner-product regularization --maxiter 100 \
		--output $(@D) > $(@D).log 2>&1

# BDM with the regularization's Riesz map on m, solved by CG + BoomerAMG (scales to fine meshes)
c2v-bdm-riesz: results/c2v/clean/stride4_bdm_riesz/beta1e1/slice.npz
results/c2v/clean/stride4_bdm_riesz/beta%/slice.npz: | $(MESH_clean) src/invert_velocity_c2v.py
	mkdir -p $(@D) && pixi run mpirun -n $(NP) python src/invert_velocity_c2v.py --data $(MESH_clean) --beta $* \
		--optimizer moola --inner-product regularization --riesz-solver amg --maxiter 100 \
		--output $(@D) > $(@D).log 2>&1

# 0.2 mm, beta 10 (as 0.4 mm; the discrepancy principle wants less: reference misfit 0.047):
# scipy + BDM against moola + BDM with the AMG Riesz map. Each MPI rank keeps ~2 cores busy (MPI
# polling), so keep 2 x NP x (runs at once) below the core count: make -j 2 NP=3 c2v-02 on 15 cores.
c2v-02: results/c2v/clean/stride2/beta1e1/slice.npz results/c2v/clean/stride2_bdm_riesz/beta1e1/slice.npz
results/c2v/clean/stride2/beta%/slice.npz: | $(MESH_clean_02) src/invert_velocity_c2v.py
	$(call c2v_run,$(MESH_clean_02))
results/c2v/clean/stride2_bdm_riesz/beta%/slice.npz: | $(MESH_clean_02) src/invert_velocity_c2v.py
	mkdir -p $(@D) && pixi run mpirun -n $(NP) python src/invert_velocity_c2v.py --data $(MESH_clean_02) --beta $* \
		--optimizer moola --inner-product regularization --riesz-solver amg --maxiter 200 \
		--output $(@D) > $(@D).log 2>&1

VARIANT ?= clean
check-forward: | $(MESH_$(VARIANT))
	$(PYTHON) src/invert_velocity_c2v.py --data $(MESH_$(VARIANT)) --check-forward

# Mesh and data in one VTKHDF file. Also: make data/C2V_brain/<stem>_stride2.vtkhdf (0.2 mm)
# SECONDARY: keep the meshes (make deletes files it builds only on the way to a target).
.SECONDARY: $(MESH_clean) $(MESH_gaussian) $(MESH_outlier)
$(C2V_DATA)/%_stride4.vtkhdf: $(C2V_DATA)/%.csv
	$(PYTHON) src/make_c2v_mesh.py --csv $*.csv --stride 4
$(C2V_DATA)/%_stride2.vtkhdf: $(C2V_DATA)/%.csv
	$(PYTHON) src/make_c2v_mesh.py --csv $*.csv --stride 2

# The clone needs git-lfs and is about 1.6 GB. It holds all three variants.
$(CSV_clean):
	test -d $(C2V_REPO) || git clone https://github.com/Vaezi92/C2V_brain $(C2V_REPO)
	mkdir -p $(C2V_DATA)
	cp $(C2V_REPO)/Synthetic_data/* $(C2V_DATA)/
$(CSV_gaussian) $(CSV_outlier): | $(CSV_clean)
	test -f $@

# --- Note --------------------------------------------------------------------------------------------
# The 3D optimizer runs (c2v-curl, c2v-bdm-riesz, c2v-02). The 0.2 mm scipy run is not listed: it was
# stopped by hand after 550 evaluations (5 h), and make_figures.py reads only its log.
C2V_OPTIMIZER = $(foreach d,stride4_curl stride4_bdm_riesz stride2_bdm_riesz,results/c2v/clean/$(d)/beta1e1/slice.npz)
figures: $(BETA_GRID) $(FULL_H1) $(MOOLA) $(CURL) $(BDM_RIESZ) $(RIESZ) $(call c2v_runs,clean) $(C2V_OPTIMIZER)
	$(PYTHON) src/make_figures.py

note: figures
	cd note && latexmk -pdf -interaction=nonstopmode -quiet note.tex && latexmk -c note.tex

# --- Comparison with the original code (literature/) ------------------------------------------------
validate: results/validation/synthetic_1step.npz | $(BRAINTRANSPORT)
	pixi run -e legacy python literature/validate_against_braintransport.py $(BRAINTRANSPORT) $<

# The port in the paper's setup
results/validation/synthetic_1step.npz:
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --velocity-space CG --regularization H1 --beta 1e-4 --n-steps 1 \
		--maxiter 80 --output results/validation/synthetic_1step --export $@

check-tau: | $(BRAINTRANSPORT)
	$(PYTHON) literature/check_original_tau.py $(BRAINTRANSPORT)

pi-groups:
	$(PYTHON) literature/pi_groups.py

$(BRAINTRANSPORT):
	git clone https://github.com/bzapf/braintransport $@ && git -C $@ checkout 870c7ee

lint:
	uvx ruff check .
	uvx ruff format --check .

clean:
	cd note && latexmk -c note.tex
