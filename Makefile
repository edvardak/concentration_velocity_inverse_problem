# Velocity from tracer concentration. `make` lists the targets.
#
#   1. make install                      the pixi environment
#   2. make test / make c2v              the main method (synthetic 2D test case / C2V 3D)
#   3. make note                         note/note.pdf
#
# A run is made only when its result file is missing; changing a script does NOT start it again
# (delete the result, or `make -B <target>`). The runs behind the note's tables and how to repeat
# them are in experiments_ran.md.

PYTHON = pixi run python
# MPI ranks per C2V run. Each rank keeps ~2 cores busy (MPI polling): keep 2 x NP below the core count.
NP ?= 1

# C2V run: VARIANT clean|gaussian|outlier, STRIDE 4 (0.4 mm) | 2 (0.2 mm) | 1 (0.1 mm, the data's
# resolution), BETA (10 at 0.4 mm by the discrepancy principle; see `make check-forward`)
VARIANT ?= clean
STRIDE ?= 4
BETA ?= 1e1

# C2V data: github.com/Vaezi92/C2V_brain (git LFS, about 1.6 GB, all three variants)
C2V_REPO ?= ../C2V_brain
C2V_DATA = data/C2V_brain
C2V_STEM = Realistic_permeableTwoSource_noVent_structured
CSV_clean = $(C2V_DATA)/$(C2V_STEM).csv
CSV_gaussian = $(C2V_DATA)/$(C2V_STEM)_Gaussian_Noisy10_seed42.csv
CSV_outlier = $(C2V_DATA)/$(C2V_STEM)_outlier_Noisy1_seed42.csv
CSV = $(CSV_$(VARIANT))
MESH = $(CSV:.csv=$(if $(filter 1,$(STRIDE)),,_stride$(STRIDE)).vtkhdf)

TEST = $(foreach n,24 48 96,results/main/test/n$(n)_beta1e-2.npz)
C2V = results/main/c2v/$(VARIANT)/stride$(STRIDE)/beta$(BETA)/slice.npz
PAPER = results/paper/n48_beta1e-4.npz

.PHONY: help install test c2v paper taylor check-forward note figures lint clean

help:
	@echo "make install        pixi environment (DOLFINx, dolfinx-adjoint, moola, ...)"
	@echo ""
	@echo "Main method (src/invert_velocity.py, src/invert_velocity_c2v.py):"
	@echo "make test           synthetic 2D test case, beta 1e-2 on 24, 48, 96 grids (results/main/test/; minutes)"
	@echo "make c2v            C2V brain (results/main/c2v/); downloads the data and builds the mesh if missing"
	@echo "                    options: VARIANT=clean|gaussian|outlier STRIDE=4|2|1 BETA=1e1 NP=<MPI ranks>"
	@echo "make check-forward  C2V: misfit at phi = 0 and at the reference velocity (the target for BETA)"
	@echo "make taylor         Taylor test of the gradient (synthetic, seconds)"
	@echo ""
	@echo "The paper's method, errors fixed (src/invert_velocity_paper.py):"
	@echo "make paper          synthetic 2D, 48 x 48 (results/paper/)"
	@echo ""
	@echo "Note:"
	@echo "make note           note/note.pdf (from the committed tables and figures)"
	@echo "make figures        the note's tables and figures (note/figures/), making the runs first if missing"
	@echo "make lint           ruff check and format check (settings in ruff.toml)"
	@echo "make clean          LaTeX auxiliary files"

install:
	pixi install

# --- Main method ---------------------------------------------------------------------------------------
test: $(TEST)
results/main/test/n%.npz: | src/invert_velocity.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity.py --cells $(word 1,$(subst _beta, ,$*)) --beta $(word 2,$(subst _beta, ,$*)) \
		--output $(basename $@) --export $@ > $(basename $@).log 2>&1

c2v: $(C2V)
$(C2V): | $(MESH) src/invert_velocity_c2v.py
	mkdir -p $(@D) && pixi run mpirun -n $(NP) python src/invert_velocity_c2v.py --data $(MESH) --beta $(BETA) \
		--output $(@D) > $(@D).log 2>&1

check-forward: | $(MESH)
	$(PYTHON) src/invert_velocity_c2v.py --data $(MESH) --check-forward

taylor:
	$(PYTHON) src/invert_velocity.py --taylor --maxiter 1 --output results/main/taylor

# --- The paper's method --------------------------------------------------------------------------------
paper: $(PAPER)
$(PAPER): | src/invert_velocity_paper.py
	@mkdir -p $(@D)
	$(PYTHON) src/invert_velocity_paper.py --cells 48 --beta 1e-4 --output $(basename $@) --export $@ \
		> $(basename $@).log 2>&1

# --- C2V data and meshes -------------------------------------------------------------------------------
# Mesh and data in one VTKHDF file, one Q1 dof per kept voxel. SECONDARY: make keeps it.
.SECONDARY: $(MESH)
$(MESH): | $(CSV)
	$(PYTHON) src/make_c2v_mesh.py --csv $(notdir $(CSV)) --stride $(STRIDE)

$(CSV_clean):
	test -d $(C2V_REPO) || git clone https://github.com/Vaezi92/C2V_brain $(C2V_REPO)
	mkdir -p $(C2V_DATA)
	cp $(C2V_REPO)/Synthetic_data/* $(C2V_DATA)/
$(CSV_gaussian) $(CSV_outlier): | $(CSV_clean)
	test -f $@

# --- Note ----------------------------------------------------------------------------------------------
note:
	cd note && latexmk -pdf -interaction=nonstopmode -quiet note.tex && latexmk -c note.tex

# From `make test` and `make c2v` with the default VARIANT, STRIDE and BETA
figures: $(TEST) results/main/c2v/clean/stride4/beta1e1/slice.npz
	$(PYTHON) note/make_figures.py

lint:
	uvx ruff check .
	uvx ruff format --check .

clean:
	cd note && latexmk -c note.tex
