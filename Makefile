export PYTHONDONTWRITEBYTECODE := 1
export VECLIB_MAXIMUM_THREADS := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

PYTHON ?= .venv-comparisons/bin/python
WORKERS ?= 6
TECTONIC_FLAGS ?=

.PHONY: help setup test lean check reproduce-foundations reproduce-gantry reproduce figures paper supplement arxiv site serve-site clean

help:
	@echo "test                   run core mathematical unit tests for ctransition"
	@echo "lean                   compile Lean 4 formalization package (lean/CTransition.lean)"
	@echo "check                  verify core math, archived benchmarks, paper, and website"
	@echo "reproduce-foundations  regenerate Section 4.1 exact & calibration results"
	@echo "reproduce-gantry       regenerate Section 4.2 corrected controls, forecasts and independent replay"
	@echo "figures                rebuild vector figures and LaTeX tables from CSV results"
	@echo "paper                  compile arXiv manuscript (paper/main.pdf)"
	@echo "supplement             compile standalone derivations (supplement/derivations.pdf)"
	@echo "arxiv                  package AutoTeX source bundle (build/variational_dynamics_arxiv.tar.gz)"
	@echo "site                   build self-contained static website in build/site/"
	@echo "serve-site             serve build/site/ locally at http://localhost:8000"
	@echo "clean                  remove temporary caches and build/site/"

setup:
	$(PYTHON) -m pip install -r requirements-lock.txt
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

test:
	$(PYTHON) -m unittest tests.test_ctransition_core -v

lean:
	lake --dir lean build

check:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

reproduce-foundations:
	$(PYTHON) experiments/foundations.py

reproduce-gantry:
	WORKERS=$(WORKERS) $(PYTHON) -m benchmark.run
	WORKERS=$(WORKERS) $(PYTHON) -m benchmark.independent
	PYTHON=$(PYTHON) sh benchmark/checks.sh

reproduce: reproduce-foundations reproduce-gantry

figures:
	$(PYTHON) tools/make_figures.py

paper:
	$(PYTHON) tools/compile_tex.py paper/main.tex

supplement:
	$(PYTHON) tools/compile_tex.py supplement/derivations.tex

arxiv: paper supplement
	$(PYTHON) tools/build_arxiv.py

site:
	$(PYTHON) tools/build_site.py

serve-site: site
	$(PYTHON) -m http.server --directory build/site 8000

clean:
	$(PYTHON) tools/clean.py
