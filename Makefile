# Codes behind the Letter "A Femtoscopic Knee as a Test of the Quark-Gluon Plasma Speed of Sound"
# and its Supplemental Material.
#
#   make                 figures and tables from the stored checkpoints (about 2 minutes)
#   make libs            compile the two C++ solvers (shared libraries loaded from Python via ctypes)
#   make data            re-run all simulations that produce the checkpoints (slow; the 2+1D steps dominate)
#   make glauber-events  regenerate the Monte Carlo Glauber initial states in glauber/events (about 12 minutes)
#   make pdf             compile $(VERSION)/main.pdf and supplement.pdf (needs RevTeX 4.2; working folder only)
#   make clean           remove the compiled libraries, LaTeX by-products and the generated figures
#
# The paper scripts live in paper/ in the GitHub repository and in the current version folder
# (e.g. prl_v7/) in the working folder. VERSION is paper/ if that folder exists, otherwise prl_v7;
# override with e.g.  make VERSION=prl_v8
#
# Requirements: Python >= 3.10 with numpy >= 2.0, scipy and matplotlib;
# for `make libs` and `make data` also a C++17 compiler with OpenMP.
#
# Results  <-  script:
#   Fig. 1 and Fig. 2 of the Letter ($(VERSION)/figs/)  <- $(VERSION)/make_figures.py
#   Supplement Fig. S1 (c_s^2 of the EoS)             <- $(VERSION)/make_eos_figure.py
#   Supplement Table I (lifetime relation)            <- letter_calc/verify_lifetime.py
#   Supplement Tables II-IV, Sec. VI b-scans          <- $(VERSION)/build_tables.py
#   Supplement Sec. VI hadron-gas exponent gamma      <- letter_calc/dynamical_fo_estimate.py
#   Supplement Sec. VI freeze-out feedback term       <- letter_calc/tf_feedback.py
#   Initial-state x_R, x_Q (Supplement Sec. V)        <- glauber/analysis.py
#
# Checkpoints  <-  producing script:
#   hydro/cscan.json                     <- hydro/cscan.py                (1+1D perfect fluid, constant c_s^2, x scans)
#   hydro/lscan.json                     <- hydro/lscan.py                (1+1D perfect fluid, lattice EoS variants)
#   letter_calc/viscous1d_results.json   <- letter_calc/viscous_perturb.py (1+1D DNMR; solver in viscous_scan.py + viscous1d.cpp)
#   letter_calc/bscan2d.json             <- letter_calc/test_hydro2d.py   (2+1D smooth b-scan + 1+1D validation; hydro2d.cpp)
#   letter_calc/bscan2d_mc.json          <- letter_calc/bscan_mc_2d.py    (2+1D b-scan on event-averaged MC Glauber profiles)
#   letter_calc/fluct2d_*.json           <- letter_calc/fluct2d_study.py  (2+1D event-by-event, 5 models + pure rescaling)
#   letter_calc/fluct2d_summary.json     <- letter_calc/analyze_fluct2d.py (regressions; uses x_R, x_Q of glauber/analysis.py)
#   glauber/events/fe_*.npy              <- glauber/mcg.py                (25 000 initial states per model)

VERSION  ?= $(if $(wildcard paper/make_figures.py),paper,prl_v7)
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -march=native
OMPFLAGS ?= -fopenmp
PYTHON   ?= python3
LATEX    ?= pdflatex -interaction=nonstopmode
FLUCT_MODELS ?= two_comp p0_base p0_w09 p0_k30 p1_wn

LIBS = letter_calc/libviscous1d.so letter_calc/libhydro2d.so

.PHONY: all analysis figures tables pdf data libs glauber-events clean

all: analysis figures tables

# ---- fast targets: work from the stored checkpoints ----------------------------
analysis:
	$(PYTHON) letter_calc/analyze_fluct2d.py

figures:
	$(PYTHON) $(VERSION)/make_figures.py
	$(PYTHON) $(VERSION)/make_eos_figure.py

tables:
	$(PYTHON) $(VERSION)/build_tables.py
	$(PYTHON) letter_calc/verify_lifetime.py
	$(PYTHON) letter_calc/dynamical_fo_estimate.py
	$(PYTHON) letter_calc/tf_feedback.py
	$(PYTHON) glauber/analysis.py

# The Letter embeds the Supplement pages (\supppage), so main.pdf depends on supplement.pdf.
pdf: $(VERSION)/main.pdf

$(VERSION)/supplement.pdf: $(VERSION)/supplement.tex $(VERSION)/figs/figS1_eos.pdf
	cd $(VERSION) && $(LATEX) supplement.tex && $(LATEX) supplement.tex

$(VERSION)/main.pdf: $(VERSION)/main.tex $(VERSION)/supplement.pdf $(VERSION)/figs/fig1_rays.pdf $(VERSION)/figs/fig2_knee.pdf
	cd $(VERSION) && $(LATEX) main.tex && $(LATEX) main.tex

# ---- slow targets: regenerate the checkpoints from scratch ------------------------
libs: $(LIBS)

letter_calc/libviscous1d.so: letter_calc/viscous1d.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

letter_calc/libhydro2d.so: letter_calc/hydro2d.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@

# MC Glauber initial states (about 2 min per file); analysis.py then reproduces POP_STATS exactly
glauber-events:
	mkdir -p glauber/events
	cd glauber/events && $(PYTHON) ../mcg.py 31 1.6 0 25000 0.6 0.5 0
	cd glauber/events && $(PYTHON) ../mcg.py 32 1.6 0 25000 0.6 0.9 0
	cd glauber/events && $(PYTHON) ../mcg.py 33 1.6 1 25000 0.6 0.5 0
	cd glauber/events && $(PYTHON) ../mcg.py 34 1.6 1 25000 0.6 0.5 0.06
	cd glauber/events && $(PYTHON) ../mcg.py 35 1.0 0 25000 0.6 0.5 0
	cd glauber/events && $(PYTHON) ../mcg.py 36 3.0 0 25000 0.6 0.5 0

data: libs
	cd hydro && $(PYTHON) cscan.py
	cd hydro && $(PYTHON) lscan.py
	$(PYTHON) letter_calc/viscous_perturb.py
	$(PYTHON) letter_calc/test_hydro2d.py
	$(PYTHON) letter_calc/bscan_mc_2d.py
	OMP_NUM_THREADS=1 $(PYTHON) -u letter_calc/fluct2d_study.py pure_resc $(FLUCT_MODELS)
	$(PYTHON) letter_calc/analyze_fluct2d.py

clean:
	rm -f $(LIBS)
	cd $(VERSION) && rm -f *.aux *.log *.out *.toc *.bbl *.blg *.synctex.gz *Notes.bib
	rm -f $(VERSION)/figs/*.pdf $(VERSION)/figs/*.png
