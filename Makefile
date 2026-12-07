# Codes behind the Letter "A Femtoscopic Knee as a Test of the Quark-Gluon Plasma Speed of Sound"
# and its Supplemental Material.
#
#   make                 figures and tables from the stored checkpoints (about 2 minutes)
#   make libs            compile the two C++ solvers (shared libraries loaded from Python via ctypes)
#   make data            re-run all simulations that produce the checkpoints (slow; the 2+1D steps dominate)
#   make glauber-events  regenerate the Monte Carlo Glauber initial states in glauber/events (about 12 minutes)
#   make clean           remove the compiled libraries and the generated figures
#
# Requirements: Python >= 3.10 with numpy >= 2.0, scipy and matplotlib;
# for `make libs` and `make data` also a C++17 compiler with OpenMP.
#
# Results  <-  script:
#   Fig. 1 and Fig. 2 of the Letter (paper/figs/)     <- paper/make_figures.py
#   Supplement Table I (lifetime relation)            <- letter_calc/verify_lifetime.py
#   Supplement Tables II-IV, Sec. VI b-scans          <- paper/build_tables.py
#   Supplement Sec. VI hadron-gas exponent gamma      <- letter_calc/dynamical_fo_estimate.py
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

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -march=native
OMPFLAGS ?= -fopenmp
PYTHON   ?= python3
FLUCT_MODELS ?= two_comp p0_base p0_w09 p0_k30 p1_wn

LIBS = letter_calc/libviscous1d.so letter_calc/libhydro2d.so

.PHONY: all analysis figures tables data libs glauber-events clean

all: analysis figures tables

# ---- fast targets: work from the stored checkpoints ----------------------------
analysis:
	$(PYTHON) letter_calc/analyze_fluct2d.py

figures:
	$(PYTHON) paper/make_figures.py

tables:
	$(PYTHON) paper/build_tables.py
	$(PYTHON) letter_calc/verify_lifetime.py
	$(PYTHON) letter_calc/dynamical_fo_estimate.py
	$(PYTHON) glauber/analysis.py

# ---- slow targets: regenerate the checkpoints from scratch ------------------------
libs: $(LIBS)

letter_calc/libviscous1d.so: letter_calc/viscous1d.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

letter_calc/libhydro2d.so: letter_calc/hydro2d.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@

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
	rm -rf paper/figs hydro/__pycache__ letter_calc/__pycache__ glauber/__pycache__
