# FemtoscopicKneeSpeedOfSound

Numerical codes and stored results for the Letter

> **M. Csanád, *A Femtoscopic Knee as a Test of the Quark–Gluon Plasma Speed of Sound*,** arXiv:XXXX.XXXXX

and its Supplemental Material.

The speed of sound of the quark–gluon plasma has been extracted from the rise of the mean transverse momentum $\langle p_T\rangle$ with multiplicity $N$ in ultracentral heavy-ion collisions. The Letter shows that boost-invariant perfect-fluid hydrodynamics is invariant under a space-time dilation, so that every momentum-space slope carries the same factor $1-3x$, where $x$ is the size–multiplicity correlation. Femtoscopic radii respond differently. The femtoscopic volume $V_{\rm HBT}\propto N$ must therefore break at the same multiplicity knee as $\langle p_T\rangle$, with a reduced slope fixed by the measured $\langle p_T\rangle$ slope.

This repository contains the hydrodynamic calculations behind the numerical checks and both figures:
- (1+1)D boost-invariant perfect-fluid hydrodynamics for constant $c_s^2$ and lattice-QCD equations of state
- (1+1)D second-order viscous (DNMR) hydrodynamics with shear and bulk viscosity and $\delta f$ corrections
- (2+1)D event-by-event perfect-fluid hydrodynamics on Monte Carlo Glauber / TRENTo-type initial states

In each case, thermal-pion $\langle p_T\rangle$ and Gaussian HBT radii are computed on the freeze-out isotherm.

## Repository layout

```
Makefile                   build and run targets (see below)
hydro/                     (1+1)D perfect-fluid hydrodynamics (Python)
  eos.py                   HotQCD lattice EoS and its modified variants (stiffened, soft region removed)
  hydro.py                 solver, isothermal Cooper-Frye freeze-out, thermal-pion <pT>, Gaussian HBT radii
  cmodel.py                constant-c_s^2 EoS, Gaussian profiles, diagnostics at the center
  cscan.py, lscan.py       pure-rescaling and size-correlation scans -> cscan.json, lscan.json
letter_calc/               viscous and (2+1)D calculations
  viscous1d.cpp            (1+1)D DNMR viscous hydrodynamics (shared library, called via ctypes)
  viscous_scan.py          Python driver for viscous1d: freeze-out, <pT>, yield and HBT radii with delta f
  viscous_perturb.py       viscous scan -> viscous1d_results.json
  hydro2d.cpp              (2+1)D perfect-fluid hydrodynamics in Milne coordinates, marching-tetrahedra
                           freeze-out, Cooper-Frye <pT> and HBT radii (shared library, OpenMP)
  test_hydro2d.py          (2+1)D vs (1+1)D validation, smooth impact-parameter scan -> bscan2d.json
  bscan_mc_2d.py           impact-parameter scan on event-averaged MC Glauber profiles -> bscan2d_mc.json
  fluct2d_study.py         event-by-event (2+1)D hydro for five initial-state models -> fluct2d_*.json
  analyze_fluct2d.py       regressions over the 108 events -> fluct2d_summary.json
  verify_lifetime.py       numerical check of the lifetime relation (Supplement Table I)
  dynamical_fo_estimate.py temperature exponent of the hadron-gas density (Supplement Sec. VI)
  tf_feedback.py           self-consistent freeze-out-temperature drift (Supplement Sec. VI)
glauber/                   Monte Carlo Glauber initial states
  mcg.py                   event generator (TRENTo-like reduced thickness, Gamma-weighted nucleons)
  analysis.py              population correlations x_R, x_Q with bootstrap uncertainties
  events/                  25 000 initial states (b < 0.6 fm) for each deposition model
paper/
  make_figures.py          Figs. 1 and 2 of the Letter -> paper/figs/
  make_eos_figure.py       Supplement Fig. S1 (c_s^2 of the equations of state) -> paper/figs/
  build_tables.py          numbers of Supplement Tables II-IV and Sec. VI, read from the stored results
```

The `.json` files are the stored simulation results ("checkpoints") from which the figures and tables are made.

## Requirements

- Python ≥ 3.10 with numpy ≥ 2.0, scipy and matplotlib (tested with Python 3.10, numpy 2.2, scipy 1.15, matplotlib 3.10)
- To rerun the simulations: a C++17 compiler with OpenMP, e.g. `g++`. On macOS, use Homebrew GCC (`make CXX=g++-14 ...`) or install libomp for Apple Clang.

## Quick start

```bash
make
```

This reproduces every figure and table from the stored results in about two minutes, without compiling anything:

- `make analysis` reruns the event-by-event regressions (`letter_calc/fluct2d_summary.json`).
- `make figures` writes Figs. 1 and 2 of the Letter and Fig. S1 of the Supplement to `paper/figs/` (PDF and PNG).
- `make tables` prints Supplement Tables I–IV, the Sec. VI numbers, and the Glauber $x_R$, $x_Q$.

| Result | Script | Input |
|---|---|---|
| Fig. 1 | `paper/make_figures.py` | `hydro/cscan.json`, `hydro/lscan.json`, `letter_calc/viscous1d_results.json` |
| Fig. 2 | `paper/make_figures.py` | analytic, with the CMS knee parameters and $\langle p_T\rangle$ slope |
| Supplement Fig. S1 | `paper/make_eos_figure.py` | `hydro/eos.py` |
| Supplement Table I | `letter_calc/verify_lifetime.py` | runs (1+1)D hydrodynamics directly (about 1 min) |
| Supplement Table II | `paper/build_tables.py` | `hydro/cscan.json`, `hydro/lscan.json` |
| Supplement Table III | `paper/build_tables.py` | `letter_calc/viscous1d_results.json` |
| Supplement Table IV | `paper/build_tables.py` | `letter_calc/fluct2d_summary.json` |
| Supplement Sec. VI (impact-parameter scans, expansion-rate slope) | `paper/build_tables.py` | `letter_calc/bscan2d*.json`, `hydro/lscan.json` |
| Supplement Sec. VI (hadron-gas exponent $\gamma$) | `letter_calc/dynamical_fo_estimate.py` | – |
| Supplement Sec. VI (freeze-out feedback term $(\partial\ln\theta_f/\partial\ln T_f)_N$) | `letter_calc/tf_feedback.py` | runs (1+1)D hydrodynamics directly (about 1 min) |
| Initial-state $x_R$, $x_Q$ (Supplement Sec. V) | `glauber/analysis.py` | `glauber/events/*.npy` |

The $x_R$ and $x_Q$ values printed by `glauber/analysis.py` are entered in `POP_STATS` of `letter_calc/analyze_fluct2d.py`.

## Rerunning the simulations

```bash
make libs             # compile letter_calc/libviscous1d.so and letter_calc/libhydro2d.so
make data             # rerun every simulation and overwrite the stored results
make glauber-events   # regenerate glauber/events/ (about 2 min per model)
```

`make data` runs, in order:

| Stored result | Produced by |
|---|---|
| `hydro/cscan.json` | `hydro/cscan.py` (constant $c_s^2$, size-correlation and dilation scans) |
| `hydro/lscan.json` | `hydro/lscan.py` (lattice EoS and its variants) |
| `letter_calc/viscous1d_results.json` | `letter_calc/viscous_perturb.py` (about 2.5 min on 2 cores) |
| `letter_calc/bscan2d.json` | `letter_calc/test_hydro2d.py` |
| `letter_calc/bscan2d_mc.json` | `letter_calc/bscan_mc_2d.py` |
| `letter_calc/fluct2d_*.json` | `letter_calc/fluct2d_study.py` (5 models + pure rescaling; the slowest step) |
| `letter_calc/fluct2d_summary.json` | `letter_calc/analyze_fluct2d.py` |

`fluct2d_study.py` uses all CPU cores by default (set `NWORKERS` to change this) and should be run with `OMP_NUM_THREADS=1`, as the Makefile does. Running `viscous_scan.py` as a script performs an extended validation scan and writes a separate `viscous1d_scan.json`. The paper does not use that file.

Rerunning `viscous_perturb.py` reproduces the stored viscous slopes to $10^{-12}$, and `mcg.py` reproduces the stored Glauber events to $10^{-13}$.

## Conventions

- Units: fm and GeV.
- Freeze-out on the isotherm $T_f = 140$ MeV.
- $\langle p_T\rangle$ of thermal pions without kinematic cuts.
- HBT radii at $K_T = 0.3$ GeV, with 0.5 GeV also stored.
- Slopes: $a_X \equiv d\ln X/d\ln N$.
- Volumes: $V_{\rm HBT} \equiv R_{\rm out}R_{\rm side}R_{\rm long}$ and $V \equiv R_{\rm side}^2 R_{\rm long}$.

## Citation

If you use these codes, please cite the Letter:

```bibtex
@article{Csanad:2026femtoknee,
  author        = "Csan\'ad, M\'at\'e",
  title         = "{A Femtoscopic Knee as a Test of the Quark--Gluon Plasma Speed of Sound}",
  eprint        = "XXXX.XXXXX",
  archivePrefix = "arXiv",
  year          = "2026"
}
```
