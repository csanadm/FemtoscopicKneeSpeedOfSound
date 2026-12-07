"""Initial-state size-multiplicity correlations x_R and x_Q from the Monte Carlo Glauber events of mcg.py.

For each deposition model (b < 0.6 fm, 25 000 events) this prints
  x_R = d ln R_rms / d ln S   and   x_Q = d ln R_Q / d ln S
with bootstrap uncertainties, together with the c_s^2 that the CMS <pT> slope 0.241 would imply.
These population values anchor the event-by-event (2+1)D regressions of the Supplemental Material
(Sec. V): they are copied into POP_STATS of letter_calc/analyze_fluct2d.py. The k = 1.0 row is not
used there; it is kept so that the bootstrap random sequence, and hence every quoted uncertainty,
is reproduced exactly.

Columns of an event file: b, S, R, N_part, eps2, int s^1.25, int s^(4/3).
The event files are in events/ (regenerate them with `make glauber-events`).

Usage: python3 analysis.py [events_dir]
"""
import sys, os
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "events")
CS2 = 0.25           # cs2 used in the Q estimator (E25 = int s^(1+cs2))
SLOPE_CMS = 0.241
rng = np.random.default_rng(12345)


def slope_boot(x, y, nboot=400):
    s = np.polyfit(x, y, 1)[0]
    n = len(x)
    bs = [np.polyfit(x[j], y[j], 1)[0] for j in (rng.integers(0, n, n) for _ in range(nboot))]
    return s, np.std(bs)


def load(name):
    return np.load(os.path.join(D, name))


def x_R(d):
    return slope_boot(np.log(d[:, 1]), np.log(d[:, 2]))


def x_Q(d):
    """Q = (int s^(1+cs2) / int s) R^(-cs2);  d ln Q / d ln S = cs2 (1 - 3 x_Q)."""
    S, R, E25 = d[:, 1], d[:, 2], d[:, 5]
    lnQ = np.log(E25 / S) - CS2 * np.log(R)
    s, e = slope_boot(np.log(S), lnQ)
    return (1 - s / CS2) / 3, e / (3 * CS2)


ROWS = [  # label (tag in analyze_fluct2d.py), k, w, event file (b < 0.6 fm)
    ("p=0 (geometric mean)  [p0_base]", 1.6, 0.5, "fe_k1.6_p0.0_w0.5_tc0.0_seed31.npy"),
    ("p=0  [p0_w09]", 1.6, 0.9, "fe_k1.6_p0.0_w0.9_tc0.0_seed32.npy"),
    ("p=0  [not used]", 1.0, 0.5, "fe_k1.0_p0.0_w0.5_tc0.0_seed35.npy"),
    ("p=0  [p0_k30]", 3.0, 0.5, "fe_k3.0_p0.0_w0.5_tc0.0_seed36.npy"),
    ("p=1 (WN)  [p1_wn]", 1.6, 0.5, "fe_k1.6_p1.0_w0.5_tc0.0_seed33.npy"),
    ("two-component  [two_comp]", 1.6, 0.5, "fe_k1.6_p1.0_w0.5_tc0.06_seed34.npy"),
]

if __name__ == "__main__":
    print("Population x_R and x_Q  (b < 0.6 fm)")
    print(f"{'deposition':34s} {'k':>4s} {'w':>4s} {'n_ev':>6s}   {'x_R':>16s}   {'x_Q':>16s}   implied cs2")
    for lab, k, w, fn in ROWS:
        d = load(fn)
        xr, er = x_R(d)
        xq, eq = x_Q(d)
        print(f"{lab:34s} {k:4.1f} {w:4.1f} {len(d):6d}   {xr:+.4f} +- {er:.4f}   {xq:+.4f} +- {eq:.4f}   "
              f"{SLOPE_CMS / (1 - 3 * xq):.3f}")
