"""TRENTo-like Monte Carlo Glauber for Pb+Pb at 5.02 TeV: estimate the size-multiplicity
correlation x = dlnR/dlnS among ultracentral events above the knee.

Usage:  python3 mcg.py SEED k p NEVENTS [BMAX=3.0] [w=0.5] [tc=0]
  k: Gamma shape of the nucleon weights; p: TRENTo reduced-thickness parameter;
  w: nucleon width (fm); tc > 0 selects the two-component deposition (T_A+T_B)/2 + tc*T_A*T_B.
Writes fe_k{k}_p{p}_w{w}_tc{tc}_seed{SEED}.npy to the current directory, one row per event:
  b, S, R_rms, N_part, eps2, int s^1.25, int s^(4/3).
The event files in events/ were made with BMAX = 0.6 and NEVENTS = 25000 (see `make glauber-events`).
"""
import numpy as np, sys, json
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
A, Rws, aws = 208, 6.62, 0.546
sigNN = 6.76          # fm^2 (67.6 mb)
dmax2 = sigNN / np.pi
w = 0.5               # nucleon width
grid = np.linspace(-12, 12, 121); dx = grid[1] - grid[0]
X, Y = np.meshgrid(grid, grid, indexing="ij")

def sample_nucleus():
    out = []
    while len(out) < A:
        r = rng.uniform(0, 3 * Rws, 4 * A)
        acc = rng.uniform(0, 1, 4 * A) < r**2 / (1 + np.exp((r - Rws) / aws)) / (3 * Rws)**2
        r = r[acc]
        ct = rng.uniform(-1, 1, len(r)); ph = rng.uniform(0, 2 * np.pi, len(r)); st = np.sqrt(1 - ct**2)
        out += list(np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph)]))
    return np.array(out[:A])

def thickness(pos, gam):
    ex = np.exp(-(grid[None, :] - pos[:, 0:1])**2 / (2 * w * w))
    ey = np.exp(-(grid[None, :] - pos[:, 1:2])**2 / (2 * w * w))
    return (ex * gam[:, None]).T @ ey / (2 * np.pi * w * w)

def event(b, k, p, tc=0.0):
    a = sample_nucleus() + np.array([b / 2, 0]); bb = sample_nucleus() - np.array([b / 2, 0])
    d2 = ((a[:, None, :] - bb[None, :, :])**2).sum(-1)
    coll = d2 < dmax2
    pa, pb = coll.any(1), coll.any(0)
    ga = rng.gamma(k, 1 / k, pa.sum()); gb = rng.gamma(k, 1 / k, pb.sum())
    TA, TB = thickness(a[pa], ga), thickness(bb[pb], gb)
    if tc > 0:
        s = 0.5 * (TA + TB) + tc * TA * TB          # two-component (wounded + binary-like)
    elif p == 0:
        s = np.sqrt(TA * TB)
    else:
        eps = 1e-12
        s = (0.5 * ((TA + eps) ** p + (TB + eps) ** p)) ** (1.0 / p)
        s = np.where((TA < 1e-9) | (TB < 1e-9), 0.0, s) if p < 0 else s
    S = s.sum() * dx * dx
    xc, yc = (X * s).sum() / s.sum(), (Y * s).sum() / s.sum()
    R2 = (((X - xc)**2 + (Y - yc)**2) * s).sum() / s.sum()
    e2 = abs((((X - xc) + 1j * (Y - yc))**2 * s).sum()) / (R2 * s.sum())
    E25 = (s ** 1.25).sum() * dx * dx
    E33 = (s ** (4.0 / 3.0)).sum() * dx * dx
    return S, np.sqrt(R2), pa.sum() + pb.sum(), e2, E25, E33

if __name__ == "__main__":
    k, p, n = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    bmax = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
    w = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    tc = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    bs = bmax * np.sqrt(rng.uniform(0, 1, n))
    res = np.array([(b, *event(b, k, p, tc)) for b in bs])
    np.save(f"fe_k{k}_p{p}_w{w}_tc{tc}_seed{sys.argv[1]}.npy", res)
    print("done", res.shape)
