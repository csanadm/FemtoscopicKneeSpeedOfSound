"""2+1D event-by-event fluctuating hydrodynamics study for ultracentral Pb+Pb collisions.
Supports running one or more models cleanly with multiprocessing (2 cores, OMP_NUM_THREADS=1)
and saving per-model JSON files so every result is checkpointed.

Usage:
  OMP_NUM_THREADS=1 python3 -u fluct2d_study.py pure_resc
  OMP_NUM_THREADS=1 python3 -u fluct2d_study.py two_comp p0_base p0_w09 p0_k30 p1_wn
"""
import os, sys, time, json
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
NWORKERS = int(os.environ.get("NWORKERS", os.cpu_count() or 2))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
sys.path.insert(0, HERE)
import numpy as np
from eos import EoS
from test_hydro2d import run_2d

A_PB, R_WS, A_WS = 208, 6.62, 0.546
SIG_NN = 6.76
DMAX2 = SIG_NN / np.pi
REF = 13600.0
TAU0 = 0.6
TF = 0.14

# Grid parameters (validated against 1+1D hydro.py)
DX = 0.16
LBOX = 17.6
NGRID = int(round(2 * LBOX / DX)) + 1
GRID = np.linspace(-LBOX, LBOX, NGRID)
X, Y = np.meshgrid(GRID, GRID)

_EOS = None
def get_eos():
    global _EOS
    if _EOS is None:
        _EOS = EoS("lattice")
    return _EOS


def sample_nucleus(rng):
    out = []
    while len(out) < A_PB:
        r = rng.uniform(0, 3 * R_WS, 4 * A_PB)
        acc = rng.uniform(0, 1, 4 * A_PB) < r**2 / (1.0 + np.exp((r - R_WS) / A_WS)) / (3 * R_WS)**2
        r = r[acc]
        ct = rng.uniform(-1, 1, len(r))
        ph = rng.uniform(0, 2 * np.pi, len(r))
        st = np.sqrt(1.0 - ct**2)
        out.append(np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph)]))
    return np.vstack(out)[:A_PB]


# Compact grid for fast pool metadata (nuclei fit comfortably inside [-11, 11] fm)
DX_POOL = 0.22
GRID_POOL = np.linspace(-11.0, 11.0, 101)
X_POOL, Y_POOL = np.meshgrid(GRID_POOL, GRID_POOL)


def make_profile(rng, b, k, p, w, tc, grid=GRID, Xg=X, Yg=Y, dx=DX):
    a = sample_nucleus(rng) + np.array([0.5 * b, 0.0])
    bb = sample_nucleus(rng) - np.array([0.5 * b, 0.0])
    d2 = ((a[:, None, :] - bb[None, :, :])**2).sum(-1)
    coll = d2 < DMAX2
    pa, pb = coll.any(1), coll.any(0)
    ga = rng.gamma(k, 1.0 / k, pa.sum())
    gb = rng.gamma(k, 1.0 / k, pb.sum())

    def thick(pos, gam):
        ex = np.exp(-(grid[None, :] - pos[:, 0:1])**2 / (2.0 * w * w))
        ey = np.exp(-(grid[None, :] - pos[:, 1:2])**2 / (2.0 * w * w))
        return (ey * gam[:, None]).T @ ex / (2.0 * np.pi * w * w)

    TA = thick(a[pa], ga)
    TB = thick(bb[pb], gb)
    if tc > 0.0:
        s = 0.5 * (TA + TB) + tc * TA * TB
    elif p == 0.0:
        s = np.sqrt(TA * TB)
    else:
        eps = 1e-12
        s = (0.5 * ((TA + eps)**p + (TB + eps)**p))**(1.0 / p)
        if p < 0.0:
            s = np.where((TA < 1e-9) | (TB < 1e-9), 0.0, s)

    s_sum = s.sum()
    S = s_sum * dx * dx
    xc = (Xg * s).sum() / s_sum
    yc = (Yg * s).sum() / s_sum
    R2 = (((Xg - xc)**2 + (Yg - yc)**2) * s).sum() / s_sum
    R = np.sqrt(R2)
    e2 = abs((((Xg - xc) + 1j * (Yg - yc))**2 * s).sum()) / (R2 * s_sum)
    E25 = (s**1.25).sum() * dx * dx
    return s, float(S), float(R), float(e2), float(E25)


def ols_slope_se(x, y):
    xm, ym = x - x.mean(), y - y.mean()
    sxx = np.dot(xm, xm)
    b = np.dot(xm, ym) / sxx
    resid = ym - b * xm
    se = np.sqrt(np.dot(resid, resid) / ((len(x) - 2) * sxx))
    return float(b), float(se)


def _worker_event(args):
    ev_seed, k, p, w, tc, scale_s = args
    eos = get_eos()
    r_ev = np.random.default_rng(int(ev_seed))
    b = 0.6 * np.sqrt(r_ev.uniform())
    s_raw, S, R, e2, E25 = make_profile(r_ev, b, k, p, w, tc)
    obs = run_2d(scale_s * s_raw, GRID, eos, tau0=TAU0, Tf=TF, fo_stride=4)
    return dict(
        b=float(b), S=float(S * scale_s * TAU0), R=float(R), e2=float(e2),
        Q=float((E25 / S) * R**(-0.25)), **obs
    )


def _worker_pure_resc(ev_seed):
    eos = get_eos()
    r_ev = np.random.default_rng(int(ev_seed))
    b = 0.6 * np.sqrt(r_ev.uniform())
    s_raw, S_raw, R, e2, E25 = make_profile(r_ev, b, 1.6, 0.0, 0.5, 0.0)
    scale_mid = (1.18 * REF) / (TAU0 * S_raw)
    fs = [1.10 / 1.18, 1.0, 1.26 / 1.18]
    rows = [run_2d(scale_mid * f * s_raw, GRID, eos, tau0=TAU0, Tf=TF, fo_stride=4) for f in fs]
    lnN = np.log([r["yield_"] for r in rows])
    sl = {k: float(np.polyfit(lnN, np.log([r[k] for r in rows]), 1)[0])
          for k in ("meanpt", "Ro03", "Rs03", "Rl03")}
    sl["V03"] = sl["Ro03"] + sl["Rs03"] + sl["Rl03"]
    sl["V2s03"] = 2.0 * sl["Rs03"] + sl["Rl03"]
    sl["pT_mid"] = rows[1]["meanpt"]
    sl["Sf_S0"] = rows[1]["S_fo"] / rows[1]["S_init"]
    return sl


MODEL_SPECS = {
    "two_comp": ("two-component",       1.6, 1.0, 0.5, 0.06, 101),
    "p0_base":  ("p=0, k=1.6, w=0.5",   1.6, 0.0, 0.5, 0.00, 102),
    "p0_w09":   ("p=0, k=1.6, w=0.9",   1.6, 0.0, 0.9, 0.00, 103),
    "p0_k30":   ("p=0, k=3.0, w=0.5",   3.0, 0.0, 0.5, 0.00, 104),
    "p1_wn":    ("p=1 (wounded nucl.)", 1.6, 1.0, 0.5, 0.00, 105),
}


def run_pure_resc(n_ev=8):
    t0 = time.time()
    rng = np.random.default_rng(777)
    seeds = rng.integers(0, 2**31 - 1, n_ev).tolist()
    with Pool(NWORKERS) as pool:
        res = pool.map(_worker_pure_resc, seeds)
    out = {
        "events": res,
        "mean": {k: float(np.mean([r[k] for r in res])) for k in res[0]},
        "se":   {k: float(np.std([r[k] for r in res]) / np.sqrt(len(res))) for k in res[0]},
    }
    json.dump(out, open(os.path.join(HERE, "fluct2d_pure_resc.json"), "w"), indent=2)
    m, s = out["mean"], out["se"]
    print(f"pure_resc ({n_ev} ev, {time.time()-t0:.1f}s): a_pT={m['meanpt']:.4f}+-{s['meanpt']:.4f} "
          f"a_o/s/l={m['Ro03']:.3f}/{m['Rs03']:.3f}/{m['Rl03']:.3f} a_VHBT={m['V03']:.4f}+-{s['V03']:.4f} "
          f"Sf/S0={m['Sf_S0']:.4f}", flush=True)


def _worker_pool_meta(args):
    ev_seed, k, p, w, tc = args
    r_ev = np.random.default_rng(int(ev_seed))
    b = 0.6 * np.sqrt(r_ev.uniform())
    _, S, R, e2, E25 = make_profile(r_ev, b, k, p, w, tc, GRID_POOL, X_POOL, Y_POOL, DX_POOL)
    return (b, S, R, e2, E25)


def run_model(tag, n_pool=1200):
    t0 = time.time()
    name, k, p, w, tc, seed = MODEL_SPECS[tag]
    rng = np.random.default_rng(seed)
    pool_seeds = rng.integers(0, 2**31 - 1, n_pool)
    with Pool(NWORKERS) as pool:
        pool_meta = np.array(pool.map(_worker_pool_meta, [(int(s), k, p, w, tc) for s in pool_seeds]))

    lnS_p = np.log(pool_meta[:, 1])
    lnR_p = np.log(pool_meta[:, 2])
    lnQ_p = np.log(pool_meta[:, 4] / pool_meta[:, 1]) - 0.25 * lnR_p
    xR_pop, xR_pop_se = ols_slope_se(lnS_p, lnR_p)
    sQ_pop, sQ_pop_se = ols_slope_se(lnS_p, lnQ_p)
    xQ_pop, xQ_pop_se = (1.0 - sQ_pop / 0.25) / 3.0, sQ_pop_se / 0.75

    mean_S = float(pool_meta[:, 1].mean())
    scale_s = (1.18 * REF) / (TAU0 * mean_S)

    # Heavily tail-weighted stratified selection strictly conditioned on S -> unbiased OLS, min SE!
    # 9 from bottom 5%, 2 from 40-60%, 9 from top 5% -> 20 events (~6.8 min on 2 cores, well within 10-min limit)
    order = np.argsort(pool_meta[:, 1])
    rng_sel = np.random.default_rng(seed + 999)
    strata = [(0.00, 0.05, 9), (0.40, 0.60, 2), (0.95, 1.00, 9)]
    sel_idx = []
    for qlo, qhi, ntake in strata:
        ilo, ihi = int(qlo * n_pool), int(qhi * n_pool)
        sel_idx.extend(rng_sel.choice(order[ilo:ihi], size=ntake, replace=False).tolist())

    tasks = [(int(pool_seeds[idx]), k, p, w, tc, scale_s) for idx in sel_idx]
    with Pool(NWORKERS) as pool:
        ev_data = pool.map(_worker_event, tasks)

    lnS_s = np.log([d["S"] for d in ev_data])
    lnN_s = np.log([d["yield_"] for d in ev_data])
    lnR_s = np.log([d["R"] for d in ev_data])
    lnQ_s = np.log([d["Q"] for d in ev_data])
    lnRQ_s = (lnS_s - 4.0 * lnQ_s) / 3.0
    lnpT_s = np.log([d["meanpt"] for d in ev_data])
    lnV_s = np.log([d["Ro03"] * d["Rs03"] * d["Rl03"] for d in ev_data])

    xR_sel, xR_sel_se = ols_slope_se(lnS_s, lnR_s)
    sQ_sel, sQ_sel_se = ols_slope_se(lnS_s, lnQ_s)
    xQ_sel, xQ_sel_se = (1.0 - sQ_sel / 0.25) / 3.0, sQ_sel_se / 0.75

    apT, apT_se = ols_slope_se(lnN_s, lnpT_s)
    aRo, aRo_se = ols_slope_se(lnN_s, np.log([d["Ro03"] for d in ev_data]))
    aRs, aRs_se = ols_slope_se(lnN_s, np.log([d["Rs03"] for d in ev_data]))
    aRl, aRl_se = ols_slope_se(lnN_s, np.log([d["Rl03"] for d in ev_data]))
    aV,  aV_se  = ols_slope_se(lnN_s, lnV_s)
    aV2s, aV2s_se = ols_slope_se(lnN_s, np.log([d["Rs03"]**2 * d["Rl03"] for d in ev_data]))

    # Multiple regression: lnpT = c0 + bN*lnN + bRQ*lnRQ (tests dilation symmetry ratio bRQ/bN = -3)
    XQ = np.column_stack([np.ones_like(lnN_s), lnN_s, lnRQ_s])
    bQ, *_ = np.linalg.lstsq(XQ, lnpT_s, rcond=None)
    resQ = lnpT_s - XQ @ bQ
    seQ = np.sqrt(np.diag(np.linalg.inv(XQ.T @ XQ) * np.dot(resQ, resQ) / (len(lnN_s) - 3)))
    R2_Q = float(1.0 - np.var(resQ) / np.var(lnpT_s))

    out = dict(
        tag=tag, name=name, n_ev=len(ev_data),
        xR_pop=[xR_pop, xR_pop_se], xQ_pop=[xQ_pop, xQ_pop_se],
        xR_sel=[xR_sel, xR_sel_se], xQ_sel=[xQ_sel, xQ_sel_se],
        a_pT=[apT, apT_se], a_out=[aRo, aRo_se], a_side=[aRs, aRs_se], a_long=[aRl, aRl_se],
        a_VHBT=[aV, aV_se], a_V2s=[aV2s, aV2s_se],
        reg_Q=dict(bN=float(bQ[1]), bN_se=float(seQ[1]), bRQ=float(bQ[2]), bRQ_se=float(seQ[2]),
                   ratio=float(bQ[2] / bQ[1]), R2=R2_Q),
        mean_pT=float(np.mean([d["meanpt"] for d in ev_data])),
        mean_S_ratio=float(np.mean([d["S_fo"] / d["S_init"] for d in ev_data])),
        events=ev_data,
    )
    json.dump(out, open(os.path.join(HERE, f"fluct2d_{tag}.json"), "w"), indent=2)
    print(f"  {tag:10s} ({name:20s}, {time.time()-t0:5.1f}s): "
          f"xR={xR_sel:+.4f}+-{xR_sel_se:.4f} xQ={xQ_sel:+.4f}+-{xQ_sel_se:.4f} | "
          f"a_pT={apT:.4f}+-{apT_se:.4f} | bN={bQ[1]:.4f} bRQ/bN={bQ[2]/bQ[1]:.3f} R2={R2_Q:.4f} | "
          f"a_VHBT={aV:.3f}+-{aV_se:.3f} | Sf/S0={out['mean_S_ratio']:.4f}", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["pure_resc"]
    for t in targets:
        if t == "pure_resc":
            run_pure_resc(8)
        else:
            run_model(t)
