"""2+1D ideal hydrodynamics on ensemble-averaged Monte Carlo Glauber profiles <s(x,y)>_b
for b = 0 .. 5 fm (p=0, k=1.6, w=0.5), directly testing the CMS <pT> local minimum (dip)
below the knee and comparing elliptical vs circularized profiles."""
import sys, time, json
from multiprocessing import Pool
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
sys.path.insert(0, HERE)
import numpy as np
from eos import EoS
from test_hydro2d import run_2d

A_PB, R_WS, A_WS = 208, 6.62, 0.546
DMAX2 = 6.76 / np.pi
REF = 13600.0
TAU0 = 0.6
TF = 0.14

DX = 0.16
L = 17.6
N = int(round(2 * L / DX)) + 1
XG = np.linspace(-L, L, N)
# Interior slice [-11.2, 11.2] fm (indices 40..180, size 141) -> 2.5x fewer ops, zero truncation
PAD = 40
XG_IN = XG[PAD:N - PAD]
X_IN, Y_IN = np.meshgrid(XG_IN, XG_IN)


def avg_mc_profile_worker(args):
    b, n_ev, w, k, seed = args
    rng = np.random.default_rng(seed + int(round(b * 100)))
    s_acc = np.zeros_like(X_IN)
    Rs, Ss = [], []

    def sample_nuc():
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

    for _ in range(n_ev):
        a = sample_nuc() + np.array([0.5 * b, 0.0])
        bb = sample_nuc() - np.array([0.5 * b, 0.0])
        d2 = ((a[:, None, :] - bb[None, :, :])**2).sum(-1)
        coll = d2 < DMAX2
        pa, pb = coll.any(1), coll.any(0)
        ga = rng.gamma(k, 1.0 / k, pa.sum())
        gb = rng.gamma(k, 1.0 / k, pb.sum())

        def th(pos, gam):
            ex = np.exp(-(XG_IN[None, :] - pos[:, 0:1])**2 / (2.0 * w * w))
            ey = np.exp(-(XG_IN[None, :] - pos[:, 1:2])**2 / (2.0 * w * w))
            return (ey * gam[:, None]).T @ ex / (2.0 * np.pi * w * w)

        s = np.sqrt(th(a[pa], ga) * th(bb[pb], gb))
        s_acc += s
        S_ev = s.sum() * DX * DX
        xc = (X_IN * s).sum() / s.sum(); yc = (Y_IN * s).sum() / s.sum()
        R_ev = np.sqrt((((X_IN - xc)**2 + (Y_IN - yc)**2) * s).sum() / s.sum())
        Ss.append(S_ev); Rs.append(R_ev)

    s_in = s_acc / n_ev
    s_in = 0.25 * (s_in + s_in[:, ::-1] + s_in[::-1, :] + s_in[::-1, ::-1])
    s_full = np.zeros((N, N), dtype=np.float64)
    s_full[PAD:N - PAD, PAD:N - PAD] = s_in
    return b, s_full, float(np.mean(Ss)), float(np.mean(Rs))


if __name__ == "__main__":
    t0 = time.time()
    eos = EoS("lattice")
    X, Y = np.meshgrid(XG, XG)
    R_grid = np.sqrt(X**2 + Y**2)

    bs = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    with Pool(2) as pool:
        profs = pool.map(avg_mc_profile_worker, [(b, 600, 0.5, 1.6, 2026) for b in bs])
    print(f"Generated {len(bs)} averaged MC profiles (600x4 sym ev each) in {time.time()-t0:.1f}s", flush=True)

    scale_s0 = (1.11 * REF) / (TAU0 * profs[0][1].sum() * DX * DX)

    print("=== 2+1D hydro on event-averaged MC Glauber profiles (p=0, k=1.6, w=0.5) ===", flush=True)
    print(f"{'b':>4s} {'S/Sk':>6s} {'R_avg':>6s} {'eps2':>6s} | {'<pT>':>7s} {'v2':>6s} {'V_HBT':>7s} (Sf/S0) | {'<pT>_circ':>9s}", flush=True)
    out = []
    for b, prof, Sm, Rm in profs:
        s0 = scale_s0 * prof
        S_tot = float(TAU0 * s0.sum() * DX * DX)
        R2 = float(((X**2 + Y**2) * prof).sum() / prof.sum())
        R_rms = float(np.sqrt(R2))
        eps2 = float(abs(((X + 1j * Y)**2 * prof).sum()) / (R2 * prof.sum()))
        res_ell = run_2d(s0, XG, eos, tau0=TAU0, Tf=TF, fo_stride=4)

        if b == 0.0:
            res_circ = res_ell
        elif b <= 3.5:
            rbins = np.linspace(0, L, 220)
            rc = 0.5 * (rbins[:-1] + rbins[1:])
            prof_r = np.array([prof[(R_grid >= lo) & (R_grid < hi)].mean()
                               if np.any((R_grid >= lo) & (R_grid < hi)) else 0.0
                               for lo, hi in zip(rbins[:-1], rbins[1:])])
            prof_circ = np.interp(R_grid, rc, prof_r, right=0.0)
            prof_circ *= prof.sum() / prof_circ.sum()
            res_circ = run_2d(scale_s0 * prof_circ, XG, eos, tau0=TAU0, Tf=TF, fo_stride=4)
        else:
            res_circ = None

        V_ell = res_ell["Ro03"] * res_ell["Rs03"] * res_ell["Rl03"]
        pT_c = res_circ["meanpt"] if res_circ else np.nan
        out.append(dict(b=b, S=S_tot, R_rms=R_rms, R_ev_mean=Rm, eps2=eps2, ell=res_ell, circ=res_circ))
        print(f"{b:4.1f} {S_tot/(1.11*REF):6.3f} {R_rms:6.3f} {eps2:6.3f} | "
              f"{res_ell['meanpt']:7.5f} {res_ell['v2']:6.4f} {V_ell:7.2f} ({res_ell['S_fo']/res_ell['S_init']:.4f}) | "
              f"{pT_c:9.5f}", flush=True)

    sub = [o for o in out if o["b"] <= 3.0]
    lnS = np.log([o["S"] for o in sub])
    x_geo = float(np.polyfit(lnS, np.log([o["R_rms"] for o in sub]), 1)[0])
    bp_e = float(np.polyfit(lnS, np.log([o["ell"]["meanpt"] for o in sub]), 1)[0])
    bp_c = float(np.polyfit(lnS, np.log([o["circ"]["meanpt"] for o in sub]), 1)[0])
    bV_e = float(np.polyfit(lnS, np.log([o["ell"]["Ro03"]*o["ell"]["Rs03"]*o["ell"]["Rl03"] for o in sub]), 1)[0])
    print(f"\nMC-averaged 2+1D slopes (b <= 3.0 fm):")
    print(f"  x_geo = {x_geo:.4f} (pred 0.257*(1-3*x_geo) = {0.257*(1-3*x_geo):+.4f})")
    print(f"  b_pT (ell) = {bp_e:+.4f},  b_pT (circ) = {bp_c:+.4f},  Delta_ellip = {bp_e - bp_c:+.4f}")
    print(f"  b_VHBT (ell) = {bV_e:+.4f}")
    print(f"Total runtime: {time.time() - t0:.1f} s", flush=True)

    json.dump(out, open(os.path.join(HERE, "bscan2d_mc.json"), "w"), indent=2)
