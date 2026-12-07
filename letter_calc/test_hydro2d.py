"""Validate 2+1D ideal hydro (libhydro2d.so) against 1+1D hydro.py and run smooth b-scan
(with and without overlap ellipticity) to test the <pT> local minimum below the knee."""
import sys, time, json, ctypes
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
import numpy as np
from eos import EoS
from hydro import thickness_WS, MPI

LIB = ctypes.CDLL(os.path.join(HERE, "libhydro2d.so"))
c_dbl_p = ctypes.POINTER(ctypes.c_double)
LIB.run_hydro2d.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double,
    c_dbl_p,
    ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, c_dbl_p
]
LIB.run_hydro2d.restype = None


def run_2d(s0_2d, xgrid, eos, tau0=0.6, Tf=0.14, tau_max=30.0, KT1=0.3, KT2=0.5, fo_stride=4):
    """s0_2d has shape (ny, nx) = s(y, x) in 1/fm^3."""
    ny, nx = s0_2d.shape
    dx = float(xgrid[1] - xgrid[0])
    xmin = float(xgrid[0])
    ymin = float(xgrid[0])
    e_init = np.ascontiguousarray(np.maximum(eos.e_of_s(s0_2d), 1e-10), dtype=np.float64)
    eT = np.ascontiguousarray(eos.T, dtype=np.float64)
    ee = np.ascontiguousarray(eos.e, dtype=np.float64)
    ep = np.ascontiguousarray(eos.p, dtype=np.float64)
    es = np.ascontiguousarray(eos.s, dtype=np.float64)
    ec = np.ascontiguousarray(eos.cs2, dtype=np.float64)
    out = np.zeros(14, dtype=np.float64)
    LIB.run_hydro2d(
        nx, ny, dx, xmin, ymin, tau0, tau_max, Tf, MPI, KT1, KT2,
        e_init.ctypes.data_as(c_dbl_p),
        len(eT), eT.ctypes.data_as(c_dbl_p), ee.ctypes.data_as(c_dbl_p),
        ep.ctypes.data_as(c_dbl_p), es.ctypes.data_as(c_dbl_p), ec.ctypes.data_as(c_dbl_p),
        fo_stride, out.ctypes.data_as(c_dbl_p)
    )
    return dict(
        meanpt=float(out[0]), yield_=float(out[1]), S_fo=float(out[2]), S_init=float(out[3]),
        tau_f_max=float(out[4]), v2=float(out[5]), v3=float(out[6]),
        Ro03=float(out[7]), Rs03=float(out[8]), Rl03=float(out[9]),
        Ro05=float(out[10]), Rs05=float(out[11]), Rl05=float(out[12]),
        ntri=int(out[13])
    )


if __name__ == "__main__":
    t_all = time.time()
    eos = EoS("lattice")
    REF = 13600.0
    r_tab = np.linspace(0.0, 25.0, 2501)
    TA_tab = thickness_WS(r_tab)

    dx = 0.16
    L = 17.6
    n = int(round(2 * L / dx)) + 1
    xg = np.linspace(-L, L, n)
    X, Y = np.meshgrid(xg, xg)
    R_grid = np.sqrt(X**2 + Y**2)
    TA0 = np.interp(R_grid, r_tab, TA_tab)
    norm0 = TA0.sum() * dx * dx

    print("=== 1. Validation: 2+1D (dx=0.16, L=17.6) vs 1+1D hydro.py on circular WS (b=0) ===", flush=True)
    fs = [1.10, 1.18, 1.26]
    rows = []
    for f in fs:
        s0 = (REF * f) * TA0 / (0.6 * norm0)
        rows.append(run_2d(s0, xg, eos, tau0=0.6, Tf=0.14, fo_stride=4))
    lf = np.log(fs)
    sl = lambda k: float(np.polyfit(lf, np.log([r[k] for r in rows]), 1)[0])
    mid = rows[1]
    aV = sl("Ro03") + sl("Rs03") + sl("Rl03")
    print(f"  f=1.18: S_fo/S0={mid['S_fo']/mid['S_init']:.4f} <pT>={mid['meanpt']:.4f} "
          f"Ro/Rs/Rl={mid['Ro03']:.3f}/{mid['Rs03']:.3f}/{mid['Rl03']:.3f} tau_f={mid['tau_f_max']:.2f} v2={mid['v2']:.5f}")
    print(f"  slopes: a_pT={sl('meanpt'):.3f} a_out={sl('Ro03'):.3f} a_side={sl('Rs03'):.3f} "
          f"a_long={sl('Rl03'):.3f} a_VHBT={aV:.3f}")
    print("  [1D hydro.py: <pT>=0.6884 Ro/Rs/Rl=7.430/4.316/9.685 tau_f=16.02 | "
          "a_pT=0.261 a_out=0.138 a_side=0.229 a_long=0.197 a_VHBT=0.564]", flush=True)

    print("\n=== 2. Smooth 2+1D b-scan (p=0 optical WS, b = 0 .. 5 fm, elliptical vs circularized) ===", flush=True)
    scale_s0 = (1.11 * REF) / (0.6 * norm0)
    bs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    bscan = []
    print(f"{'b':>4s} {'S/Sk':>6s} {'R_rms':>6s} {'eps2':>6s} | {'<pT>':>7s} {'v2':>6s} {'V_HBT':>7s} | {'<pT>_circ':>9s} {'V_circ':>7s}", flush=True)
    for b in bs:
        RA = np.sqrt((X - 0.5 * b)**2 + Y**2)
        RB = np.sqrt((X + 0.5 * b)**2 + Y**2)
        TA = np.interp(RA, r_tab, TA_tab)
        TB = np.interp(RB, r_tab, TA_tab)
        prof = np.sqrt(TA * TB)
        s0 = scale_s0 * prof
        S_tot = float(0.6 * s0.sum() * dx * dx)
        R2 = float(((X**2 + Y**2) * prof).sum() / prof.sum())
        R_rms = float(np.sqrt(R2))
        eps2 = float(abs(((X + 1j * Y)**2 * prof).sum()) / (R2 * prof.sum()))
        res_ell = run_2d(s0, xg, eos, tau0=0.6, Tf=0.14, fo_stride=4)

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
            res_circ = run_2d(scale_s0 * prof_circ, xg, eos, tau0=0.6, Tf=0.14, fo_stride=4)
        else:
            res_circ = None

        V_ell = res_ell["Ro03"] * res_ell["Rs03"] * res_ell["Rl03"]
        V_circ = (res_circ["Ro03"] * res_circ["Rs03"] * res_circ["Rl03"]) if res_circ else np.nan
        pT_c = res_circ["meanpt"] if res_circ else np.nan
        bscan.append(dict(b=b, S=S_tot, R_rms=R_rms, eps2=eps2, ell=res_ell, circ=res_circ))
        print(f"{b:4.1f} {S_tot/(1.11*REF):6.3f} {R_rms:6.3f} {eps2:6.3f} | "
              f"{res_ell['meanpt']:7.5f} {res_ell['v2']:6.4f} {V_ell:7.2f} ({res_ell['S_fo']/res_ell['S_init']:.4f}) | "
              f"{pT_c:9.5f} {V_circ:7.2f}", flush=True)

    sub = [o for o in bscan if o["b"] <= 3.0]
    lnS = np.log([o["S"] for o in sub])
    x_geo = float(np.polyfit(lnS, np.log([o["R_rms"] for o in sub]), 1)[0])
    b_pT_ell = float(np.polyfit(lnS, np.log([o["ell"]["meanpt"] for o in sub]), 1)[0])
    b_pT_circ = float(np.polyfit(lnS, np.log([o["circ"]["meanpt"] for o in sub]), 1)[0])
    b_V_ell = float(np.polyfit(lnS, np.log([o["ell"]["Ro03"]*o["ell"]["Rs03"]*o["ell"]["Rl03"] for o in sub]), 1)[0])
    b_V_circ = float(np.polyfit(lnS, np.log([o["circ"]["Ro03"]*o["circ"]["Rs03"]*o["circ"]["Rl03"] for o in sub]), 1)[0])
    b_Ro = float(np.polyfit(lnS, np.log([o["ell"]["Ro03"] for o in sub]), 1)[0])
    b_Rs = float(np.polyfit(lnS, np.log([o["ell"]["Rs03"] for o in sub]), 1)[0])
    b_Rl = float(np.polyfit(lnS, np.log([o["ell"]["Rl03"] for o in sub]), 1)[0])
    print(f"\nGeometric slopes (b <= 3.0 fm):")
    print(f"  x_geo = {x_geo:.4f}  (dilation pred b_pT = 0.261*(1-3*x_geo) = {0.261*(1-3*x_geo):+.4f})")
    print(f"  b_pT  (elliptical) = {b_pT_ell:+.4f},  (circularized) = {b_pT_circ:+.4f}")
    print(f"  b_VHBT(elliptical) = {b_V_ell:+.4f},  (circularized) = {b_V_circ:+.4f}")
    print(f"  b_out/side/long (elliptical) = {b_Ro:.3f} / {b_Rs:.3f} / {b_Rl:.3f}")
    print(f"Total runtime: {time.time() - t_all:.1f} s", flush=True)

    json.dump(bscan, open(os.path.join(HERE, "bscan2d.json"), "w"), indent=2)
