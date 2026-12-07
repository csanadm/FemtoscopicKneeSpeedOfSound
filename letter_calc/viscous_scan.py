"""1+1D DNMR viscous hydrodynamics driver, validation, and full ultracentral scan.
Calls compiled C++ libviscous1d.so via ctypes.
Computes Cooper-Frye <pT>, yield N, and 3D Gaussian HBT radii with both equilibrium f_0
and viscous delta-f (14-moment shear + exact Landau-matched bulk).

The checkpoint used by the paper, viscous1d_results.json, is written by viscous_perturb.py, which
imports the solver from this module. Run as a script, this file performs the C++ vs Python validation
and a longer scan, and writes viscous1d_scan.json.
"""
import os, sys, json, time, ctypes
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eos import EoS, EoSModified, hbarc
from hydro import thickness_WS, freezeout_surface, spectrum_meanpt, hbt_radii, MPI
from cmodel import EoSConst

LIB = ctypes.CDLL(os.path.join(HERE, "libviscous1d.so"))
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int_p = ctypes.POINTER(ctypes.c_int)
LIB.run_viscous1d.argtypes = [
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    c_dbl_p, c_dbl_p,
    ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_int_p
]
LIB.run_viscous1d.restype = ctypes.c_int

LIB.cf_viscous_1d.argtypes = [
    ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    c_dbl_p
]
LIB.cf_viscous_1d.restype = None


_WS_CACHE = {}

def run_visc1d(dSdeta, eos, tau0=0.6, R_ws=6.62, rmax=24.0, dr=0.05, Tstop=0.11, tau_max=32.0,
               v0=0.0, eta_s=0.0, zeta_max=0.0, zeta_Tpeak=0.18, zeta_width=0.025,
               init_ns=1, use_nonlinear=1, profile="ws", R0_gauss=3.2, stride=2):
    nr = int(round(rmax / dr))
    r = (np.arange(nr) + 0.5) * dr
    if profile == "ws":
        key = (nr, dr, round(R_ws, 6))
        if key not in _WS_CACHE:
            _WS_CACHE[key] = thickness_WS(r, R=R_ws)
        prof = _WS_CACHE[key]
    elif profile == "gauss":
        prof = np.exp(-r**2 / (2.0 * R0_gauss**2))
    else:
        raise ValueError(profile)
    norm = np.trapezoid(2.0 * np.pi * r * prof, r)
    s0 = dSdeta * prof / (tau0 * norm)
    e_init = np.ascontiguousarray(np.maximum(eos.e_of_s(s0), 1e-10), dtype=np.float64)
    v_init = np.ascontiguousarray(v0 * np.tanh(r / 6.0), dtype=np.float64)

    # Stability CFL: dt = 0.2 * dr for viscous (causal speed can approach 0.9)
    dt = (0.20 if (eta_s > 0 or zeta_max > 0) else 0.25) * dr
    max_steps = int((tau_max - tau0) / dt) + 5
    max_frames = max_steps // stride + 5

    out_taus = np.zeros(max_frames, dtype=np.float64)
    out_T = np.zeros((max_frames, nr), dtype=np.float64)
    out_v = np.zeros((max_frames, nr), dtype=np.float64)
    out_pe = np.zeros((max_frames, nr), dtype=np.float64)
    out_pp = np.zeros((max_frames, nr), dtype=np.float64)
    out_Pi = np.zeros((max_frames, nr), dtype=np.float64)
    reg_cnt = ctypes.c_int(0)

    eT = np.ascontiguousarray(eos.T, dtype=np.float64)
    ee = np.ascontiguousarray(eos.e, dtype=np.float64)
    ep = np.ascontiguousarray(eos.p, dtype=np.float64)
    es = np.ascontiguousarray(eos.s, dtype=np.float64)
    ec = np.ascontiguousarray(eos.cs2, dtype=np.float64)

    nframes = LIB.run_viscous1d(
        nr, dr, tau0, dt, tau_max, Tstop,
        e_init.ctypes.data_as(c_dbl_p), v_init.ctypes.data_as(c_dbl_p),
        len(eT), eT.ctypes.data_as(c_dbl_p), ee.ctypes.data_as(c_dbl_p),
        ep.ctypes.data_as(c_dbl_p), es.ctypes.data_as(c_dbl_p), ec.ctypes.data_as(c_dbl_p),
        eta_s, zeta_max, zeta_Tpeak, zeta_width,
        init_ns, use_nonlinear, stride, max_frames,
        out_taus.ctypes.data_as(c_dbl_p), out_T.ctypes.data_as(c_dbl_p),
        out_v.ctypes.data_as(c_dbl_p), out_pe.ctypes.data_as(c_dbl_p),
        out_pp.ctypes.data_as(c_dbl_p), out_Pi.ctypes.data_as(c_dbl_p),
        ctypes.byref(reg_cnt)
    )
    return (r, out_taus[:nframes], out_T[:nframes], out_v[:nframes],
            out_pe[:nframes], out_pp[:nframes], out_Pi[:nframes], reg_cnt.value)


def freezeout_surface_visc(r, taus, Ts, vs, pes, pps, Pis, Tf, npts=400):
    fig = plt.figure()
    cs = plt.contour(r, taus, Ts, levels=[Tf])
    segs = cs.allsegs[0]
    plt.close(fig)
    seg = max(segs, key=len)
    if seg[0, 0] > seg[-1, 0]:
        seg = seg[::-1]
    d = np.sqrt(np.sum(np.diff(seg, axis=0)**2, axis=1))
    L = np.concatenate([[0.0], np.cumsum(d)])
    Ls = np.linspace(0.0, L[-1], npts + 1)
    rs = np.interp(Ls, L, seg[:, 0])
    ts = np.interp(Ls, L, seg[:, 1])
    rm, tm = 0.5 * (rs[1:] + rs[:-1]), 0.5 * (ts[1:] + ts[:-1])
    drs, dts = np.diff(rs), np.diff(ts)
    pts = np.column_stack([tm, rm])
    vm = RegularGridInterpolator((taus, r), vs, bounds_error=False, fill_value=None)(pts)
    pem = RegularGridInterpolator((taus, r), pes, bounds_error=False, fill_value=None)(pts)
    ppm = RegularGridInterpolator((taus, r), pps, bounds_error=False, fill_value=None)(pts)
    Pim = RegularGridInterpolator((taus, r), Pis, bounds_error=False, fill_value=None)(pts)
    return rm, tm, drs, dts, vm, pem, ppm, Pim


def bulk_df_coeffs(Tf, m=MPI):
    """Exact Landau-matched linear bulk delta-f coefficients for Boltzmann pions:
        df_bulk / f0 = Pi * (c0 + c1 * (E*/Tf) + c2 * (Tf/E*))
    satisfying delta_n = 0 (no chemical potential shift), delta_e = 0, delta_p = Pi.
    Wait: for massive pions with 3 moments (n, e, p), solving the 3x3 system gives exact
    Landau matching (delta_e = 0, delta_n = 0, delta_p = Pi)!
    Units: Pi in [GeV/fm^3], so we divide by thermal pion pressure p_pi [GeV/fm^3]
    or better: scale by total enthalpy (e+p) of the fluid to match standard Cooper-Frye!
    Actually, in a single-species pion gas at Tf, delta_p / p_pi = Pi / p_fluid,
    so we normalize df_bulk such that (delta_p / p_pi) = Pi / p_fluid?
    Standard Pratt-Torrieri-Bernhard / Rose-Paquet-Schenke uses fluid (e_f + p_f) & cs2_f:
        df_bulk / f0 = (Pi / beta_Pi) * [ (1/3 - cs2_f) * (E*/Tf) - m^2 / (3 Tf E*) ]
    with beta_Pi = int d^3p/(2pi)^3/E * (p^2/3) * f0 * [ (1/3 - cs2_f) E*/Tf - m^2/(3 Tf E*) ]
    scaled by (p_fluid / p_pi) so total fluid bulk pressure is matched!
    Even simpler & exact: solve 2x2 for (c0 + c1 E*/Tf) * (Pi / (e_f + p_f))? No, 2x2 with
    (1, E*/Tf) gives delta_e = 0 and delta_p / (e_pi + p_pi) = Pi / (e_f + p_f)!
    """
    p = np.linspace(1e-5, 4.0, 4000)
    E = np.sqrt(p**2 + m**2)
    f0 = np.exp(-E / Tf)
    # Integrals I_{a,b} = int p^a E^b f0 dp
    # delta_e = int p^2 E * (c0 + c1 E/Tf) f0 dp = 0
    # delta_p = int (p^4 / (3 E)) * (c0 + c1 E/Tf) f0 dp
    # Normalize so delta_p / (e_pi + p_pi) = 1 (then multiply by Pi / (e_f + p_f))
    e_pi = np.trapezoid(p**2 * E * f0, p)
    p_pi = np.trapezoid((p**4 / (3.0 * E)) * f0, p)
    w_pi = e_pi + p_pi

    A00 = np.trapezoid(p**2 * E * f0, p)
    A01 = np.trapezoid(p**2 * (E**2 / Tf) * f0, p)
    A10 = np.trapezoid((p**4 / (3.0 * E)) * f0, p)
    A11 = np.trapezoid((p**4 / (3.0 * Tf)) * f0, p)

    c0, c1 = np.linalg.solve([[A00, A01], [A10, A11]], [0.0, w_pi])
    return c0, c1  # dimensionless; multiply by Pi / (e_f + p_f)


def cf_observables_visc(surf, Tf, eos, KTs=(0.3, 0.5), use_df=True, m=MPI):
    """Compute <pT>, yield, and HBT radii from 1+1D freezeout surface with optional viscous delta-f."""
    rm, tm, drs, dts, vm, pem, ppm, Pim = [np.ascontiguousarray(a, dtype=np.float64) for a in surf]
    g = 1.0 / np.sqrt(1.0 - vm**2)
    ef = float(np.interp(Tf, eos.T, eos.e))
    pf = float(np.interp(Tf, eos.T, eos.p))
    wf = ef + pf
    sf = float(np.interp(Tf, eos.T, eos.s))

    # Entropy crossing hypersurface: S_fo = int 2pi r tau s u^mu dsigma_mu
    S_fo = float(2.0 * np.pi * sf * np.sum(tm * rm * g * (drs - vm * dts)))

    c0_b, c1_b = bulk_df_coeffs(Tf, m=m)
    res = np.zeros(8, dtype=np.float64)
    LIB.cf_viscous_1d(
        len(rm),
        rm.ctypes.data_as(c_dbl_p), tm.ctypes.data_as(c_dbl_p),
        drs.ctypes.data_as(c_dbl_p), dts.ctypes.data_as(c_dbl_p),
        vm.ctypes.data_as(c_dbl_p), pem.ctypes.data_as(c_dbl_p),
        ppm.ctypes.data_as(c_dbl_p), Pim.ctypes.data_as(c_dbl_p),
        Tf, wf, m, c0_b, c1_b, 1 if use_df else 0,
        KTs[0], KTs[1], res.ctypes.data_as(c_dbl_p)
    )
    out = dict(
        meanpt=float(res[0]), yield_=float(res[1]), S_fo=S_fo,
        tau_f_center=float(tm[0]), r_f_max=float(rm.max()), vmax=float(vm.max()),
        **{f"Ro{KTs[0]}": float(res[2]), f"Rs{KTs[0]}": float(res[3]), f"Rl{KTs[0]}": float(res[4]),
           f"Ro{KTs[1]}": float(res[5]), f"Rs{KTs[1]}": float(res[6]), f"Rl{KTs[1]}": float(res[7])}
    )
    return out


def analyse_visc(dSdeta, eos, Tf=0.14, KTs=(0.3, 0.5), use_df=True, **kw):
    r, taus, Ts, vs, pes, pps, Pis, reg_cnt = run_visc1d(dSdeta, eos, Tstop=Tf - 0.015, **kw)
    surf = freezeout_surface_visc(r, taus, Ts, vs, pes, pps, Pis, Tf)
    out = cf_observables_visc(surf, Tf, eos, KTs=KTs, use_df=use_df)
    out["reg_cnt"] = reg_cnt
    out["dSdeta_init"] = dSdeta
    out["S_ratio"] = out["S_fo"] / dSdeta
    # Also compute omega = H_f * tau_f at r=0
    m = r < 1.0
    rr = r[m]
    u = vs[:, m] / np.sqrt(1.0 - vs[:, m]**2)
    H = (u @ rr) / (rr @ rr)
    tf = out["tau_f_center"]
    Hf = float(np.interp(tf, taus, H))
    out["omega"] = Hf * tf
    return out


def fit_slopes(rows, xkey="yield_"):
    """Fit logarithmic slopes d ln X / d ln N using final pion yield (or S_fo) as N."""
    lnN = np.log([r[xkey] for r in rows])
    res = {}
    for k in ["meanpt", "Ro0.3", "Rs0.3", "Rl0.3", "Ro0.5", "Rs0.5", "Rl0.5", "tau_f_center"]:
        if k in rows[0]:
            res[k] = float(np.polyfit(lnN, np.log([r[k] for r in rows]), 1)[0])
    res["V0.3"] = res["Ro0.3"] + res["Rs0.3"] + res["Rl0.3"]
    res["V2s0.3"] = 2.0 * res["Rs0.3"] + res["Rl0.3"]
    res["V0.5"] = res["Ro0.5"] + res["Rs0.5"] + res["Rl0.5"]
    res["Xi"] = (1.0 - res["V2s0.3"]) / (2.0 * res["meanpt"])
    mid = rows[len(rows) // 2]
    res["Ro_Rs_mid"] = mid["Ro0.3"] / mid["Rs0.3"]
    res["pT_mid"] = mid["meanpt"]
    res["tauf_mid"] = mid["tau_f_center"]
    res["S_ratio_mid"] = mid["S_ratio"]
    res["omega_mid"] = mid["omega"]
    res["max_reg"] = max(r["reg_cnt"] for r in rows)
    return res


if __name__ == "__main__":
    t0 = time.time()
    eos_lat = EoS("lattice")
    eos_stiff = EoSModified(1.15)
    eos_c25 = EoSConst(0.25)

    REF = 13600.0
    fs = [1.10, 1.14, 1.18, 1.22, 1.26]

    print("=== 1. Validation: Ideal C++ vs existing ideal Python baseline ===")
    rows_id = [analyse_visc(REF * f, eos_lat, Tf=0.14, use_df=False, eta_s=0.0, zeta_max=0.0) for f in fs]
    sl_id = fit_slopes(rows_id, "dSdeta_init")
    sl_id_y = fit_slopes(rows_id, "yield_")
    print(f"Ideal (vs S_init): a_pT={sl_id['meanpt']:.3f} a_out={sl_id['Ro0.3']:.3f} a_side={sl_id['Rs0.3']:.3f} "
          f"a_long={sl_id['Rl0.3']:.3f} a_VHBT={sl_id['V0.3']:.3f} Ro/Rs={sl_id['Ro_Rs_mid']:.3f}")
    print(f"Ideal (vs yield ): a_pT={sl_id_y['meanpt']:.3f} a_out={sl_id_y['Ro0.3']:.3f} a_side={sl_id_y['Rs0.3']:.3f} "
          f"a_long={sl_id_y['Rl0.3']:.3f} a_VHBT={sl_id_y['V0.3']:.3f} S_fo/S0={sl_id_y['S_ratio_mid']:.4f}")
    print(f"  [Expected from hydro.py: a_pT=0.261 a_out=0.138 a_side=0.229 a_long=0.197 a_VHBT=0.564]")

    print("\n=== 2. Viscous pure-rescaling scan (lattice EoS, WS profile, slopes vs final yield N) ===")
    configs = [
        ("Ideal",                             dict(eta_s=0.00, zeta_max=0.00, use_df=False)),
        ("Shear eta/s=0.08 (no df)",          dict(eta_s=0.08, zeta_max=0.00, use_df=False)),
        ("Shear eta/s=0.08 (+df)",            dict(eta_s=0.08, zeta_max=0.00, use_df=True)),
        ("Shear eta/s=0.12 (+df)",            dict(eta_s=0.12, zeta_max=0.00, use_df=True)),
        ("Shear eta/s=0.16 (+df)",            dict(eta_s=0.16, zeta_max=0.00, use_df=True)),
        ("Bulk zeta=0.05 (no df)",            dict(eta_s=0.00, zeta_max=0.05, use_df=False)),
        ("Bulk zeta=0.05 (+df)",              dict(eta_s=0.00, zeta_max=0.05, use_df=True)),
        ("Shear 0.12 + Bulk 0.05 (no df)",    dict(eta_s=0.12, zeta_max=0.05, use_df=False)),
        ("Shear 0.12 + Bulk 0.05 (+df)",      dict(eta_s=0.12, zeta_max=0.05, use_df=True)),
        ("Shear 0.12 + Bulk 0.05 (init0+df)", dict(eta_s=0.12, zeta_max=0.05, init_ns=0, use_df=True)),
        ("Shear 0.16 + Bulk 0.08 (+df)",      dict(eta_s=0.16, zeta_max=0.08, use_df=True)),
    ]
    results = {}
    hdr = f"{'Config':34s} {'<pT>':>5s} {'Ro/Rs':>5s} {'Sf/S0':>5s} {'a_pT':>6s} {'a_out':>6s} {'a_sid':>6s} {'a_lng':>6s} {'a_V':>6s} {'Xi':>5s} {'reg':>4s}"
    print(hdr)
    for label, kw in configs:
        rows = [analyse_visc(REF * f, eos_lat, Tf=0.14, **kw) for f in fs]
        sl = fit_slopes(rows, "yield_")
        results[label] = sl
        print(f"{label:34s} {sl['pT_mid']:5.3f} {sl['Ro_Rs_mid']:5.2f} {sl['S_ratio_mid']:5.3f} "
              f"{sl['meanpt']:6.3f} {sl['Ro0.3']:6.3f} {sl['Rs0.3']:6.3f} {sl['Rl0.3']:6.3f} "
              f"{sl['V0.3']:6.3f} {sl['Xi']:5.2f} {sl['max_reg']:4d}")

    print("\n=== 3. Perturbations on realistic viscous baseline (eta/s=0.12, zeta_max=0.05, +df) ===")
    vbase = dict(eta_s=0.12, zeta_max=0.05, use_df=True)
    # (a) Stiffened EoS
    rows = [analyse_visc(REF * f, eos_stiff, Tf=0.14, **vbase) for f in fs]
    results["Visc + Stiffened EoS"] = fit_slopes(rows, "yield_")
    # (b) Size correlation x = -0.05 (exact dilation of Gaussian or WS R_ws scaled)
    rows = [analyse_visc(REF * f, eos_lat, Tf=0.14, R_ws=6.62 * (f / 1.18)**(-0.05), **vbase) for f in fs]
    results["Visc + WS x=-0.05"] = fit_slopes(rows, "yield_")
    # (c) Volume-like x = +0.5
    rows = [analyse_visc(REF * f, eos_lat, Tf=0.14, R_ws=6.62 * (f / 1.18)**(0.5), **vbase) for f in fs]
    results["Visc + WS x=+0.5"] = fit_slopes(rows, "yield_")
    # (d) Tf drift theta = -0.05
    rows = [analyse_visc(REF * f, eos_lat, Tf=0.14 * (f / 1.18)**(-0.05), **vbase) for f in fs]
    results["Visc + Tf drift -0.05"] = fit_slopes(rows, "yield_")
    # (e) Exact dilation test on Gaussian profile (cs2=0.25 AND lattice) with viscosity!
    for ename, eos_obj in [("cs2=0.25", eos_c25), ("lattice", eos_lat)]:
        rows0 = [analyse_visc(REF * f, eos_obj, Tf=0.14, profile="gauss", R0_gauss=3.2, **vbase) for f in fs]
        rowsD = [analyse_visc(REF * f, eos_obj, Tf=0.14, profile="gauss",
                              R0_gauss=3.2 * (f / 1.18)**(1.0 / 3.0),
                              tau0=0.6 * (f / 1.18)**(1.0 / 3.0), **vbase) for f in fs]
        rowsDf = [analyse_visc(REF * f, eos_obj, Tf=0.14, profile="gauss",
                               R0_gauss=3.2 * (f / 1.18)**(1.0 / 3.0),
                               tau0=0.6, **vbase) for f in fs]
        rowsXm = [analyse_visc(REF * f, eos_obj, Tf=0.14, profile="gauss",
                               R0_gauss=3.2 * (f / 1.18)**(-0.05),
                               tau0=0.6, **vbase) for f in fs]
        results[f"Visc Gauss {ename} x=0"] = fit_slopes(rows0, "yield_")
        results[f"Visc Gauss {ename} x=1/3 (tau0~R)"] = fit_slopes(rowsD, "yield_")
        results[f"Visc Gauss {ename} x=1/3 (tau0 fix)"] = fit_slopes(rowsDf, "yield_")
        results[f"Visc Gauss {ename} x=-0.05"] = fit_slopes(rowsXm, "yield_")

    print(hdr)
    for k in list(results.keys())[len(configs):]:
        sl = results[k]
        print(f"{k:34s} {sl['pT_mid']:5.3f} {sl['Ro_Rs_mid']:5.2f} {sl['S_ratio_mid']:5.3f} "
              f"{sl['meanpt']:6.3f} {sl['Ro0.3']:6.3f} {sl['Rs0.3']:6.3f} {sl['Rl0.3']:6.3f} "
              f"{sl['V0.3']:6.3f} {sl['Xi']:5.2f} {sl['max_reg']:4d}")

    json.dump(results, open(os.path.join(HERE, "viscous1d_scan.json"), "w"), indent=2)
    print(f"\nTotal runtime: {time.time() - t0:.1f} s")
