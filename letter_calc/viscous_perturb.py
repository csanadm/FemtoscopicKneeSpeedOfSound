"""(1+1)D DNMR viscous scan that produces viscous1d_results.json (Supplemental Material Table III,
Fig. 1 of the Letter): the shear/bulk scan and the perturbations and dilation checks on the
realistic eta/s = 0.12 + zeta_max = 0.05 baseline, run in parallel on 2 cores.
Needs libviscous1d.so (make libs)."""
import sys, json, time
from multiprocessing import Pool
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
sys.path.insert(0, HERE)
import numpy as np
from eos import EoS, EoSModified
from cmodel import EoSConst
from viscous_scan import analyse_visc, fit_slopes

REF = 13600.0
fs = [1.10, 1.14, 1.18, 1.22, 1.26]
vbase = dict(eta_s=0.12, zeta_max=0.05, use_df=True)


def run_one_job(spec):
    label, eos_kind, kw_list = spec
    if eos_kind == "lattice":
        eos = EoS("lattice")
    elif eos_kind == "stiff":
        eos = EoSModified(1.15)
    elif eos_kind == "c025":
        eos = EoSConst(0.25)
    else:
        raise ValueError(eos_kind)
    rows = [analyse_visc(REF * f, eos, **kw) for f, kw in kw_list]
    sl = fit_slopes(rows, "yield_")
    return label, sl


if __name__ == "__main__":
    t0 = time.time()
    jobs = [
        # Core Section 2 rows (fast rerun in parallel so everything is in one clean JSON)
        ("Ideal",                         "lattice", [(f, dict(Tf=0.14, eta_s=0.00, zeta_max=0.00, use_df=False)) for f in fs]),
        ("Shear 0.08 (+df)",              "lattice", [(f, dict(Tf=0.14, eta_s=0.08, zeta_max=0.00, use_df=True))  for f in fs]),
        ("Shear 0.12 (+df)",              "lattice", [(f, dict(Tf=0.14, eta_s=0.12, zeta_max=0.00, use_df=True))  for f in fs]),
        ("Shear 0.16 (+df)",              "lattice", [(f, dict(Tf=0.14, eta_s=0.16, zeta_max=0.00, use_df=True))  for f in fs]),
        ("Bulk 0.05 (+df)",               "lattice", [(f, dict(Tf=0.14, eta_s=0.00, zeta_max=0.05, use_df=True))  for f in fs]),
        ("Shear 0.12 + Bulk 0.05 (no df)","lattice", [(f, dict(Tf=0.14, eta_s=0.12, zeta_max=0.05, use_df=False)) for f in fs]),
        ("Shear 0.12 + Bulk 0.05 (+df)",  "lattice", [(f, dict(Tf=0.14, eta_s=0.12, zeta_max=0.05, use_df=True))  for f in fs]),
        ("Shear 0.16 + Bulk 0.08 (+df)",  "lattice", [(f, dict(Tf=0.14, eta_s=0.16, zeta_max=0.08, use_df=True))  for f in fs]),
        # Section 3 perturbations on Shear 0.12 + Bulk 0.05 (+df)
        ("Visc + Stiffened EoS",          "stiff",   [(f, dict(Tf=0.14, **vbase)) for f in fs]),
        ("Visc + WS x=-0.05",             "lattice", [(f, dict(Tf=0.14, R_ws=6.62 * (f / 1.18)**(-0.05), **vbase)) for f in fs]),
        ("Visc + WS x=+0.5",              "lattice", [(f, dict(Tf=0.14, R_ws=6.62 * (f / 1.18)**(+0.50), **vbase)) for f in fs]),
        ("Visc + Tf drift -0.05",         "lattice", [(f, dict(Tf=0.14 * (f / 1.18)**(-0.05), **vbase)) for f in fs]),
        # Exact dilation tests on Gaussian profile (lattice + cs2=0.25) with viscosity
        ("Visc Gauss lat x=0",            "lattice", [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2, **vbase)) for f in fs]),
        ("Visc Gauss lat x=1/3 (t0~R)",   "lattice", [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2 * (f / 1.18)**(1/3), tau0=0.6 * (f / 1.18)**(1/3), **vbase)) for f in fs]),
        ("Visc Gauss lat x=-0.05",        "lattice", [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2 * (f / 1.18)**(-0.05), **vbase)) for f in fs]),
        ("Visc Gauss lat x=+0.05",        "lattice", [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2 * (f / 1.18)**(+0.05), **vbase)) for f in fs]),
        ("Visc Gauss c25 x=0",            "c025",    [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2, **vbase)) for f in fs]),
        ("Visc Gauss c25 x=1/3 (t0~R)",   "c025",    [(f, dict(Tf=0.14, profile="gauss", R0_gauss=3.2 * (f / 1.18)**(1/3), tau0=0.6 * (f / 1.18)**(1/3), **vbase)) for f in fs]),
    ]

    results = {}
    hdr = f"{'Config':34s} {'<pT>':>5s} {'Ro/Rs':>5s} {'Sf/S0':>5s} {'a_pT':>6s} {'a_out':>6s} {'a_sid':>6s} {'a_lng':>6s} {'a_V':>6s} {'Xi':>5s} {'reg':>4s}"
    print(hdr, flush=True)
    with Pool(2) as pool:
        for label, sl in pool.imap(run_one_job, jobs):
            results[label] = sl
            print(f"{label:34s} {sl['pT_mid']:5.3f} {sl['Ro_Rs_mid']:5.2f} {sl['S_ratio_mid']:5.3f} "
                  f"{sl['meanpt']:6.3f} {sl['Ro0.3']:6.3f} {sl['Rs0.3']:6.3f} {sl['Rl0.3']:6.3f} "
                  f"{sl['V0.3']:6.3f} {sl['Xi']:5.2f} {sl['max_reg']:4d}", flush=True)

    json.dump(results, open(os.path.join(HERE, "viscous1d_results.json"), "w"), indent=2)
    print(f"\nSaved viscous1d_results.json in {time.time() - t0:.1f} s", flush=True)
