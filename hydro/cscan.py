import numpy as np, json, sys
from multiprocessing import Pool
from cmodel import *

REF = 13600.0
fs = [1.10, 1.14, 1.18, 1.22, 1.26]

def one(args):
    name, cs2, f, x, thexp, prof, tau0scale = args
    R0 = 3.2 * (f / 1.18) ** x
    tau0 = 0.6 * (R0 / 3.2 if tau0scale else 1.0)
    Tf = 0.14 * (f / 1.18) ** thexp
    eos = EoSConst(cs2, Tf=0.14, sf=2.55)        # EoS fixed; only freeze-out T may drift
    r, taus, Ts, vs = run_profile(REF * f, eos, R0=R0, tau0=tau0, Tstop=min(Tf, 0.14) - 0.015,
                                  profile=prof)
    H, R, Tc = centre_history(r, taus, Ts, vs, eos)
    tf = tau_freeze(taus, Tc, Tf)
    i = np.searchsorted(taus, tf)
    lnH = np.log(H)
    dlnH = (lnH[i + 20] - lnH[i - 20]) / (np.log(taus[i + 20]) - np.log(taus[i - 20]))
    surf = freezeout_surface(r, taus, Ts, vs, Tf)
    mpt, _ = spectrum_meanpt(surf, Tf)
    out = dict(name=name, cs2=cs2, f=f, x=x, thexp=thexp, tauf=tf, H=H[i], omega=H[i] * tf,
               Rcurv=R[i] if np.isfinite(R[i]) else -1.0, dlnH=dlnH, meanpt=mpt)
    for KT in (0.3, 0.5):
        Ro, Rs, Rl, _ = hbt_radii(surf, Tf, KT)
        out[f"iso_o{KT}"], out[f"iso_s{KT}"], out[f"iso_l{KT}"] = Ro, Rs, Rl
        Ro, Rs, Rl = radii_const_tau(r, taus, Ts, vs, tf, KT)
        out[f"ct_o{KT}"], out[f"ct_s{KT}"], out[f"ct_l{KT}"] = Ro, Rs, Rl
    return out

if __name__ == "__main__":
    jobs = []
    for cs2 in (0.15, 0.25, 1/3):
        jobs += [(f"resc_{cs2:.3f}", cs2, f, 0.0, 0.0, "gauss", False) for f in fs]
    for x in (-0.05, 1/3, 0.5):
        jobs += [(f"x{x:.3f}_0.250", 0.25, f, x, 0.0, "gauss", False) for f in fs]
    jobs += [(f"dil_tau0_0.250", 0.25, f, 1/3, 0.0, "gauss", True) for f in fs]
    jobs += [(f"theta-0.05_0.250", 0.25, f, 0.0, -0.05, "gauss", False) for f in fs]
    jobs += [(f"WSresc_0.250", 0.25, f, 0.0, 0.0, "ws", False) for f in fs]
    jobs += [(f"x-0.05_0.150", 0.15, f, -0.05, 0.0, "gauss", False) for f in fs]
    with Pool(2) as p:
        res = p.map(one, jobs)
    json.dump(res, open("cscan.json", "w"))
    print("done", len(res))
