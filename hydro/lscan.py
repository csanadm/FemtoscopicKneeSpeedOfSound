import numpy as np, json
from multiprocessing import Pool
from eos import EoS, EoSModified, EoSSoftRemoved
import hydro
from cmodel import EoSConst, run_profile, centre_history, tau_freeze, radii_const_tau
from hydro import freezeout_surface, spectrum_meanpt, hbt_radii
REF = 13600.0; fs = [1.10, 1.14, 1.18, 1.22, 1.26]
def mk(name):
    return {"lattice": EoS("lattice"), "stiff": EoSModified(1.15), "softremoved": EoSSoftRemoved(0.07),
            "c0.15": EoSConst(0.15), "c0.333": EoSConst(1/3)}[name]
def one(a):
    ename, prof, f = a
    eos = mk(ename)
    r, taus, Ts, vs = run_profile(REF*f, eos, profile=prof, Tstop=0.125)
    H, R, Tc = centre_history(r, taus, Ts, vs, eos)
    tf = tau_freeze(taus, Tc, 0.14); i = np.searchsorted(taus, tf)
    surf = freezeout_surface(r, taus, Ts, vs, 0.14)
    mpt, _ = spectrum_meanpt(surf, 0.14)
    out = dict(e=ename, prof=prof, f=f, tauf=tf, omega=H[i]*tf, meanpt=mpt)
    Ro, Rs, Rl, _ = hbt_radii(surf, 0.14, 0.3); out.update(io=Ro, is_=Rs, il=Rl)
    Ro, Rs, Rl = radii_const_tau(r, taus, Ts, vs, tf, 0.3); out.update(co=Ro, cs=Rs, cl=Rl)
    return out
if __name__ == "__main__":
    e = EoSSoftRemoved(0.07)
    for T in [0.14, 0.15, 0.17, 0.2, 0.22, 0.25, 0.3, 0.4]:
        print("softremoved T", T, "cs2", round(float(e.cs2_of_T(T)),3), "lattice", round(float(EoS('lattice').cs2_of_T(T)),3),
              "s ratio", round(float(np.interp(T, e.T, e.s)/np.interp(T, EoS('lattice').T, EoS('lattice').s)),3))
    jobs = [(n, p, f) for (n, p) in [("lattice","ws"),("stiff","ws"),("softremoved","ws"),("lattice","gauss"),
                                     ("c0.15","ws"),("c0.333","ws")] for f in fs]
    with Pool(2) as p: res = p.map(one, jobs)
    json.dump(res, open("lscan.json","w"))
    for (n, pr) in [("lattice","ws"),("stiff","ws"),("softremoved","ws"),("lattice","gauss"),("c0.15","ws"),("c0.333","ws")]:
        rows = sorted([o for o in res if o["e"]==n and o["prof"]==pr], key=lambda o:o["f"])
        lf = np.log([o["f"] for o in rows])
        sl = {k: np.polyfit(lf, np.log([o[k] for o in rows]),1)[0] for k in ["tauf","meanpt","io","is_","il","co","cs","cl"]}
        w = rows[2]["omega"]
        Vi = 2*sl["is_"]+sl["il"]; Vc = 2*sl["cs"]+sl["cl"]; Vi3 = sl["io"]+sl["is_"]+sl["il"]
        print(f"{n:12s} {pr:5s} tau_f={rows[2]['tauf']:.2f} w={w:.2f} a_tau={sl['tauf']:.3f} (1/(1+2w)={1/(1+2*w):.3f}) pT={sl['meanpt']:.3f} "
              f"iso s/l/o={sl['is_']:.3f}/{sl['il']:.3f}/{sl['io']:.3f} ct s/l={sl['cs']:.3f}/{sl['cl']:.3f} | "
              f"(1-V)/2pT: iso {(1-Vi)/(2*sl['meanpt']):.3f} ct {(1-Vc)/(2*sl['meanpt']):.3f} iso3 {(1-Vi3)/(2*sl['meanpt']):.3f}")
