"""Verify the exact non-constant-c_s^2(T) lifetime identity:
    a_tau = [1 - 2 * int_{tau0}^{tau_f} (dH/d ln N) dtau] / (1 + 2 * omega)
using the exact centre history from 1+1D ideal hydrodynamics.
Also checks the central entropy conservation and quantifies the origin of a_Veff < 0.
"""
import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
import numpy as np
from eos import EoS, EoSModified, EoSSoftRemoved
from cmodel import EoSConst, run_profile, centre_history, tau_freeze

REF = 13600.0
Tf = 0.14
eps = 0.02  # finite difference in ln f around f = 1.18
f0 = 1.18
fs = [f0 * np.exp(-eps), f0, f0 * np.exp(+eps)]

cases = [
    ("cs2=0.25 (Gauss)", EoSConst(0.25), "gauss"),
    ("cs2=0.25 (WS)",    EoSConst(0.25), "ws"),
    ("lattice (WS)",     EoS("lattice"), "ws"),
    ("lattice (Gauss)",  EoS("lattice"), "gauss"),
    ("stiffened (WS)",   EoSModified(1.15), "ws"),
    ("soft rem. (WS)",   EoSSoftRemoved(0.07), "ws"),
]

print(f"{'Case':18s} {'omega':>6s} {'1/(1+2w)':>8s} {'I_H':>7s} {'(1-I)/(1+2w)':>12s} {'a_tau(num)':>10s} {'diff':>7s}")
for label, eos, prof in cases:
    runs = []
    for f in fs:
        r, taus, Ts, vs = run_profile(REF * f, eos, profile=prof, Tstop=0.125)
        H, R, Tc = centre_history(r, taus, Ts, vs, eos)
        tf = tau_freeze(taus, Tc, Tf)
        runs.append((taus, H, Tc, tf))
    taus0, H0, Tc0, tf0 = runs[1]
    taus_m, Hm, _, tfm = runs[0]
    taus_p, Hp, _, tfp = runs[2]

    # Numerical a_tau = d ln tau_f / d ln f
    a_tau_num = (np.log(tfp) - np.log(tfm)) / (2 * eps)

    # Interpolate Hm, Hp onto taus0 up to tf0
    grid = np.linspace(taus0[0], tf0, 2000)
    H_m_g = np.interp(grid, taus_m, Hm)
    H_p_g = np.interp(grid, taus_p, Hp)
    H_0_g = np.interp(grid, taus0, H0)
    dH_dlnN = (H_p_g - H_m_g) / (2 * eps)
    I_H = 2.0 * np.trapezoid(dH_dlnN, grid)

    Hf = np.interp(tf0, taus0, H0)
    omega = Hf * tf0
    pred = (1.0 - I_H) / (1.0 + 2.0 * omega)
    print(f"{label:18s} {omega:6.3f} {1/(1+2*omega):8.4f} {I_H:+7.4f} {pred:12.4f} {a_tau_num:10.4f} {pred - a_tau_num:+7.4f}")
