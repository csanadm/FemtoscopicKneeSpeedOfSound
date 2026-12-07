"""Self-consistent freeze-out-temperature drift above the knee (Supplemental Material, Sec. VI).
Freeze-out where the hadronic scattering rate, proportional to T^gamma, equals the central expansion
rate theta = 1/tau + 2H. Differentiating at fixed N gives the feedback term
(d ln theta_f / d ln T_f)_N, so that
    vartheta = (d ln theta_f/d ln N)_{T_f} / [gamma - (d ln theta_f/d ln T_f)_N].
The script prints this term for the lattice EoS (Woods-Saxon, pure rescaling) and compares the formula
with a direct solution of T^gamma ~ theta along each central history. gamma from dynamical_fo_estimate.py.
Run:  python3 letter_calc/tf_feedback.py   (about 1 min)
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hydro"))
from eos import EoS
from cmodel import run_profile, centre_history

eos = EoS("lattice"); REF = 13600.0; fs = [1.10, 1.14, 1.18, 1.22, 1.26]; TF = 0.14
hist = []
for f in fs:
    r, taus, Ts, vs = run_profile(REF * f, eos, profile="ws", Tstop=0.11)
    H, _, Tc = centre_history(r, taus, Ts, vs, eos)
    hist.append((taus, Tc, 1.0 / taus + 2.0 * H))
lf = np.log(fs)
thf = [np.interp(-TF, -Tc, th) for taus, Tc, th in hist]
a_th = np.polyfit(lf, np.log(thf), 1)[0]
taus, Tc, th = hist[2]
i = np.argmin(abs(Tc - TF)); di = 20
b = (np.log(th[i + di]) - np.log(th[i - di])) / (np.log(Tc[i + di]) - np.log(Tc[i - di]))
print(f"(d ln theta_f/d ln N)_Tf = {a_th:+.4f}   (d ln theta_f/d ln T_f)_N = {b:+.3f}")
for g in (4.2, 4.4):
    C = thf[2] / TF**g
    Tfs = []
    for taus, Tc, th in hist:
        F = np.log(C) + g * np.log(Tc) - np.log(th)
        j = np.where(F < 0)[0][0]
        Tfs.append(np.interp(0.0, [F[j], F[j - 1]], [Tc[j], Tc[j - 1]]))
    print(f"gamma = {g}: without feedback {a_th / g:+.4f}, with feedback {a_th / (g - b):+.4f}, "
          f"direct solution {np.polyfit(lf, np.log(Tfs), 1)[0]:+.4f}")
