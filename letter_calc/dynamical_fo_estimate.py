"""Temperature exponent gamma = d ln n / d ln T of the hadron-resonance-gas density near T_f
(Supplemental Material, Sec. VI). If freeze-out happens where the scattering rate, ~ n(T), equals the
expansion rate theta_f, then gamma * d ln T_f / d ln N = d ln theta_f / d ln N; the latter is printed
by build_tables.py from the stored lattice-EoS scan.
"""
import numpy as np

# Hadron gas pion+kaon+proton thermal density exponent alpha = d ln n / d ln T near T = 100-140 MeV
# For a pion-dominated gas at T=140 MeV: n ~ int p^2 dp exp(-sqrt(p^2+m^2)/T)
def n_hadron(T):
    # Effective HRG density scaling (pions + kaons + nucleons weighted by degeneracy)
    species = [(3, 0.1396), (4, 0.494), (4, 0.938), (9, 0.775), (16, 1.232)]
    p = np.linspace(0, 3.0, 2000)
    tot = 0.0
    for g, m in species:
        tot += g * np.trapezoid(p**2 * np.exp(-np.sqrt(p**2 + m**2) / T), p)
    return tot

for T in [0.10, 0.12, 0.14]:
    dT = 1e-4
    alpha = (np.log(n_hadron(T + dT)) - np.log(n_hadron(T - dT))) / (2 * dT) * T
    # Pion only
    p = np.linspace(0, 3.0, 2000)
    np_p = np.trapezoid(p**2 * np.exp(-np.sqrt(p**2 + 0.1396**2) / (T + dT)), p)
    np_m = np.trapezoid(p**2 * np.exp(-np.sqrt(p**2 + 0.1396**2) / (T - dT)), p)
    alpha_pi = (np.log(np_p) - np.log(np_m)) / (2 * dT) * T
    print(f"T={T*1e3:.0f} MeV: alpha_HRG = {alpha:.2f}, alpha_pion = {alpha_pi:.2f}")
