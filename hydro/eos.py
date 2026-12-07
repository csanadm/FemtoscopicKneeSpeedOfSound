import numpy as np

hbarc = 0.19733  # GeV fm

# HotQCD 2014 (PRD 90, 094503) parametrization of p/T^4
Tc = 0.154
pid = 95 * np.pi**2 / 180
ct, t0 = 3.8706, 0.9761
an, bn, cn, dn = -8.7704, 3.9200, 0.0, 0.3419
ad, bd, cd, dd = -1.2600, 0.8425, 0.0, -0.0475


def p_over_T4_lat(T):
    t = T / Tc
    return 0.5 * (1 + np.tanh(ct * (t - t0))) * (pid + an / t + bn / t**2 + cn / t**3 + dn / t**4) / (
        1 + ad / t + bd / t**2 + cd / t**3 + dd / t**4)


class EoS:
    """Tabulated EoS, units: T [GeV], e,p [GeV/fm^3], s [1/fm^3]."""

    def __init__(self, kind="lattice", Tmin=0.08, Tmax=1.0, n=20000):
        T = np.linspace(Tmin, Tmax, n)
        if kind == "lattice":
            p = p_over_T4_lat(T) * T**4 / hbarc**3
        elif kind == "conformal":
            # normalise to lattice p/T^4 at T=0.3 GeV
            p = p_over_T4_lat(0.3) * T**4 / hbarc**3
        else:
            raise ValueError
        s = np.gradient(p, T)
        e = T * s - p
        self.T, self.p, self.s, self.e = T, p, s, e
        self.cs2 = np.gradient(p, e)

    def p_of_e(self, e):
        e = np.asarray(e, float)
        return np.where(e < self.e[0], self.p[0] * e / self.e[0], np.interp(e, self.e, self.p))

    def T_of_e(self, e):
        e = np.asarray(e, float)
        return np.where(e < self.e[0], self.T[0] * (np.maximum(e, 1e-12) / self.e[0]) ** 0.25,
                        np.interp(e, self.e, self.T))

    def e_of_s(self, s):
        s = np.asarray(s, float)
        return np.where(s < self.s[0], self.e[0] * (np.maximum(s, 1e-12) / self.s[0]) ** (4 / 3),
                        np.interp(s, self.s, self.e))

    def s_of_T(self, T):
        T = np.asarray(T, float)
        return np.where(T < self.T[0], self.s[0] * (np.maximum(T, 1e-6) / self.T[0]) ** 3,
                        np.interp(T, self.T, self.s))

    def cs2_of_T(self, T):
        return np.interp(T, self.T, self.cs2)


if __name__ == "__main__":
    eos = EoS("lattice")
    for T in [0.13, 0.145, 0.155, 0.17, 0.2, 0.22, 0.25, 0.3, 0.4]:
        i = np.argmin(abs(eos.T - T))
        print(f"T={T:.3f}  p/T4={eos.p[i]*hbarc**3/T**4:.3f}  s/T3={eos.s[i]*hbarc**3/T**3:.2f}  "
              f"e/T4={eos.e[i]*hbarc**3/T**4:.2f}  cs2={eos.cs2[i]:.3f}")


class EoSModified(EoS):
    """Lattice EoS with c_s^2 multiplied by `fac` above ~180 MeV (smooth switch);
    s(T) rebuilt from d ln s / d ln T = 1/c_s^2, hadronic side unchanged."""

    def __init__(self, fac=1.15, Tsw=0.18, wsw=0.01, **kw):
        super().__init__("lattice", **kw)
        T = self.T
        cs2 = np.clip(self.cs2, 0.02, None) * (1 + (fac - 1) * 0.5 * (1 + np.tanh((T - Tsw) / wsw)))
        cs2 = np.minimum(cs2, 0.333)
        lns = np.log(self.s[0]) + np.concatenate([[0], np.cumsum(0.5 * (1 / (T[1:] * cs2[1:]) + 1 / (T[:-1] * cs2[:-1])) * np.diff(T))])
        s = np.exp(lns)
        p = self.p[0] + np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(T))])
        e = T * s - p
        self.p, self.s, self.e = p, s, e
        self.cs2 = np.gradient(p, e)


class EoSSoftRemoved(EoS):
    """Lattice EoS with the soft region filled in: c_s^2 -> max-like raise below ~180 MeV.
    s(T) is rebuilt from the top (high-T side unchanged)."""

    def __init__(self, delta=0.07, Tsw=0.18, wsw=0.01, **kw):
        super().__init__("lattice", **kw)
        T = self.T
        cs2 = np.clip(self.cs2, 0.02, None) + delta * 0.5 * (1 - np.tanh((T - Tsw) / wsw))
        cs2 = np.minimum(cs2, 0.333)
        integ = 1.0 / (T * cs2)
        cum = np.concatenate([[0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(T))])
        lns = np.log(self.s[-1]) - (cum[-1] - cum)
        s = np.exp(lns)
        p = self.p[-1] - (np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(T))])[-1]
                          - np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(T))]))
        e = T * s - p
        self.p, self.s, self.e = p, s, e
        self.cs2 = np.gradient(p, e)
