"""Constant-c_s^2 EoS, Gaussian initial profile, centre diagnostics and
constant-tau (Buda-Lund-type) freeze-out radii, for checking the analytic model."""
import numpy as np
from scipy.integrate import solve_ivp
import hydro
from hydro import rhs, primitives, freezeout_surface, spectrum_meanpt, hbt_radii, MPI


class EoSConst:
    """p = cs2 * e, s = s_f (T/T_f)^kappa, kappa = 1/cs2 (all closed form)."""

    def __init__(self, cs2, Tf=0.14, sf=2.55):
        self.cs2v, self.k, self.Tf, self.sf = cs2, 1.0 / cs2, Tf, sf
        self.sig = sf / Tf ** self.k  # s = sig T^k
        # tables for code that expects arrays
        self.T = np.geomspace(0.02, 2.0, 4000)
        self.s = self.sig * self.T ** self.k
        self.p = self.sig * self.T ** (self.k + 1) / (self.k + 1)
        self.e = self.k * self.p
        self.cs2 = np.full_like(self.T, cs2)

    def p_of_e(self, e):
        return np.asarray(e, float) / self.k

    def T_of_e(self, e):
        e = np.maximum(np.asarray(e, float), 1e-14)
        return ((self.k + 1) * e / (self.k * self.sig)) ** (1.0 / (self.k + 1))

    def e_of_s(self, s):
        T = (np.maximum(np.asarray(s, float), 1e-14) / self.sig) ** (1.0 / self.k)
        return self.k * self.sig * T ** (self.k + 1) / (self.k + 1)

    def s_of_T(self, T):
        return self.sig * np.asarray(T, float) ** self.k

    def cs2_of_T(self, T):
        return np.full_like(np.asarray(T, float), self.cs2v)


def run_profile(dSdeta, eos, R0=3.2, tau0=0.6, rmax=30.0, dr=0.05, Tstop=0.12, tau_max=60.0,
                profile="gauss", R_ws=6.62):
    r = (np.arange(int(rmax / dr)) + 0.5) * dr
    if profile == "gauss":
        prof = np.exp(-r ** 2 / (2 * R0 ** 2))
    else:
        prof = hydro.thickness_WS(r, R=R_ws)
    norm = np.trapezoid(2 * np.pi * r * prof, r)
    s0 = dSdeta * prof / (tau0 * norm)
    e = np.maximum(eos.e_of_s(s0), 1e-12)
    p = eos.p_of_e(e)
    E, M = e.copy(), np.zeros_like(e)
    tau, dt = tau0, 0.25 * dr
    taus, Ts, vs = [tau], [eos.T_of_e(e)], [np.zeros_like(r)]
    while tau < tau_max:
        k1E, k1M = rhs(tau, E, M, r, dr, eos)
        E1, M1 = E + dt * k1E, M + dt * k1M
        k2E, k2M = rhs(tau + dt, E1, M1, r, dr, eos)
        E = E + 0.5 * dt * (k1E + k2E)
        M = M + 0.5 * dt * (k1M + k2M)
        tau += dt
        e, p, v, E, M = primitives(E, M, eos)
        taus.append(tau); Ts.append(eos.T_of_e(e)); vs.append(v)
        if Ts[-1][0] < Tstop:
            break
    return r, np.array(taus), np.array(Ts), np.array(vs)


def centre_history(r, taus, Ts, vs, eos, rfit=1.0):
    """H = d u^r/dr at r=0, R from curvature of ln s at r=0."""
    m = r < rfit
    rr = r[m]
    u = vs[:, m] / np.sqrt(1 - vs[:, m] ** 2)
    H = (u @ rr) / (rr @ rr)  # least squares u = H r
    lns = np.log(eos.s_of_T(Ts[:, m]))
    A = np.vstack([np.ones_like(rr), rr ** 2]).T
    coef = np.linalg.lstsq(A, lns.T, rcond=None)[0]  # lns = c0 + c2 r^2
    R = np.sqrt(-1.0 / (2 * coef[1]))
    Tc = Ts[:, 0]
    return H, R, Tc


def ode_history(R0, cs2, tau0, taus):
    """R'' = cs2/R + cs2 R'/tau + 2 cs2 R'^2/R, R(tau0)=R0, R'(tau0)=0."""
    def f(t, y):
        R, Rd = y
        return [Rd, cs2 / R + cs2 * Rd / t + 2 * cs2 * Rd ** 2 / R]
    sol = solve_ivp(f, (tau0, taus[-1]), [R0, 0.0], t_eval=taus, rtol=1e-9, atol=1e-12)
    R, Rd = sol.y
    return R, Rd / R


def tau_freeze(taus, Tc, Tf):
    i = np.where(Tc < Tf)[0][0]
    t0, t1, T0, T1 = taus[i - 1], taus[i], Tc[i - 1], Tc[i]
    return t0 + (Tf - T0) * (t1 - t0) / (T1 - T0)


def radii_const_tau(r, taus, Ts, vs, tauf, KT, m=MPI, neta=241, nphi=96):
    """Buda-Lund-type freeze-out at constant tau_f with local T(r), u(r)."""
    i = np.searchsorted(taus, tauf)
    w1 = (tauf - taus[i - 1]) / (taus[i] - taus[i - 1])
    T = (1 - w1) * Ts[i - 1] + w1 * Ts[i]
    v = (1 - w1) * vs[i - 1] + w1 * vs[i]
    g = 1 / np.sqrt(1 - v ** 2)
    mT = np.sqrt(KT ** 2 + m ** 2); bT = KT / mT
    eta = np.linspace(-4, 4, neta); phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    ch, sh, cp, sp = np.cosh(eta), np.sinh(eta), np.cos(phi), np.sin(phi)
    S = dict(w=0.0, x=0.0, xx=0.0, y2=0.0, z2=0.0)
    keep = T > 0.3 * T.max() * 0 + 1e-6
    for k in np.where(keep)[0]:
        expo = -g[k] * (mT * ch[:, None] - KT * v[k] * cp[None, :]) / T[k]
        w = tauf * r[k] * mT * ch[:, None] * np.exp(expo) * np.ones_like(cp)[None, :]
        t = tauf * ch[:, None] * np.ones_like(cp)[None, :]
        x = r[k] * cp[None, :] * np.ones_like(ch)[:, None]
        y = r[k] * sp[None, :] * np.ones_like(ch)[:, None]
        z = tauf * sh[:, None] * np.ones_like(cp)[None, :]
        xo = x - bT * t
        S["w"] += w.sum(); S["x"] += (w * xo).sum(); S["xx"] += (w * xo ** 2).sum()
        S["y2"] += (w * y ** 2).sum(); S["z2"] += (w * z ** 2).sum()
    W = S["w"]
    return (np.sqrt(S["xx"] / W - (S["x"] / W) ** 2), np.sqrt(S["y2"] / W), np.sqrt(S["z2"] / W))
