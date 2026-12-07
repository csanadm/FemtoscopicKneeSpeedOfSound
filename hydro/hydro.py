"""Boost-invariant, azimuthally symmetric ideal hydro (b=0 Pb+Pb toy),
isothermal Cooper-Frye freeze-out, thermal-pion <pT> and Gaussian HBT radii
from emission-function variances."""
import numpy as np
from scipy.special import kve, ive
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eos import EoS, hbarc

MPI = 0.1396


def thickness_WS(r, R=6.62, a=0.546, A=208):
    z = np.linspace(-20, 20, 801)
    rr = np.sqrt(r[:, None] ** 2 + z[None, :] ** 2)
    rho = 1.0 / (1.0 + np.exp((rr - R) / a))
    TA = np.trapezoid(rho, z, axis=1)
    rg = np.linspace(0, 25, 2501)
    rrg = np.sqrt(rg[:, None] ** 2 + z[None, :] ** 2)
    norm = np.trapezoid(2 * np.pi * rg * np.trapezoid(1 / (1 + np.exp((rrg - R) / a)), z, axis=1), rg)
    return A * TA / norm


def primitives(E, M, eos, n_it=40):
    E = np.maximum(E, 1e-8)
    M = np.clip(M, -(1 - 1e-9) * E, (1 - 1e-9) * E)
    e = E.copy()
    for _ in range(n_it):
        p = eos.p_of_e(e)
        e = np.maximum(E - M**2 / (E + p), 1e-10)
    p = eos.p_of_e(e)
    v = M / (E + p)
    return e, p, v, E, M


def minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def rhs(tau, E, M, r, dr, eos):
    e, p, v, E, M = primitives(E, M, eos)
    cs = np.sqrt(np.clip(eos.cs2_of_T(eos.T_of_e(e)), 0.05, 1 / 3))
    # ghost cells: reflective at r=0, outflow at rmax
    def pad(x, odd):
        return np.concatenate([[-x[1] if odd else x[1]], [-x[0] if odd else x[0]], x, [x[-1], x[-1]]])
    Eg, Mg = pad(E, False), pad(M, True)
    # reconstruct E and M (conserved) linearly
    dE = minmod(Eg[1:-1] - Eg[:-2], Eg[2:] - Eg[1:-1])
    dM = minmod(Mg[1:-1] - Mg[:-2], Mg[2:] - Mg[1:-1])
    Ec, Mc = Eg[1:-1], Mg[1:-1]
    EL, ML = Ec[:-1] + 0.5 * dE[:-1], Mc[:-1] + 0.5 * dM[:-1]  # left state at interface i+1/2
    ER, MR = Ec[1:] - 0.5 * dE[1:], Mc[1:] - 0.5 * dM[1:]
    eL, pL, vL, EL, ML = primitives(EL, ML, eos, 25)
    eR, pR, vR, ER, MR = primitives(ER, MR, eos, 25)
    csL = np.sqrt(np.clip(eos.cs2_of_T(eos.T_of_e(eL)), 0.05, 1 / 3))
    csR = np.sqrt(np.clip(eos.cs2_of_T(eos.T_of_e(eR)), 0.05, 1 / 3))
    aL = np.maximum(abs((vL + csL) / (1 + vL * csL)), abs((vL - csL) / (1 - vL * csL)))
    aR = np.maximum(abs((vR + csR) / (1 + vR * csR)), abs((vR - csR) / (1 - vR * csR)))
    a = np.maximum(aL, aR)
    FE = 0.5 * (ML + MR) - 0.5 * a * (ER - EL)
    FM = 0.5 * (ML * vL + pL + MR * vR + pR) - 0.5 * a * (MR - ML)
    # interfaces: index k = interface between padded cells k+1 and k+2 -> cell i has left iface i, right i+1
    FE, FM = FE[0:len(E) + 1], FM[0:len(E) + 1]
    dEdt = -(FE[1:] - FE[:-1]) / dr - (E + p) / tau - M / r
    dMdt = -(FM[1:] - FM[:-1]) / dr - M / tau - M * v / r
    return dEdt, dMdt


def run(dSdeta, eos, tau0=0.6, R_ws=6.62, rmax=24.0, dr=0.05, Tstop=0.10, tau_max=30.0, v0=0.0):
    r = (np.arange(int(rmax / dr)) + 0.5) * dr
    TA = thickness_WS(r, R=R_ws)
    norm = np.trapezoid(2 * np.pi * r * TA, r)
    s0 = dSdeta * TA / (tau0 * norm)
    e = np.maximum(eos.e_of_s(s0), 1e-8)
    p = eos.p_of_e(e)
    v = np.zeros_like(r) + v0 * np.tanh(r / 6.0)
    g2 = 1 / (1 - v**2)
    E = (e + p) * g2 - p
    M = (e + p) * g2 * v
    tau = tau0
    dt = 0.25 * dr
    taus, Ts, vs = [tau], [eos.T_of_e(e)], [v]
    while tau < tau_max:
        k1E, k1M = rhs(tau, E, M, r, dr, eos)
        E1, M1 = E + dt * k1E, M + dt * k1M
        k2E, k2M = rhs(tau + dt, E1, M1, r, dr, eos)
        E = E + 0.5 * dt * (k1E + k2E)
        M = M + 0.5 * dt * (k1M + k2M)
        tau += dt
        e, p, v, E, M = primitives(E, M, eos)
        taus.append(tau); Ts.append(eos.T_of_e(e)); vs.append(v)
        if eos.T_of_e(e).max() < Tstop:
            break
    return r, np.array(taus), np.array(Ts), np.array(vs)


def freezeout_surface(r, taus, Ts, vs, Tf, npts=400):
    fig = plt.figure()
    cs = plt.contour(r, taus, Ts, levels=[Tf])
    segs = cs.allsegs[0]
    plt.close(fig)
    seg = max(segs, key=len)  # (r, tau) points
    # orient from r=0 outward (start at smallest r)
    if seg[0, 0] > seg[-1, 0]:
        seg = seg[::-1]
    # resample by arc length
    d = np.sqrt(np.sum(np.diff(seg, axis=0) ** 2, axis=1))
    L = np.concatenate([[0], np.cumsum(d)])
    Ls = np.linspace(0, L[-1], npts + 1)
    rs = np.interp(Ls, L, seg[:, 0]); ts = np.interp(Ls, L, seg[:, 1])
    rm, tm = 0.5 * (rs[1:] + rs[:-1]), 0.5 * (ts[1:] + ts[:-1])
    drs, dts = np.diff(rs), np.diff(ts)
    vint = RegularGridInterpolator((taus, r), vs, bounds_error=False, fill_value=None)
    vm = vint(np.column_stack([tm, rm]))
    return rm, tm, drs, dts, vm


def spectrum_meanpt(surf, Tf, m=MPI):
    rm, tm, drs, dts, vm = surf
    g = 1 / np.sqrt(1 - vm**2)
    pt = np.linspace(0.005, 4.0, 800)
    mt = np.sqrt(pt**2 + m**2)
    a = g[:, None] * mt[None, :] / Tf
    b = g[:, None] * vm[:, None] * pt[None, :] / Tf
    w = tm[:, None] * rm[:, None] * np.exp(b - a) * (
        mt[None, :] * drs[:, None] * kve(1, a) * ive(0, b) - pt[None, :] * dts[:, None] * kve(0, a) * ive(1, b))
    dN = w.sum(axis=0)  # dN/d^2pT up to const
    meanpt = np.trapezoid(pt**2 * dN, pt) / np.trapezoid(pt * dN, pt)
    yield_ = np.trapezoid(pt * dN, pt)
    return meanpt, yield_


def hbt_radii(surf, Tf, KT, m=MPI, neta=241, nphi=96):
    rm, tm, drs, dts, vm = surf
    g = 1 / np.sqrt(1 - vm**2)
    mT = np.sqrt(KT**2 + m**2)
    bT = KT / mT
    eta = np.linspace(-4, 4, neta)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    ch, sh = np.cosh(eta), np.sinh(eta)
    cp, sp = np.cos(phi), np.sin(phi)
    S = dict(w=0, x=0, xx=0, y2=0, z2=0, t=0)
    for i in range(len(rm)):
        expo = -g[i] * (mT * ch[:, None] - KT * vm[i] * cp[None, :]) / Tf
        w = tm[i] * rm[i] * (mT * ch[:, None] * drs[i] - KT * cp[None, :] * dts[i]) * np.exp(expo)
        t = tm[i] * ch[:, None] * np.ones_like(cp)[None, :]
        x = rm[i] * cp[None, :] * np.ones_like(ch)[:, None]
        y = rm[i] * sp[None, :] * np.ones_like(ch)[:, None]
        z = tm[i] * sh[:, None] * np.ones_like(cp)[None, :]
        xo = x - bT * t
        S["w"] += w.sum(); S["x"] += (w * xo).sum(); S["xx"] += (w * xo**2).sum()
        S["y2"] += (w * y**2).sum(); S["z2"] += (w * z**2).sum(); S["t"] += (w * t).sum()
    W = S["w"]
    Rout = np.sqrt(S["xx"] / W - (S["x"] / W) ** 2)
    Rside = np.sqrt(S["y2"] / W)
    Rlong = np.sqrt(S["z2"] / W)
    return Rout, Rside, Rlong, S["t"] / W


def analyse(dSdeta, eos, Tf=0.14, KTs=(0.3, 0.5), **kw):
    r, taus, Ts, vs = run(dSdeta, eos, Tstop=Tf - 0.01, **kw)
    surf = freezeout_surface(r, taus, Ts, vs, Tf)
    mpt, yld = spectrum_meanpt(surf, Tf)
    out = dict(dSdeta=dSdeta, meanpt=mpt, yield_=yld, tau_f_center=surf[1][0],
               r_f_max=surf[0].max(), vmax=surf[4].max())
    for KT in KTs:
        Ro, Rs, Rl, tm = hbt_radii(surf, Tf, KT)
        out[f"Ro{KT}"], out[f"Rs{KT}"], out[f"Rl{KT}"] = Ro, Rs, Rl
    return out
