// Fast 2+1D boost-invariant ideal relativistic hydrodynamics in Milne coordinates (tau, x, y)
// Primitive (e, vx, vy) minmod reconstruction + local Lax-Friedrichs + RK2,
// exact Marching Tetrahedra isothermal freeze-out hypersurface extraction, and
// exact analytical-eta_s Cooper-Frye <pT>, yield, v2, v3, and 3D HBT radii.
//
// Compile:
//   g++ -O3 -march=native -fopenmp -shared -fPIC hydro2d.cpp -o libhydro2d.so

#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <omp.h>

static inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (a > 0.0) ? std::min(a, b) : std::max(a, b);
}

static inline void bessel_K01e(double x, double& k0e, double& k1e) {
    if (x <= 2.0) {
        double ex = std::exp(x);
        k0e = ex * std::cyl_bessel_k(0.0, x);
        k1e = ex * std::cyl_bessel_k(1.0, x);
    } else {
        double y = 2.0 / x;
        double invs = 1.0 / std::sqrt(x);
        k0e = invs * (1.25331414 + y * (-0.07832358 + y * (0.02189568
            + y * (-0.01062446 + y * (0.00587872 + y * (-0.00251540 + y * 0.00053208))))));
        k1e = invs * (1.25331414 + y * (0.23498619 + y * (-0.03655620
            + y * (0.01504268 + y * (-0.00780353 + y * (0.00325614 + y * (-0.00068245)))))));
    }
}

struct EoSTable {
    int n;
    const double* T;
    const double* e;
    const double* p;
    const double* s;
    const double* cs2;
    double log_emin, inv_dloge;
    int nfast;
    std::vector<double> fp, fT, fcs2;

    void build_fast(int nf = 4096) {
        nfast = nf;
        log_emin = std::log(e[0]);
        double log_emax = std::log(e[n - 1]);
        inv_dloge = (nf - 1) / (log_emax - log_emin);
        fp.resize(nf); fT.resize(nf); fcs2.resize(nf);
        for (int i = 0; i < nf; ++i) {
            double ev = std::exp(log_emin + i / inv_dloge);
            int lo = 0, hi = n - 1;
            while (hi - lo > 1) {
                int mid = (lo + hi) >> 1;
                if (e[mid] <= ev) lo = mid; else hi = mid;
            }
            double t = (ev - e[lo]) / (e[hi] - e[lo]);
            fp[i]   = p[lo]   + t * (p[hi]   - p[lo]);
            fT[i]   = T[lo]   + t * (T[hi]   - T[lo]);
            fcs2[i] = cs2[lo] + t * (cs2[hi] - cs2[lo]);
        }
    }

    inline double p_of_e(double ev) const {
        if (ev <= e[0]) return p[0] * ev / e[0];
        double pos = (std::log(ev) - log_emin) * inv_dloge;
        int idx = (int)pos;
        if (idx >= nfast - 1) return fp[nfast - 1];
        double f = pos - idx;
        return fp[idx] + f * (fp[idx + 1] - fp[idx]);
    }

    inline double T_of_e(double ev) const {
        if (ev <= e[0]) return T[0] * std::pow(std::max(ev, 1e-14) / e[0], 0.25);
        double pos = (std::log(ev) - log_emin) * inv_dloge;
        int idx = (int)pos;
        if (idx >= nfast - 1) return fT[nfast - 1];
        double f = pos - idx;
        return fT[idx] + f * (fT[idx + 1] - fT[idx]);
    }

    inline double cs2_of_e(double ev) const {
        if (ev <= e[0]) return cs2[0];
        double pos = (std::log(ev) - log_emin) * inv_dloge;
        int idx = (int)pos;
        if (idx >= nfast - 1) return fcs2[nfast - 1];
        double f = pos - idx;
        return fcs2[idx] + f * (fcs2[idx + 1] - fcs2[idx]);
    }

    inline double s_of_T(double Tv) const {
        if (Tv <= T[0]) return s[0] * std::pow(std::max(Tv, 1e-6) / T[0], 3.0);
        if (Tv >= T[n - 1]) return s[n - 1];
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (T[mid] <= Tv) lo = mid; else hi = mid;
        }
        double t = (Tv - T[lo]) / (T[hi] - T[lo]);
        return s[lo] + t * (s[hi] - s[lo]);
    }
};

// Warm-started Newton/fixed-point inversion from (E, Mx, My) -> (e, p, vx, vy)
static inline void invert2d_warm(double E, double Mx, double My, const EoSTable& eos,
                                 double& e_io, double& p_out, double& vx_out, double& vy_out)
{
    double Ec = std::max(E, 1e-7);
    double M2 = Mx * Mx + My * My;
    // Cap |v| <= 0.97 (|u| <= 4.0); physical freeze-out surface has |v| <= 0.82 (|u| <= 1.4)
    double vmax = (Ec < 1e-4) ? 0.85 : 0.97;
    double Mmax2 = vmax * vmax * Ec * Ec;
    if (M2 > Mmax2 && M2 > 0.0) {
        double sc = std::sqrt(Mmax2 / M2);
        Mx *= sc; My *= sc; M2 = Mmax2;
    }
    double e = (e_io > 1e-8 && e_io <= Ec) ? e_io : Ec;
    for (int it = 0; it < 16; ++it) {
        double p = eos.p_of_e(e);
        double enew = std::max(Ec - M2 / (Ec + p), 1e-7);
        if (std::abs(enew - e) <= 1e-9 * (e + 1e-10)) { e = enew; break; }
        e = enew;
    }
    double p = eos.p_of_e(e);
    double inv_ep = 1.0 / (Ec + p);
    double vx = Mx * inv_ep, vy = My * inv_ep;
    double v2 = vx * vx + vy * vy;
    if (v2 > vmax * vmax) {
        double sc = vmax / std::sqrt(v2);
        vx *= sc; vy *= sc;
    }
    e_io = e;
    p_out = p;
    vx_out = vx;
    vy_out = vy;
}

struct SurfElem {
    double tau, x, y;
    double nt, nx, ny;
    double vx, vy, g;
};

struct Vert {
    double tau, x, y, T, vx, vy;
};

static inline Vert interp_vert(const Vert& a, const Vert& b, double Tf) {
    double f = (Tf - a.T) / (b.T - a.T);
    return {
        a.tau + f * (b.tau - a.tau),
        a.x   + f * (b.x   - a.x),
        a.y   + f * (b.y   - a.y),
        Tf,
        a.vx  + f * (b.vx  - a.vx),
        a.vy  + f * (b.vy  - a.vy)
    };
}

static inline void emit_tri(const Vert& p0, const Vert& p1, const Vert& p2,
                            const Vert& hot_ref, const Vert& cold_ref,
                            std::vector<SurfElem>& out)
{
    double e1t = p1.tau - p0.tau, e1x = p1.x - p0.x, e1y = p1.y - p0.y;
    double e2t = p2.tau - p0.tau, e2x = p2.x - p0.x, e2y = p2.y - p0.y;
    double nt = 0.5 * (e1x * e2y - e1y * e2x);
    double nx = 0.5 * (e1y * e2t - e1t * e2y);
    double ny = 0.5 * (e1t * e2x - e1x * e2t);

    double dt = cold_ref.tau - hot_ref.tau;
    double dx = cold_ref.x   - hot_ref.x;
    double dy = cold_ref.y   - hot_ref.y;
    if (nt * dt + nx * dx + ny * dy < 0.0) {
        nt = -nt; nx = -nx; ny = -ny;
    }

    double vx = (p0.vx + p1.vx + p2.vx) / 3.0;
    double vy = (p0.vy + p1.vy + p2.vy) / 3.0;
    double v2 = vx * vx + vy * vy;
    if (v2 > 0.9999) {
        double s = std::sqrt(0.9999 / v2);
        vx *= s; vy *= s; v2 = 0.9999;
    }
    double g = 1.0 / std::sqrt(1.0 - v2);
    out.push_back({
        (p0.tau + p1.tau + p2.tau) / 3.0,
        (p0.x   + p1.x   + p2.x)   / 3.0,
        (p0.y   + p1.y   + p2.y)   / 3.0,
        nt, nx, ny, vx, vy, g
    });
}

static inline void march_tet(const Vert v[4], double Tf, std::vector<SurfElem>& out) {
    int hi[4], lo[4], nhi = 0, nlo = 0;
    for (int i = 0; i < 4; ++i) {
        if (v[i].T >= Tf) hi[nhi++] = i;
        else              lo[nlo++] = i;
    }
    if (nhi == 0 || nlo == 0) return;
    if (nhi == 1) {
        const Vert& H = v[hi[0]];
        emit_tri(interp_vert(H, v[lo[0]], Tf), interp_vert(H, v[lo[1]], Tf),
                 interp_vert(H, v[lo[2]], Tf), H, v[lo[0]], out);
    } else if (nlo == 1) {
        const Vert& L = v[lo[0]];
        emit_tri(interp_vert(v[hi[0]], L, Tf), interp_vert(v[hi[1]], L, Tf),
                 interp_vert(v[hi[2]], L, Tf), v[hi[0]], L, out);
    } else {
        const Vert& H0 = v[hi[0]], &H1 = v[hi[1]];
        const Vert& L0 = v[lo[0]], &L1 = v[lo[1]];
        Vert p00 = interp_vert(H0, L0, Tf), p01 = interp_vert(H0, L1, Tf);
        Vert p10 = interp_vert(H1, L0, Tf), p11 = interp_vert(H1, L1, Tf);
        Vert Hmid = {0.5*(H0.tau+H1.tau), 0.5*(H0.x+H1.x), 0.5*(H0.y+H1.y), 0, 0, 0};
        Vert Lmid = {0.5*(L0.tau+L1.tau), 0.5*(L0.x+L1.x), 0.5*(L0.y+L1.y), 0, 0, 0};
        emit_tri(p00, p01, p11, Hmid, Lmid, out);
        emit_tri(p00, p11, p10, Hmid, Lmid, out);
    }
}

static const int TET6[6][4] = {
    {0, 1, 3, 7}, {0, 1, 5, 7}, {0, 4, 5, 7},
    {0, 4, 6, 7}, {0, 2, 6, 7}, {0, 2, 3, 7}
};

extern "C" void run_hydro2d(
    int nx, int ny, double dx, double xmin, double ymin,
    double tau0, double tau_max, double Tf, double m_pi,
    double KT1, double KT2,
    const double* e_init,
    int n_eos, const double* eos_T, const double* eos_e, const double* eos_p,
    const double* eos_s, const double* eos_cs2,
    int fo_stride,
    double* out_obs)
{
    double t_wall0 = omp_get_wtime();
    bool verbose = (fo_stride < 0);
    if (fo_stride < 0) fo_stride = -fo_stride;

    EoSTable eos{n_eos, eos_T, eos_e, eos_p, eos_s, eos_cs2, 0, 0, 0, {}, {}, {}};
    eos.build_fast(4096);

    int N = nx * ny;
    std::vector<double> E(N), Mx(N, 0.0), My(N, 0.0);
    std::vector<double> e(N), p(N), vx(N, 0.0), vy(N, 0.0), T(N);
    std::vector<double> T_prev(N), vx_prev(N, 0.0), vy_prev(N, 0.0);

    double S_init = 0.0;
    for (int idx = 0; idx < N; ++idx) {
        e[idx] = std::max(e_init[idx], 1e-10);
        p[idx] = eos.p_of_e(e[idx]);
        T[idx] = eos.T_of_e(e[idx]);
        E[idx] = e[idx];
        S_init += tau0 * eos.s_of_T(T[idx]) * dx * dx;
    }
    T_prev = T;
    double tau_prev = tau0;

    std::vector<double> E1(N), Mx1(N), My1(N);
    std::vector<double> k1E(N), k1Mx(N), k1My(N);
    std::vector<double> k2E(N), k2Mx(N), k2My(N);
    std::vector<double> ux(N, 0.0), uy(N, 0.0);
    std::vector<double> sxe(N), sxux(N), sxuy(N);
    std::vector<double> sye(N), syux(N), syuy(N);

    auto prim_to_cons = [&](double ev, double uxv, double uyv,
                            double& Ev, double& Mxv, double& Myv,
                            double& vxv, double& vyv, double& pv, double& cs) {
        ev = std::max(ev, 1e-7);
        double u2 = uxv * uxv + uyv * uyv;
        if (u2 > 16.0) {
            double sc = 4.0 / std::sqrt(u2);
            uxv *= sc; uyv *= sc; u2 = 16.0;
        }
        double g2 = 1.0 + u2;
        double inv_g = 1.0 / std::sqrt(g2);
        vxv = uxv * inv_g;
        vyv = uyv * inv_g;
        pv = eos.p_of_e(ev);
        double ep = ev + pv;
        Ev = ep * g2 - pv;
        Mxv = ep * g2 * vxv;
        Myv = ep * g2 * vyv;
        cs = std::sqrt(std::max(0.05, std::min(1.0 / 3.0, eos.cs2_of_e(ev))));
    };

    auto compute_rhs = [&](double tau_cur,
                           const std::vector<double>& Ec,
                           const std::vector<double>& Mxc,
                           const std::vector<double>& Myc,
                           std::vector<double>& rE,
                           std::vector<double>& rMx,
                           std::vector<double>& rMy)
    {
        // Step 1: cell primitives (warm-started) + four-velocity (ux, uy)
        #pragma omp parallel for schedule(static)
        for (int idx = 0; idx < N; ++idx) {
            invert2d_warm(Ec[idx], Mxc[idx], Myc[idx], eos, e[idx], p[idx], vx[idx], vy[idx]);
            double v2 = std::min(vx[idx] * vx[idx] + vy[idx] * vy[idx], 0.99999);
            double g = 1.0 / std::sqrt(1.0 - v2);
            ux[idx] = g * vx[idx];
            uy[idx] = g * vy[idx];
            rE[idx]  = -(Ec[idx] + p[idx]) / tau_cur;
            rMx[idx] = -Mxc[idx] / tau_cur;
            rMy[idx] = -Myc[idx] / tau_cur;
        }

        // Step 2: minmod slopes on (e, ux, uy) -> guaranteed causal & smooth at v -> c
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny; ++j) {
            int jm = std::max(j - 1, 0), jp = std::min(j + 1, ny - 1);
            for (int i = 0; i < nx; ++i) {
                int im = std::max(i - 1, 0), ip = std::min(i + 1, nx - 1);
                int idx = j * nx + i;
                int iL = j * nx + im, iR = j * nx + ip;
                int jD = jm * nx + i, jU = jp * nx + i;
                sxe[idx]  = minmod(e[idx]  - e[iL],  e[iR]  - e[idx]);
                sxux[idx] = minmod(ux[idx] - ux[iL], ux[iR] - ux[idx]);
                sxuy[idx] = minmod(uy[idx] - uy[iL], uy[iR] - uy[idx]);
                sye[idx]  = minmod(e[idx]  - e[jD],  e[jU]  - e[idx]);
                syux[idx] = minmod(ux[idx] - ux[jD], ux[jU] - ux[idx]);
                syuy[idx] = minmod(uy[idx] - uy[jD], uy[jU] - uy[idx]);
            }
        }

        double inv_dx = 1.0 / dx;

        // Step 3: x-interface fluxes
        #pragma omp parallel for schedule(static)
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                int cL = j * nx + i, cR = cL + 1;
                double eL = e[cL] + 0.5 * sxe[cL], uxL = ux[cL] + 0.5 * sxux[cL], uyL = uy[cL] + 0.5 * sxuy[cL];
                double eR = e[cR] - 0.5 * sxe[cR], uxR = ux[cR] - 0.5 * sxux[cR], uyR = uy[cR] - 0.5 * sxuy[cR];
                double EL, MxL, MyL, vxL, vyL, pL, csL, ER, MxR, MyR, vxR, vyR, pR, csR;
                prim_to_cons(eL, uxL, uyL, EL, MxL, MyL, vxL, vyL, pL, csL);
                prim_to_cons(eR, uxR, uyR, ER, MxR, MyR, vxR, vyR, pR, csR);
                double aL = std::max(std::abs((vxL + csL) / (1.0 + vxL * csL)),
                                     std::abs((vxL - csL) / (1.0 - vxL * csL)));
                double aR = std::max(std::abs((vxR + csR) / (1.0 + vxR * csR)),
                                     std::abs((vxR - csR) / (1.0 - vxR * csR)));
                double a = std::max(aL, aR);

                double fE  = 0.5 * (MxL + MxR) - 0.5 * a * (ER - EL);
                double fMx = 0.5 * (MxL * vxL + pL + MxR * vxR + pR) - 0.5 * a * (MxR - MxL);
                double fMy = 0.5 * (MyL * vxL + MyR * vxR) - 0.5 * a * (MyR - MyL);

                if (i > 0)      { rE[cL] -= fE * inv_dx; rMx[cL] -= fMx * inv_dx; rMy[cL] -= fMy * inv_dx; }
                if (i < nx - 2) { rE[cR] += fE * inv_dx; rMx[cR] += fMx * inv_dx; rMy[cR] += fMy * inv_dx; }
            }
        }

        // Step 4: y-interface fluxes
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < nx - 1; ++i) {
            for (int j = 0; j < ny - 1; ++j) {
                int cD = j * nx + i, cU = cD + nx;
                double eD = e[cD] + 0.5 * sye[cD], uxD = ux[cD] + 0.5 * syux[cD], uyD = uy[cD] + 0.5 * syuy[cD];
                double eU = e[cU] - 0.5 * sye[cU], uxU = ux[cU] - 0.5 * syux[cU], uyU = uy[cU] - 0.5 * syuy[cU];
                double ED, MxD, MyD, vxD, vyD, pD, csD, EU, MxU, MyU, vxU, vyU, pU, csU;
                prim_to_cons(eD, uxD, uyD, ED, MxD, MyD, vxD, vyD, pD, csD);
                prim_to_cons(eU, uxU, uyU, EU, MxU, MyU, vxU, vyU, pU, csU);
                double aD = std::max(std::abs((vyD + csD) / (1.0 + vyD * csD)),
                                     std::abs((vyD - csD) / (1.0 - vyD * csD)));
                double aU = std::max(std::abs((vyU + csU) / (1.0 + vyU * csU)),
                                     std::abs((vyU - csU) / (1.0 - vyU * csU)));
                double a = std::max(aD, aU);

                double fE  = 0.5 * (MyD + MyU) - 0.5 * a * (EU - ED);
                double fMx = 0.5 * (MxD * vyD + MxU * vyU) - 0.5 * a * (MxU - MxD);
                double fMy = 0.5 * (MyD * vyD + pD + MyU * vyU + pU) - 0.5 * a * (MyU - MyD);

                if (j > 0)      { rE[cD] -= fE * inv_dx; rMx[cD] -= fMx * inv_dx; rMy[cD] -= fMy * inv_dx; }
                if (j < ny - 2) { rE[cU] += fE * inv_dx; rMx[cU] += fMx * inv_dx; rMy[cU] += fMy * inv_dx; }
            }
        }
    };

    auto apply_outflow_bc = [&](std::vector<double>& Ec, std::vector<double>& Mxc, std::vector<double>& Myc) {
        for (int j = 1; j < ny - 1; ++j) {
            int r0 = j * nx, rN = r0 + nx - 1;
            Ec[r0]  = Ec[r0 + 1];  Mxc[r0] = Mxc[r0 + 1]; Myc[r0] = Myc[r0 + 1];
            Ec[rN]  = Ec[rN - 1];  Mxc[rN] = Mxc[rN - 1]; Myc[rN] = Myc[rN - 1];
        }
        for (int i = 0; i < nx; ++i) {
            int b0 = i, b1 = nx + i;
            int tN = (ny - 1) * nx + i, t1 = (ny - 2) * nx + i;
            Ec[b0] = Ec[b1]; Mxc[b0] = Mxc[b1]; Myc[b0] = Myc[b1];
            Ec[tN] = Ec[t1]; Mxc[tN] = Mxc[t1]; Myc[tN] = Myc[t1];
        }
    };

    std::vector<SurfElem> surf;
    surf.reserve(100000);

    double dt = 0.16 * dx;
    double tau = tau0;
    int step = 0;
    double Tstop = Tf - 0.005;

    while (tau < tau_max) {
        compute_rhs(tau, E, Mx, My, k1E, k1Mx, k1My);
        #pragma omp parallel for schedule(static)
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                int idx = j * nx + i;
                E1[idx]  = E[idx]  + dt * k1E[idx];
                Mx1[idx] = Mx[idx] + dt * k1Mx[idx];
                My1[idx] = My[idx] + dt * k1My[idx];
            }
        }
        apply_outflow_bc(E1, Mx1, My1);
        compute_rhs(tau + dt, E1, Mx1, My1, k2E, k2Mx, k2My);
        #pragma omp parallel for schedule(static)
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                int idx = j * nx + i;
                E[idx]  += 0.5 * dt * (k1E[idx]  + k2E[idx]);
                Mx[idx] += 0.5 * dt * (k1Mx[idx] + k2Mx[idx]);
                My[idx] += 0.5 * dt * (k1My[idx] + k2My[idx]);
            }
        }
        apply_outflow_bc(E, Mx, My);
        double Tmax = 0.0;
        #pragma omp parallel for reduction(max:Tmax) schedule(static)
        for (int idx = 0; idx < N; ++idx) {
            invert2d_warm(E[idx], Mx[idx], My[idx], eos, e[idx], p[idx], vx[idx], vy[idx]);
            T[idx] = eos.T_of_e(e[idx]);
            if (T[idx] > Tmax) Tmax = T[idx];
        }
        tau += dt;
        step++;
        if (verbose && step % 50 == 0) {
            std::fprintf(stderr, "  step=%d tau=%.2f Tmax=%.4f ntri=%zu wall=%.2fs\n",
                         step, tau, Tmax, surf.size(), omp_get_wtime() - t_wall0);
            std::fflush(stderr);
        }

        if (step % fo_stride == 0 || Tmax < Tstop) {
            for (int j = 0; j < ny - 1; ++j) {
                double y0 = ymin + j * dx, y1 = y0 + dx;
                for (int i = 0; i < nx - 1; ++i) {
                    int c00 = j * nx + i, c10 = c00 + 1;
                    int c01 = c00 + nx,   c11 = c01 + 1;
                    double tmin = std::min({T_prev[c00], T_prev[c10], T_prev[c01], T_prev[c11],
                                            T[c00],      T[c10],      T[c01],      T[c11]});
                    double tmax = std::max({T_prev[c00], T_prev[c10], T_prev[c01], T_prev[c11],
                                            T[c00],      T[c10],      T[c01],      T[c11]});
                    if (tmin >= Tf || tmax < Tf) continue;

                    double x0 = xmin + i * dx, x1 = x0 + dx;
                    Vert cv[8] = {
                        {tau_prev, x0, y0, T_prev[c00], vx_prev[c00], vy_prev[c00]},
                        {tau_prev, x1, y0, T_prev[c10], vx_prev[c10], vy_prev[c10]},
                        {tau_prev, x0, y1, T_prev[c01], vx_prev[c01], vy_prev[c01]},
                        {tau_prev, x1, y1, T_prev[c11], vx_prev[c11], vy_prev[c11]},
                        {tau,      x0, y0, T[c00],      vx[c00],      vy[c00]},
                        {tau,      x1, y0, T[c10],      vx[c10],      vy[c10]},
                        {tau,      x0, y1, T[c01],      vx[c01],      vy[c01]},
                        {tau,      x1, y1, T[c11],      vx[c11],      vy[c11]}
                    };
                    for (int t = 0; t < 6; ++t) {
                        Vert tv[4] = { cv[TET6[t][0]], cv[TET6[t][1]], cv[TET6[t][2]], cv[TET6[t][3]] };
                        march_tet(tv, Tf, surf);
                    }
                }
            }
            T_prev = T;
            vx_prev = vx;
            vy_prev = vy;
            tau_prev = tau;
        }
        if (Tmax < Tstop) break;
    }

    double t_wall1 = omp_get_wtime();

    double sf = eos.s_of_T(Tf);
    double S_fo = 0.0, tau_f_max = 0.0;
    size_t ns = surf.size();
    for (size_t k = 0; k < ns; ++k) {
        const auto& s = surf[k];
        S_fo += sf * s.tau * s.g * (s.nt + s.vx * s.nx + s.vy * s.ny);
        if (s.tau > tau_f_max) tau_f_max = s.tau;
    }

    // Cooper-Frye spectrum (36 pT x 16 phi -> 1e-5 accurate on thermal spectra)
    const int npt = 36;
    const double pt_min = 0.01, pt_max = 3.6;
    const double dpt = (pt_max - pt_min) / (npt - 1);
    const int nphi = 16;
    const double dphi = 2.0 * M_PI / nphi;
    double cph[nphi], sph[nphi], c2ph[nphi], s2ph[nphi], c3ph[nphi], s3ph[nphi];
    for (int ip = 0; ip < nphi; ++ip) {
        double ph = (ip + 0.5) * dphi;
        cph[ip] = std::cos(ph); sph[ip] = std::sin(ph);
        c2ph[ip] = std::cos(2.0 * ph); s2ph[ip] = std::sin(2.0 * ph);
        c3ph[ip] = std::cos(3.0 * ph); s3ph[ip] = std::sin(3.0 * ph);
    }

    double tot_N = 0.0, tot_pT = 0.0;
    double q2x = 0.0, q2y = 0.0, q3x = 0.0, q3y = 0.0;

    #pragma omp parallel for reduction(+:tot_N,tot_pT,q2x,q2y,q3x,q3y) schedule(static)
    for (int ipt = 0; ipt < npt; ++ipt) {
        double pt = pt_min + ipt * dpt;
        double wt_pt = (ipt == 0 || ipt == npt - 1) ? 0.5 * dpt : dpt;
        double mt = std::sqrt(pt * pt + m_pi * m_pi);
        double dN_phi[nphi];
        for (int ip = 0; ip < nphi; ++ip) dN_phi[ip] = 0.0;

        for (size_t k = 0; k < ns; ++k) {
            const auto& s = surf[k];
            double a = s.g * mt / Tf;
            double k0e, k1e;
            bessel_K01e(a, k0e, k1e);
            double pref_t = 2.0 * s.tau * mt * s.nt * k1e;
            double pref_x = 2.0 * s.tau * pt * s.nx * k0e;
            double pref_y = 2.0 * s.tau * pt * s.ny * k0e;
            double gv_pt_T = s.g * pt / Tf;
            for (int ip = 0; ip < nphi; ++ip) {
                double b = gv_pt_T * (s.vx * cph[ip] + s.vy * sph[ip]);
                double flux = pref_t + pref_x * cph[ip] + pref_y * sph[ip];
                dN_phi[ip] += std::exp(b - a) * flux;
            }
        }
        double sum_phi = 0.0, c2s = 0.0, s2s = 0.0, c3s = 0.0, s3s = 0.0;
        for (int ip = 0; ip < nphi; ++ip) {
            double v = dN_phi[ip] * dphi;
            sum_phi += v;
            c2s += v * c2ph[ip]; s2s += v * s2ph[ip];
            c3s += v * c3ph[ip]; s3s += v * s3ph[ip];
        }
        tot_N  += wt_pt * pt * sum_phi;
        tot_pT += wt_pt * pt * pt * sum_phi;
        q2x    += wt_pt * pt * c2s; q2y += wt_pt * pt * s2s;
        q3x    += wt_pt * pt * c3s; q3y += wt_pt * pt * s3s;
    }

    double t_wall2 = omp_get_wtime();

    double meanpt = tot_pT / tot_N;
    double v2 = std::hypot(q2x, q2y) / tot_N;
    double v3 = std::hypot(q3x, q3y) / tot_N;

    auto compute_hbt = [&](double KT, double& Rout, double& Rside, double& Rlong) {
        double mT = std::sqrt(KT * KT + m_pi * m_pi);
        double bT = KT / mT;
        const int nphK = 12;
        double sum_Ro2 = 0.0, sum_Rs2 = 0.0, sum_Rl2 = 0.0;

        #pragma omp parallel for reduction(+:sum_Ro2,sum_Rs2,sum_Rl2) schedule(static)
        for (int ip = 0; ip < nphK; ++ip) {
            double ph = (ip + 0.5) * 2.0 * M_PI / nphK;
            double cp = std::cos(ph), sp = std::sin(ph);
            double W = 0.0, Xo = 0.0, Xo2 = 0.0, Xs = 0.0, Xs2 = 0.0, Z2 = 0.0;

            for (size_t k = 0; k < ns; ++k) {
                const auto& s = surf[k];
                double a = s.g * mT / Tf;
                double b = s.g * KT * (s.vx * cp + s.vy * sp) / Tf;
                double ex = std::exp(b - a);
                double k0e, k1e;
                bessel_K01e(a, k0e, k1e);
                double k2e = k0e + (2.0 / a) * k1e;

                double I0 = 2.0 * k0e;
                double I1 = 2.0 * k1e;
                double I2 = k0e + k2e;
                double I3 = 2.0 * k1e + (2.0 / a) * k2e;
                double S2 = (2.0 / a) * k1e;
                double S2C = (2.0 / a) * k2e;

                double wt = s.tau * mT * s.nt;
                double wp = s.tau * KT * (s.nx * cp + s.ny * sp);

                double w0 = ex * (wt * I1 + wp * I0);
                double w1 = ex * (wt * I2 + wp * I1);
                double w2 = ex * (wt * I3 + wp * I2);
                double wz = ex * (wt * S2C + wp * S2);

                double xp =  s.x * cp + s.y * sp;
                double yp = -s.x * sp + s.y * cp;
                double bt = bT * s.tau;

                W   += w0;
                Xo  += xp * w0 - bt * w1;
                Xo2 += xp * xp * w0 - 2.0 * xp * bt * w1 + bt * bt * w2;
                Xs  += yp * w0;
                Xs2 += yp * yp * w0;
                Z2  += s.tau * s.tau * wz;
            }
            sum_Ro2 += (Xo2 / W - (Xo / W) * (Xo / W));
            sum_Rs2 += (Xs2 / W - (Xs / W) * (Xs / W));
            sum_Rl2 += (Z2 / W);
        }
        Rout  = std::sqrt(sum_Ro2 / nphK);
        Rside = std::sqrt(sum_Rs2 / nphK);
        Rlong = std::sqrt(sum_Rl2 / nphK);
    };

    double Ro1, Rs1, Rl1, Ro2, Rs2, Rl2;
    compute_hbt(KT1, Ro1, Rs1, Rl1);
    compute_hbt(KT2, Ro2, Rs2, Rl2);

    double t_wall3 = omp_get_wtime();
    if (verbose) {
        std::fprintf(stderr, "[hydro2d] steps=%d tau_end=%.2f ntri=%zu | hydro=%.2fs cf=%.2fs hbt=%.2fs\n",
                     step, tau, ns, t_wall1 - t_wall0, t_wall2 - t_wall1, t_wall3 - t_wall2);
    }

    out_obs[0]  = meanpt;
    out_obs[1]  = tot_N;
    out_obs[2]  = S_fo;
    out_obs[3]  = S_init;
    out_obs[4]  = tau_f_max;
    out_obs[5]  = v2;
    out_obs[6]  = v3;
    out_obs[7]  = Ro1;
    out_obs[8]  = Rs1;
    out_obs[9]  = Rl1;
    out_obs[10] = Ro2;
    out_obs[11] = Rs2;
    out_obs[12] = Rl2;
    out_obs[13] = (double)ns;
}
