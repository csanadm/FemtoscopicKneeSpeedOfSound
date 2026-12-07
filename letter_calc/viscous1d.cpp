// 1+1D boost-invariant, azimuthally symmetric DNMR relativistic viscous hydrodynamics
// Compiled as a shared library for Python ctypes:
//   g++ -O3 -march=native -shared -fPIC viscous1d.cpp -o libviscous1d.so
//
// Units: fm, GeV; hbarc = 0.19733 GeV fm.
// Coordinates: (tau, r, phi, eta_s) with azimuthal symmetry and boost invariance.
// Shear stress in orthonormal comoving frame (e_r, e_phi, e_eta):
//   pi_rad = -(pi_phi + pi_eta), so pi^{mu nu} is automatically traceless and orthogonal to u^mu.

#include <cmath>
#include <vector>
#include <algorithm>

static inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (a > 0.0) ? std::min(a, b) : std::max(a, b);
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
    std::vector<double> fp, fT, fs, fcs2;

    void build_fast(int nf = 4096) {
        nfast = nf;
        log_emin = std::log(e[0]);
        double log_emax = std::log(e[n - 1]);
        inv_dloge = (nf - 1) / (log_emax - log_emin);
        fp.resize(nf); fT.resize(nf); fs.resize(nf); fcs2.resize(nf);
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
            fs[i]   = s[lo]   + t * (s[hi]   - s[lo]);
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

    inline double s_of_e(double ev) const {
        if (ev <= e[0]) return s[0] * std::pow(std::max(ev, 1e-14) / e[0], 0.75);
        double pos = (std::log(ev) - log_emin) * inv_dloge;
        int idx = (int)pos;
        if (idx >= nfast - 1) return fs[nfast - 1];
        double f = pos - idx;
        return fs[idx] + f * (fs[idx + 1] - fs[idx]);
    }

    inline double cs2_of_e(double ev) const {
        if (ev <= e[0]) return cs2[0];
        double pos = (std::log(ev) - log_emin) * inv_dloge;
        int idx = (int)pos;
        if (idx >= nfast - 1) return fcs2[nfast - 1];
        double f = pos - idx;
        return fcs2[idx] + f * (fcs2[idx + 1] - fcs2[idx]);
    }
};

struct ViscParams {
    double eta_over_s;     // constant eta/s (dimensionless)
    double zeta_max;       // peak of zeta/s(T) (dimensionless)
    double zeta_Tpeak;     // peak temperature [GeV]
    double zeta_width;     // Cauchy width [GeV]
    double hbarc;          // 0.19733 GeV fm
    int init_ns;           // 1 = Navier-Stokes at tau0, 0 = zero initial pi, Pi
    int use_nonlinear;     // 1 = full DNMR (delta_pipi, tau_pipi, lambda), 0 = simple IS
};

static inline double zeta_over_s(double T, const ViscParams& vp) {
    if (vp.zeta_max <= 0.0) return 0.0;
    double x = (T - vp.zeta_Tpeak) / vp.zeta_width;
    return vp.zeta_max / (1.0 + x * x);
}

// Recover (e, p, v) from (E, M) and viscous stresses (Pi, pi_rad)
static inline void invert_primitives(
    double E, double M, double Pi, double pi_rad,
    const EoSTable& eos,
    double& e_out, double& p_out, double& v_out,
    int n_it = 30)
{
    double Ec = std::max(E, 1e-10);
    double visc_p = Pi + pi_rad;
    double e = Ec;
    for (int it = 0; it < n_it; ++it) {
        double p = eos.p_of_e(e);
        double denom = Ec + p + visc_p;
        if (denom < 1e-10) denom = 1e-10;
        double M_eff = std::max(-0.999999 * denom, std::min(0.999999 * denom, M));
        double enew = std::max(Ec - (M_eff * M_eff) / denom, 1e-12);
        if (std::abs(enew - e) < 1e-11 * (e + 1e-12)) { e = enew; break; }
        e = enew;
    }
    double p = eos.p_of_e(e);
    double denom = std::max(Ec + p + visc_p, 1e-10);
    double v = M / denom;
    if (v > 0.99999) v = 0.99999;
    if (v < -0.99999) v = -0.99999;
    e_out = e;
    p_out = p;
    v_out = v;
}

// Smooth regulation in ultra-dilute corona (T << Tf) so viscous stress never violates positivity
// Returns 1 if regulation was active above T_check, else 0.
static inline int regulate_viscous(
    double e, double p, double T,
    double& pi_eta, double& pi_phi, double& Pi,
    double T_check)
{
    // Smooth damping factor active only far below freeze-out (T < 0.085 GeV)
    if (T < 0.09) {
        double damp = 0.5 * (1.0 + std::tanh((T - 0.07) / 0.01));
        pi_eta *= damp;
        pi_phi *= damp;
        Pi *= damp;
    }
    double pi_rad = -(pi_phi + pi_eta);
    double pi_norm = std::sqrt(pi_rad * pi_rad + pi_phi * pi_phi + pi_eta * pi_eta + 3.0 * Pi * Pi);
    double ideal_norm = std::sqrt(e * e + 3.0 * p * p);
    double limit = 0.85 * ideal_norm;
    if (pi_norm > limit && pi_norm > 1e-16) {
        double fac = limit / pi_norm;
        pi_eta *= fac;
        pi_phi *= fac;
        Pi *= fac;
        return (T >= T_check) ? 1 : 0;
    }
    return 0;
}

extern "C" int run_viscous1d(
    int nr, double dr, double tau0, double dt, double tau_max, double Tstop,
    const double* e_init, const double* v_init,
    int n_eos, const double* eos_T, const double* eos_e, const double* eos_p,
    const double* eos_s, const double* eos_cs2,
    double eta_over_s, double zeta_max, double zeta_Tpeak, double zeta_width,
    int init_ns, int use_nonlinear, int stride, int max_frames,
    double* out_taus, double* out_T, double* out_v,
    double* out_pi_eta, double* out_pi_phi, double* out_Pi,
    int* out_reg_count)
{
    EoSTable eos{n_eos, eos_T, eos_e, eos_p, eos_s, eos_cs2, 0.0, 0.0, 0, {}, {}, {}, {}};
    eos.build_fast(4096);
    ViscParams vp{eta_over_s, zeta_max, zeta_Tpeak, zeta_width, 0.19733, init_ns, use_nonlinear};
    bool is_visc = (eta_over_s > 0.0 || zeta_max > 0.0);

    std::vector<double> r(nr);
    for (int i = 0; i < nr; ++i) r[i] = (i + 0.5) * dr;

    std::vector<double> E(nr), M(nr), pi_eta(nr, 0.0), pi_phi(nr, 0.0), Pi(nr, 0.0);
    std::vector<double> e(nr), p(nr), v(nr), T(nr), s(nr), g(nr), g_prev(nr);

    for (int i = 0; i < nr; ++i) {
        e[i] = std::max(e_init[i], 1e-10);
        p[i] = eos.p_of_e(e[i]);
        T[i] = eos.T_of_e(e[i]);
        s[i] = eos.s_of_e(e[i]);
        v[i] = v_init[i];
        g[i] = 1.0 / std::sqrt(1.0 - v[i] * v[i]);
        g_prev[i] = g[i];
        if (is_visc && init_ns) {
            double eta = vp.eta_over_s * s[i] * vp.hbarc;
            double zeta = zeta_over_s(T[i], vp) * s[i] * vp.hbarc;
            // Bjorken Navier-Stokes initial condition
            pi_eta[i] = -(4.0 / 3.0) * eta / tau0;
            pi_phi[i] = +(2.0 / 3.0) * eta / tau0;
            Pi[i] = -zeta / tau0;
            regulate_viscous(e[i], p[i], T[i], pi_eta[i], pi_phi[i], Pi[i], 0.14);
        }
        double pi_rad = -(pi_phi[i] + pi_eta[i]);
        double g2 = g[i] * g[i];
        E[i] = (e[i] + p[i] + Pi[i]) * g2 - (p[i] + Pi[i]) + g2 * v[i] * v[i] * pi_rad;
        M[i] = (e[i] + p[i] + Pi[i] + pi_rad) * g2 * v[i];
    }

    // Working arrays
    std::vector<double> k1E(nr), k1M(nr), k1pe(nr), k1pp(nr), k1Pi(nr);
    std::vector<double> k2E(nr), k2M(nr), k2pe(nr), k2pp(nr), k2Pi(nr);
    std::vector<double> E1(nr), M1(nr), pe1(nr), pp1(nr), Pi1(nr);
    std::vector<double> dgdt(nr, 0.0);

    // Ghost-padded arrays (2 ghosts on each side: size nr + 4)
    int ng = nr + 4;
    std::vector<double> Eg(ng), Mg(ng), peg(ng), ppg(ng), Pig(ng);
    std::vector<double> dE(nr + 2), dM(nr + 2), dpe(nr + 2), dpp(nr + 2), dPi(nr + 2);
    std::vector<double> FE(nr + 1), FM(nr + 1);
    std::vector<double> gv_pad(ng), u_r(nr);

    auto compute_rhs = [&](double tau_cur,
                           const std::vector<double>& Ec,
                           const std::vector<double>& Mc,
                           const std::vector<double>& pec,
                           const std::vector<double>& ppc,
                           const std::vector<double>& Pic,
                           const std::vector<double>& dgdt_cur,
                           std::vector<double>& rE,
                           std::vector<double>& rM,
                           std::vector<double>& rpe,
                           std::vector<double>& rpp,
                           std::vector<double>& rPi)
    {
        // Recover cell-center primitives
        for (int i = 0; i < nr; ++i) {
            double pi_rad = -(ppc[i] + pec[i]);
            invert_primitives(Ec[i], Mc[i], Pic[i], pi_rad, eos, e[i], p[i], v[i], 30);
            T[i] = eos.T_of_e(e[i]);
            s[i] = eos.s_of_e(e[i]);
            g[i] = 1.0 / std::sqrt(1.0 - v[i] * v[i]);
            u_r[i] = g[i] * v[i];
        }

        // Pad ghosts: reflective at r=0 (E, pi_eta, pi_phi, Pi even; M, u_r odd), outflow at rmax
        auto pad_arr = [&](const std::vector<double>& a, std::vector<double>& ag, bool odd) {
            ag[0] = odd ? -a[1] : a[1];
            ag[1] = odd ? -a[0] : a[0];
            for (int i = 0; i < nr; ++i) ag[i + 2] = a[i];
            ag[nr + 2] = a[nr - 1];
            ag[nr + 3] = a[nr - 1];
        };
        pad_arr(Ec, Eg, false);
        pad_arr(Mc, Mg, true);
        pad_arr(pec, peg, false);
        pad_arr(ppc, ppg, false);
        pad_arr(Pic, Pig, false);
        pad_arr(u_r, gv_pad, true);

        // Minmod slopes for indices 1 .. nr+2 (stored in 0 .. nr+1)
        for (int i = 0; i < nr + 2; ++i) {
            int j = i + 1;
            dE[i]  = minmod(Eg[j] - Eg[j - 1], Eg[j + 1] - Eg[j]);
            dM[i]  = minmod(Mg[j] - Mg[j - 1], Mg[j + 1] - Mg[j]);
            dpe[i] = minmod(peg[j] - peg[j - 1], peg[j + 1] - peg[j]);
            dpp[i] = minmod(ppg[j] - ppg[j - 1], ppg[j + 1] - ppg[j]);
            dPi[i] = minmod(Pig[j] - Pig[j - 1], Pig[j + 1] - Pig[j]);
        }

        // Interface fluxes i = 0 .. nr (between padded cells i+1 and i+2)
        for (int i = 0; i <= nr; ++i) {
            double EL = Eg[i + 1] + 0.5 * dE[i];
            double ML = Mg[i + 1] + 0.5 * dM[i];
            double peL = peg[i + 1] + 0.5 * dpe[i];
            double ppL = ppg[i + 1] + 0.5 * dpp[i];
            double PiL = Pig[i + 1] + 0.5 * dPi[i];
            double prL = -(ppL + peL);

            double ER = Eg[i + 2] - 0.5 * dE[i + 1];
            double MR = Mg[i + 2] - 0.5 * dM[i + 1];
            double peR = peg[i + 2] - 0.5 * dpe[i + 1];
            double ppR = ppg[i + 2] - 0.5 * dpp[i + 1];
            double PiR = Pig[i + 2] - 0.5 * dPi[i + 1];
            double prR = -(ppR + peR);

            double eL, pL, vL, eR, pR, vR;
            invert_primitives(EL, ML, PiL, prL, eos, eL, pL, vL, 25);
            invert_primitives(ER, MR, PiR, prR, eos, eR, pR, vR, 25);

            double cs2L = std::max(0.05, std::min(1.0 / 3.0, eos.cs2_of_e(eL)));
            double cs2R = std::max(0.05, std::min(1.0 / 3.0, eos.cs2_of_e(eR)));
            if (is_visc) {
                // Israel-Stewart causal signal speed boost: 4/(3*5) = 4/15
                if (vp.eta_over_s > 0.0) {
                    cs2L = std::min(0.95, cs2L + 4.0 / 15.0);
                    cs2R = std::min(0.95, cs2R + 4.0 / 15.0);
                }
            }
            double csL = std::sqrt(cs2L), csR = std::sqrt(cs2R);
            double aL = std::max(std::abs((vL + csL) / (1.0 + vL * csL)),
                                 std::abs((vL - csL) / (1.0 - vL * csL)));
            double aR = std::max(std::abs((vR + csR) / (1.0 + vR * csR)),
                                 std::abs((vR - csR) / (1.0 - vR * csR)));
            double a = std::max(aL, aR);

            double TrrL = ML * vL + pL + PiL + prL;
            double TrrR = MR * vR + pR + PiR + prR;

            FE[i] = 0.5 * (ML + MR) - 0.5 * a * (ER - EL);
            FM[i] = 0.5 * (TrrL + TrrR) - 0.5 * a * (MR - ML);
        }

        // Cell updates for E, M
        for (int i = 0; i < nr; ++i) {
            double pr = -(ppc[i] + pec[i]);
            double Trr = Mc[i] * v[i] + p[i] + Pic[i] + pr;
            rE[i] = -(FE[i + 1] - FE[i]) / dr - (Ec[i] + p[i] + Pic[i] + pec[i]) / tau_cur - Mc[i] / r[i];
            rM[i] = -(FM[i + 1] - FM[i]) / dr - Mc[i] / tau_cur - (Trr - (p[i] + Pic[i] + ppc[i])) / r[i];
        }

        if (!is_visc) {
            for (int i = 0; i < nr; ++i) { rpe[i] = 0.0; rpp[i] = 0.0; rPi[i] = 0.0; }
            return;
        }

        // Viscous relaxation + 2nd-order upwind advection
        for (int i = 0; i < nr; ++i) {
            int j = i + 2;
            // Central difference for d(gamma*v)/dr
            double d_ur_dr = (gv_pad[j + 1] - gv_pad[j - 1]) / (2.0 * dr);
            double theta = dgdt_cur[i] + d_ur_dr + g[i] / tau_cur + u_r[i] / r[i];

            double sig_eta = theta / 3.0 - g[i] / tau_cur;
            double sig_phi = theta / 3.0 - u_r[i] / r[i];
            double sig_rad = -(sig_eta + sig_phi);

            // Upwind spatial derivative v * d(X)/dr using minmod slopes
            auto upwind_adv = [&](const std::vector<double>& xg, const std::vector<double>& dx) {
                if (v[i] >= 0.0) {
                    double xL = xg[j]     - 0.5 * dx[i + 1];
                    double xLm = xg[j - 1] - 0.5 * dx[i];
                    // Actually use interface upwind values: (x_{i+1/2}^L - x_{i-1/2}^L)/dr
                    double xR_face = xg[j] + 0.5 * dx[i + 1];
                    double xL_face = xg[j - 1] + 0.5 * dx[i];
                    (void)xL; (void)xLm;
                    return v[i] * (xR_face - xL_face) / dr;
                } else {
                    double xR_face = xg[j + 1] - 0.5 * dx[i + 2];
                    double xL_face = xg[j]     - 0.5 * dx[i + 1];
                    return v[i] * (xR_face - xL_face) / dr;
                }
            };

            double adv_pe = upwind_adv(peg, dpe);
            double adv_pp = upwind_adv(ppg, dpp);
            double adv_Pi = upwind_adv(Pig, dPi);

            double T_eff = std::max(T[i], 0.06);
            double cs2 = std::max(0.05, std::min(1.0 / 3.0 - 1e-4, eos.cs2_of_e(e[i])));
            double pr = -(ppc[i] + pec[i]);

            // Shear relaxation
            if (vp.eta_over_s > 0.0) {
                double eta = vp.eta_over_s * s[i] * vp.hbarc;
                double tau_pi = std::max(5.0 * vp.eta_over_s * vp.hbarc / T_eff, 0.1);
                double delta_pipi = (4.0 / 3.0) * tau_pi;
                double tau_pipi = (10.0 / 7.0) * tau_pi;
                double lam_piPi = (6.0 / 5.0) * tau_pi;

                // Traceless pi^{lam <mu} sigma^{nu>}_lam = -(pi_a sigma_a - mean)
                double ps_eta = pec[i] * sig_eta;
                double ps_phi = ppc[i] * sig_phi;
                double ps_rad = pr * sig_rad;
                double ps_mean = (ps_eta + ps_phi + ps_rad) / 3.0;
                double N_eta = -(ps_eta - ps_mean);
                double N_phi = -(ps_phi - ps_mean);

                double src_pe = 2.0 * eta * sig_eta - pec[i];
                double src_pp = 2.0 * eta * sig_phi - ppc[i];
                if (vp.use_nonlinear) {
                    src_pe += -delta_pipi * theta * pec[i] - tau_pipi * N_eta + lam_piPi * Pic[i] * sig_eta;
                    src_pp += -delta_pipi * theta * ppc[i] - tau_pipi * N_phi + lam_piPi * Pic[i] * sig_phi;
                }
                rpe[i] = -adv_pe + src_pe / (g[i] * tau_pi);
                rpp[i] = -adv_pp + src_pp / (g[i] * tau_pi);
            } else {
                rpe[i] = 0.0;
                rpp[i] = 0.0;
            }

            // Bulk relaxation
            if (vp.zeta_max > 0.0) {
                double zos = zeta_over_s(T_eff, vp);
                double zeta = zos * s[i] * vp.hbarc;
                double fac = 1.0 / 3.0 - cs2;
                double denom_b = 15.0 * fac * fac * std::max(e[i] + p[i], 1e-8);
                double tau_Pi = (zos > 1e-6) ? (zeta / denom_b) : 0.2;
                tau_Pi = std::max(0.1, std::min(5.0, tau_Pi));
                double delta_PiPi = (2.0 / 3.0) * tau_Pi;
                double lam_Pipi = (8.0 / 5.0) * fac * tau_Pi;
                double pi_dot_sig = pec[i] * sig_eta + ppc[i] * sig_phi + pr * sig_rad;

                double src_Pi = -zeta * theta - Pic[i];
                if (vp.use_nonlinear) {
                    src_Pi += -delta_PiPi * theta * Pic[i] + lam_Pipi * pi_dot_sig;
                }
                rPi[i] = -adv_Pi + src_Pi / (g[i] * tau_Pi);
            } else {
                rPi[i] = 0.0;
            }
        }
    };

    int frame = 0;
    auto save_frame = [&](double tau_cur) {
        if (frame >= max_frames) return;
        out_taus[frame] = tau_cur;
        for (int i = 0; i < nr; ++i) {
            int idx = frame * nr + i;
            out_T[idx] = T[i];
            out_v[idx] = v[i];
            out_pi_eta[idx] = pi_eta[i];
            out_pi_phi[idx] = pi_phi[i];
            out_Pi[idx] = Pi[i];
        }
        frame++;
    };

    save_frame(tau0);

    double tau = tau0;
    int step = 0;
    int reg_count = 0;
    std::vector<double> g_stage1(nr), dgdt_stage2(nr);

    while (tau < tau_max && frame < max_frames) {
        // Save Lorentz factor at start of step
        for (int i = 0; i < nr; ++i) g_prev[i] = g[i];

        // Stage 1
        compute_rhs(tau, E, M, pi_eta, pi_phi, Pi, dgdt, k1E, k1M, k1pe, k1pp, k1Pi);
        for (int i = 0; i < nr; ++i) {
            E1[i] = E[i] + dt * k1E[i];
            M1[i] = M[i] + dt * k1M[i];
            pe1[i] = pi_eta[i] + dt * k1pe[i];
            pp1[i] = pi_phi[i] + dt * k1pp[i];
            Pi1[i] = Pi[i] + dt * k1Pi[i];
            if (is_visc) {
                double e_tmp, p_tmp, v_tmp;
                invert_primitives(E1[i], M1[i], Pi1[i], -(pp1[i] + pe1[i]), eos, e_tmp, p_tmp, v_tmp, 25);
                double T_tmp = eos.T_of_e(e_tmp);
                reg_count += regulate_viscous(e_tmp, p_tmp, T_tmp, pe1[i], pp1[i], Pi1[i], 0.14);
                g_stage1[i] = 1.0 / std::sqrt(1.0 - v_tmp * v_tmp);
                dgdt_stage2[i] = (g_stage1[i] - g_prev[i]) / dt;
            } else {
                dgdt_stage2[i] = 0.0;
            }
        }

        // Stage 2
        compute_rhs(tau + dt, E1, M1, pe1, pp1, Pi1, dgdt_stage2, k2E, k2M, k2pe, k2pp, k2Pi);
        double Tmax = 0.0;
        for (int i = 0; i < nr; ++i) {
            E[i]      += 0.5 * dt * (k1E[i]  + k2E[i]);
            M[i]      += 0.5 * dt * (k1M[i]  + k2M[i]);
            pi_eta[i] += 0.5 * dt * (k1pe[i] + k2pe[i]);
            pi_phi[i] += 0.5 * dt * (k1pp[i] + k2pp[i]);
            Pi[i]     += 0.5 * dt * (k1Pi[i] + k2Pi[i]);
            double e_tmp, p_tmp, v_tmp;
            invert_primitives(E[i], M[i], Pi[i], -(pi_phi[i] + pi_eta[i]), eos, e_tmp, p_tmp, v_tmp, 35);
            double T_tmp = eos.T_of_e(e_tmp);
            if (is_visc) {
                reg_count += regulate_viscous(e_tmp, p_tmp, T_tmp, pi_eta[i], pi_phi[i], Pi[i], 0.14);
                invert_primitives(E[i], M[i], Pi[i], -(pi_phi[i] + pi_eta[i]), eos, e_tmp, p_tmp, v_tmp, 25);
                T_tmp = eos.T_of_e(e_tmp);
            }
            e[i] = e_tmp; p[i] = p_tmp; v[i] = v_tmp; T[i] = T_tmp;
            double g_new = 1.0 / std::sqrt(1.0 - v_tmp * v_tmp);
            dgdt[i] = (g_new - g_prev[i]) / dt;
            g[i] = g_new;
            if (T_tmp > Tmax) Tmax = T_tmp;
        }
        tau += dt;
        step++;
        if (step % stride == 0 || Tmax < Tstop) {
            save_frame(tau);
        }
        if (Tmax < Tstop) break;
    }

    *out_reg_count = reg_count;
    return frame;
}

// Fast C++ Cooper-Frye spectrum (<pT>, yield) and 3D HBT radii with viscous delta-f
// for a 1+1D freeze-out isotherm (rm, tm, drs, dts, vm, pem, ppm, Pim).
extern "C" void cf_viscous_1d(
    int nsurf, const double* rm, const double* tm, const double* drs, const double* dts,
    const double* vm, const double* pem, const double* ppm, const double* Pim,
    double Tf, double wf, double m_pi, double c0_b, double c1_b, int use_df,
    double KT1, double KT2,
    double* out_res)
{
    // All integrands are strictly even in eta and phi -> integrate [0, 4] x [0, pi] and multiply by 4!
    const int neta = 41;
    const double eta_max = 4.0;
    const double deta = eta_max / (neta - 1);
    const int nphi = 24;
    const double dphi = M_PI / nphi;
    double ch[neta], sh[neta], w_eta[neta];
    for (int ie = 0; ie < neta; ++ie) {
        double eta = ie * deta;
        ch[ie] = std::cosh(eta);
        sh[ie] = std::sinh(eta);
        w_eta[ie] = 2.0 * ((ie == 0 || ie == neta - 1) ? 0.5 * deta : deta);
    }
    double cp[nphi], sp[nphi];
    for (int ip = 0; ip < nphi; ++ip) {
        double ph = (ip + 0.5) * dphi;
        cp[ip] = std::cos(ph);
        sp[ip] = std::sin(ph);
    }
    const double dphi2 = 2.0 * dphi;

    // 1. Spectrum & <pT> on 40-point pT grid
    const int npt = 40;
    const double pt_min = 0.01, pt_max = 3.8;
    const double dpt = (pt_max - pt_min) / (npt - 1);
    double tot_N = 0.0, tot_pT = 0.0;

    for (int k = 0; k < npt; ++k) {
        double pt = pt_min + k * dpt;
        double wt_pt = (k == 0 || k == npt - 1) ? 0.5 * dpt : dpt;
        double mt = std::sqrt(pt * pt + m_pi * m_pi);
        double dN = 0.0;
        for (int i = 0; i < nsurf; ++i) {
            double v = vm[i];
            double g = 1.0 / std::sqrt(1.0 - v * v);
            double pr = -(ppm[i] + pem[i]);
            double inv_2T2w = 1.0 / (2.0 * Tf * Tf * wf);
            double Pi_w = Pim[i] / wf;
            double tr = tm[i] * rm[i];
            double acc = 0.0;
            for (int ie = 0; ie < neta; ++ie) {
                double c = ch[ie], s = sh[ie], we = w_eta[ie];
                double pe_kee2 = pem[i] * mt * mt * s * s;
                double m_c_dr = mt * c * drs[i];
                for (int ip = 0; ip < nphi; ++ip) {
                    double ku = g * (mt * c - v * pt * cp[ip]);
                    double f0 = std::exp(-ku / Tf);
                    double fac = 1.0;
                    if (use_df) {
                        double ker = g * (v * mt * c - pt * cp[ip]);
                        double kep = -pt * sp[ip];
                        double kkpi = pr * ker * ker + ppm[i] * kep * kep + pe_kee2;
                        double df = kkpi * inv_2T2w + Pi_w * (c0_b + c1_b * (ku / Tf));
                        fac = std::max(0.0, std::min(3.0, 1.0 + df));
                    }
                    double meas = m_c_dr - pt * cp[ip] * dts[i];
                    acc += we * meas * f0 * fac;
                }
            }
            dN += tr * dphi2 * acc;
        }
        tot_N  += wt_pt * pt * dN;
        tot_pT += wt_pt * pt * pt * dN;
    }

    // 2. HBT radii at KT1, KT2
    auto hbt = [&](double KT, double& Ro, double& Rs, double& Rl) {
        double mT = std::sqrt(KT * KT + m_pi * m_pi);
        double bT = KT / mT;
        double W = 0.0, Xo = 0.0, Xo2 = 0.0, Y2 = 0.0, Z2 = 0.0;
        for (int i = 0; i < nsurf; ++i) {
            double v = vm[i];
            double g = 1.0 / std::sqrt(1.0 - v * v);
            double pr = -(ppm[i] + pem[i]);
            double inv_2T2w = 1.0 / (2.0 * Tf * Tf * wf);
            double Pi_w = Pim[i] / wf;
            double tr = tm[i] * rm[i];
            for (int ie = 0; ie < neta; ++ie) {
                double c = ch[ie], s = sh[ie], we = w_eta[ie];
                double pe_kee2 = pem[i] * mT * mT * s * s;
                double m_c_dr = mT * c * drs[i];
                double t = tm[i] * c;
                double z2 = tm[i] * tm[i] * s * s;
                for (int ip = 0; ip < nphi; ++ip) {
                    double ku = g * (mT * c - v * KT * cp[ip]);
                    double f0 = std::exp(-ku / Tf);
                    double fac = 1.0;
                    if (use_df) {
                        double ker = g * (v * mT * c - KT * cp[ip]);
                        double kep = -KT * sp[ip];
                        double kkpi = pr * ker * ker + ppm[i] * kep * kep + pe_kee2;
                        double df = kkpi * inv_2T2w + Pi_w * (c0_b + c1_b * (ku / Tf));
                        fac = std::max(0.0, std::min(3.0, 1.0 + df));
                    }
                    double w = tr * we * dphi2 * (m_c_dr - KT * cp[ip] * dts[i]) * f0 * fac;
                    double x = rm[i] * cp[ip];
                    double y = rm[i] * sp[ip];
                    double xo = x - bT * t;
                    W   += w;
                    Xo  += w * xo;
                    Xo2 += w * xo * xo;
                    Y2  += w * y * y;
                    Z2  += w * z2;
                }
            }
        }
        Ro = std::sqrt(Xo2 / W - (Xo / W) * (Xo / W));
        Rs = std::sqrt(Y2 / W);
        Rl = std::sqrt(Z2 / W);
    };

    double Ro1, Rs1, Rl1, Ro2, Rs2, Rl2;
    hbt(KT1, Ro1, Rs1, Rl1);
    hbt(KT2, Ro2, Rs2, Rl2);

    out_res[0] = tot_pT / tot_N;
    out_res[1] = tot_N;
    out_res[2] = Ro1; out_res[3] = Rs1; out_res[4] = Rl1;
    out_res[5] = Ro2; out_res[6] = Rs2; out_res[7] = Rl2;
}
