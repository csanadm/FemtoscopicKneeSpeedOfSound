"""Analyze all 108 event-by-event 2+1D fluctuating hydrodynamic events across
five TRENTo/Glauber initial-state models:
1. Per-model direct OLS and event-by-event multiple regression (ln N, ln R_Q) & (ln N, ln R)
2. Control-variate population slopes anchored to the 25,000-event Glauber x_Q, x_R
3. Global 108-event pooled regression testing the exact dilation-symmetry exponent -3.
"""
import os, json
import numpy as np

CALC = os.path.dirname(os.path.abspath(__file__))

# High-statistics (25,000-event, b<0.6 fm) population x_R and x_Q from glauber_analysis.txt
POP_STATS = {
    "two_comp": dict(label="Two-comp.",      xR=(-0.0365, 0.0036), xQ=(-0.0379, 0.0031)),
    "p0_base":  dict(label="p=0, k=1.6",     xR=(+0.0019, 0.0036), xQ=(+0.0070, 0.0032)),
    "p0_w09":   dict(label="p=0, w=0.9",     xR=(+0.0185, 0.0035), xQ=(+0.0196, 0.0032)),
    "p1_wn":    dict(label="p=1 (WN)",       xR=(+0.0293, 0.0036), xQ=(+0.0298, 0.0034)),
    "p0_k30":   dict(label="p=0, k=3.0",     xR=(+0.0288, 0.0044), xQ=(+0.0332, 0.0040)),
}


def multireg(lnN, lnR, y):
    X = np.column_stack([np.ones_like(lnN), lnN, lnR])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - 3
    cov = np.linalg.inv(X.T @ X) * np.dot(res, res) / dof
    se = np.sqrt(np.diag(cov))
    R2 = float(1.0 - np.var(res) / np.var(y))
    return beta, se, cov, R2, float(np.std(res))


def main():
    pr = json.load(open(os.path.join(CALC, "fluct2d_pure_resc.json")))
    a0_pr, a0_pr_se = pr["mean"]["meanpt"], pr["se"]["meanpt"]
    aV0_pr, aV0_pr_se = pr["mean"]["V03"], pr["se"]["V03"]
    print(f"Pure rescaling (8 fluct. profiles): a_pT^(0) = {a0_pr:.4f} +- {a0_pr_se:.4f}, "
          f"a_VHBT^(0) = {aV0_pr:.4f} +- {aV0_pr_se:.4f}")
    print(f"  a_o/s/l = {pr['mean']['Ro03']:.3f}/{pr['mean']['Rs03']:.3f}/{pr['mean']['Rl03']:.3f}, "
          f"Sf/S0 = {pr['mean']['Sf_S0']:.4f}\n")

    tags = ["two_comp", "p0_base", "p0_w09", "p1_wn", "p0_k30"]
    summary = {"pure_resc": pr["mean"], "pure_resc_se": pr["se"], "models": {}}

    all_lnN, all_lnRQ, all_lnR, all_lnpT, all_lnV, all_mod = [], [], [], [], [], []
    all_lnRo, all_lnRs, all_lnRl = [], [], []

    print("Per-model event-by-event 2+1D fluctuating regression & control-variate population slopes:")
    for im, tag in enumerate(tags):
        d = json.load(open(os.path.join(CALC, f"fluct2d_{tag}.json")))
        evs = d["events"]
        lnS = np.log([e["S"] for e in evs])
        lnN = np.log([e["yield_"] for e in evs])
        lnR = np.log([e["R"] for e in evs])
        lnQ = np.log([e["Q"] for e in evs])
        lnRQ = (lnS - 4.0 * lnQ) / 3.0
        lnpT = np.log([e["meanpt"] for e in evs])
        lnRo = np.log([e["Ro03"] for e in evs])
        lnRs = np.log([e["Rs03"] for e in evs])
        lnRl = np.log([e["Rl03"] for e in evs])
        lnV = lnRo + lnRs + lnRl

        all_lnN.append(lnN - lnN.mean())
        all_lnRQ.append(lnRQ - lnRQ.mean())
        all_lnR.append(lnR - lnR.mean())
        all_lnpT.append(lnpT - lnpT.mean())
        all_lnV.append(lnV - lnV.mean())
        all_lnRo.append(lnRo - lnRo.mean())
        all_lnRs.append(lnRs - lnRs.mean())
        all_lnRl.append(lnRl - lnRl.mean())
        all_mod.append(np.full(len(evs), im))

        # Regression for <pT> on (ln N, ln R_Q)
        bQ, seQ, covQ, R2Q, rstdQ = multireg(lnN, lnRQ, lnpT)
        # Regression for V_HBT on (ln N, ln R_Q) and on (ln N, ln R)
        bVR, seVR, covVR, R2VR, rstdVR = multireg(lnN, lnR, lnV)
        bVQ, seVQ, covVQ, R2VQ, rstdVQ = multireg(lnN, lnRQ, lnV)
        bRl, seRl, covRl, R2Rl, _ = multireg(lnN, lnR, lnRl)
        bRs, seRs, covRs, R2Rs, _ = multireg(lnN, lnR, lnRs)
        bRo, seRo, covRo, R2Ro, _ = multireg(lnN, lnR, lnRo)

        xQ_pop, xQ_pop_se = POP_STATS[tag]["xQ"]
        xR_pop, xR_pop_se = POP_STATS[tag]["xR"]

        # Control-variate population slope: a_pop = b_N + b_R * x_pop
        # Var(a_pop) = [1, x_pop] Cov(b_N, b_R) [1, x_pop]^T + (b_R * x_pop_se)^2
        vQ = np.array([1.0, xQ_pop])
        apT_cv = float(bQ[1] + bQ[2] * xQ_pop)
        apT_cv_se = float(np.sqrt(vQ @ covQ[1:, 1:] @ vQ + (bQ[2] * xQ_pop_se)**2))

        vR = np.array([1.0, xR_pop])
        aV_cv = float(bVR[1] + bVR[2] * xR_pop)
        aV_cv_se = float(np.sqrt(vR @ covVR[1:, 1:] @ vR + (bVR[2] * xR_pop_se)**2))
        aRo_cv = float(bRo[1] + bRo[2] * xR_pop)
        aRs_cv = float(bRs[1] + bRs[2] * xR_pop)
        aRl_cv = float(bRl[1] + bRl[2] * xR_pop)

        pred_pT = a0_pr * (1.0 - 3.0 * xQ_pop)
        pred_V = 3.0 * xR_pop + aV0_pr * (1.0 - 3.0 * xR_pop)

        # Ratio bRQ/bN uncertainty via delta method
        rat = bQ[2] / bQ[1]
        g_rat = np.array([-bQ[2] / bQ[1]**2, 1.0 / bQ[1]])
        rat_se = float(np.sqrt(g_rat @ covQ[1:, 1:] @ g_rat))

        summary["models"][tag] = dict(
            label=POP_STATS[tag]["label"],
            n_ev=len(evs),
            xQ_pop=[xQ_pop, xQ_pop_se],
            xR_pop=[xR_pop, xR_pop_se],
            bN_pT=[float(bQ[1]), float(seQ[1])],
            bRQ_pT=[float(bQ[2]), float(seQ[2])],
            ratio_pT=[float(rat), rat_se],
            R2_pT=R2Q,
            resid_pT=rstdQ,
            a_pT_cv=[apT_cv, apT_cv_se],
            a_pT_pred=float(pred_pT),
            bN_V=[float(bVR[1]), float(seVR[1])],
            bR_V=[float(bVR[2]), float(seVR[2])],
            R2_V=R2VR,
            a_V_cv=[aV_cv, aV_cv_se],
            a_V_pred=float(pred_V),
            a_o_s_l_cv=[aRo_cv, aRs_cv, aRl_cv],
            mean_pT=d["mean_pT"],
            mean_S_ratio=d["mean_S_ratio"],
        )
        print(f"  {tag:10s} (n={len(evs):2d}): bN={bQ[1]:.4f}+-{seQ[1]:.4f}  bRQ/bN={rat:+.3f}+-{rat_se:.3f}  R2={R2Q:.4f} | "
              f"a_pT(CV)={apT_cv:.4f}+-{apT_cv_se:.4f} (sym={pred_pT:.4f}) | "
              f"a_V(CV)={aV_cv:.3f}+-{aV_cv_se:.3f} (sym={pred_V:.3f})")

    # Global within-model pooled regression (108 events, 5 model intercepts -> dof = 108 - 7 = 101)
    gN = np.concatenate(all_lnN)
    gRQ = np.concatenate(all_lnRQ)
    gR = np.concatenate(all_lnR)
    gpT = np.concatenate(all_lnpT)
    gV = np.concatenate(all_lnV)
    gRo = np.concatenate(all_lnRo)
    gRs = np.concatenate(all_lnRs)
    gRl = np.concatenate(all_lnRl)

    def pooled_reg(x1, x2, y, n_groups=5):
        X = np.column_stack([x1, x2])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        dof = len(y) - n_groups - 2
        cov = np.linalg.inv(X.T @ X) * np.dot(res, res) / dof
        se = np.sqrt(np.diag(cov))
        R2 = float(1.0 - np.var(res) / np.var(y))
        return b, se, cov, R2, float(np.std(res))

    gbQ, gseQ, gcovQ, gR2Q, grstdQ = pooled_reg(gN, gRQ, gpT)
    grat = gbQ[1] / gbQ[0]
    g_rat = np.array([-gbQ[1] / gbQ[0]**2, 1.0 / gbQ[0]])
    grat_se = float(np.sqrt(g_rat @ gcovQ @ g_rat))

    gbVR, gseVR, gcovVR, gR2VR, grstdVR = pooled_reg(gN, gR, gV)
    gbRl, gseRl, _, gR2Rl, _ = pooled_reg(gN, gR, gRl)
    gbRs, gseRs, _, gR2Rs, _ = pooled_reg(gN, gR, gRs)
    gbRo, gseRo, _, gR2Ro, _ = pooled_reg(gN, gR, gRo)

    summary["pooled_108"] = dict(
        n_ev=len(gN),
        pT_bN=[float(gbQ[0]), float(gseQ[0])],
        pT_bRQ=[float(gbQ[1]), float(gseQ[1])],
        pT_ratio=[float(grat), grat_se],
        pT_R2=gR2Q,
        pT_resid=grstdQ,
        V_bN=[float(gbVR[0]), float(gseVR[0])],
        V_bR=[float(gbVR[1]), float(gseVR[1])],
        V_R2=gR2VR,
        Ro_b=[float(gbRo[0]), float(gbRo[1])],
        Rs_b=[float(gbRs[0]), float(gbRs[1])],
        Rl_b=[float(gbRl[0]), float(gbRl[1])],
    )

    print(f"\n=== GLOBAL POOLED 108-EVENT 2+1D REGRESSION (5 models) ===")
    print(f"  <pT>:  bN = {gbQ[0]:.4f} +- {gseQ[0]:.4f} (pure resc: {a0_pr:.4f}), "
          f"bRQ = {gbQ[1]:+.4f} +- {gseQ[1]:.4f},  bRQ/bN = {grat:+.3f} +- {grat_se:.3f} (exact: -3.000), "
          f"R^2 = {gR2Q:.4f}, resid = {grstdQ*100:.2f}%")
    print(f"  V_HBT: bN = {gbVR[0]:.4f} +- {gseVR[0]:.4f} (pure resc: {aV0_pr:.4f}), "
          f"bR  = {gbVR[1]:+.4f} +- {gseVR[1]:.4f} (exact 3(1-aV0): {3*(1-aV0_pr):+.3f}), "
          f"R^2 = {gR2VR:.4f}")
    print(f"  R_o/s/l bN = {gbRo[0]:.3f}/{gbRs[0]:.3f}/{gbRl[0]:.3f}  "
          f"bR = {gbRo[1]:+.3f}/{gbRs[1]:+.3f}/{gbRl[1]:+.3f}")

    json.dump(summary, open(os.path.join(CALC, "fluct2d_summary.json"), "w"), indent=2)
    print("\nSaved fluct2d_summary.json")


if __name__ == "__main__":
    main()
