"""Print and cross-check the numbers quoted in the Supplemental Material from the saved checkpoints
(Tables II-IV, the theta_f slope and the below-the-knee b-scans of Sec. VI).
Run from anywhere:  python3 paper/build_tables.py [REPO_ROOT]
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)
C = json.load(open(os.path.join(ROOT, "hydro", "cscan.json")))
L = json.load(open(os.path.join(ROOT, "hydro", "lscan.json")))
V = json.load(open(os.path.join(ROOT, "letter_calc", "viscous1d_results.json")))
F = json.load(open(os.path.join(ROOT, "letter_calc", "fluct2d_summary.json")))
B = {k: json.load(open(os.path.join(ROOT, "letter_calc", k + ".json"))) for k in ("bscan2d", "bscan2d_mc")}


def fit(rows, xkey, keys):
    lx = np.log([o[xkey] for o in rows])
    return {k: float(np.polyfit(lx, np.log([o[k] for o in rows]), 1)[0]) for k in keys}


def row(name, ap, ao, as_, al, aH05=None):
    aV = 2.0 * as_ + al
    aH = ao + as_ + al
    xi = (1.0 - aV) / (2.0 * ap) if abs(ap) > 0.02 else float("nan")
    xh = (1.0 - aH) / (2.0 * ap) if abs(ap) > 0.02 else float("nan")
    extra = ""
    if aH05 is not None and abs(ap) > 0.02:
        xh5 = (1.0 - aH05) / (2.0 * ap)
        extra = f" Xi_HBT(0.5)={xh5:.2f}"
    print(
        f"{name:34s} a_pT={ap:+.3f} a_o={ao:.3f} a_s={as_:.3f} a_l={al:.3f} "
        f"a_V={aV:.3f} a_VHBT={aH:.3f} Xi_V={xi:.2f} Xi_HBT={xh:.2f}{extra}"
    )


print("=== Table II: perfect-fluid (1+1)D pure-rescaling slopes, K_T = 0.3 GeV (and 0.5 GeV where stored) ===")
for n, lab in [
    ("resc_0.150", "c_s^2=0.15 (Gauss)"),
    ("resc_0.250", "c_s^2=0.25 (Gauss)"),
    ("resc_0.333", "c_s^2=1/3 (Gauss)"),
    ("WSresc_0.250", "c_s^2=0.25 (WS)"),
    ("x-0.050_0.250", "c_s^2=0.25 (Gauss), x=-0.05"),
    ("x0.500_0.250", "c_s^2=0.25 (Gauss), x=+0.5"),
    ("dil_tau0_0.250", "c_s^2=0.25 exact dilation"),
]:
    r = sorted([o for o in C if o["name"] == n], key=lambda o: o["f"])
    s = fit(r, "f", ["meanpt", "iso_o0.3", "iso_s0.3", "iso_l0.3", "iso_o0.5", "iso_s0.5", "iso_l0.5"])
    row(lab, s["meanpt"], s["iso_o0.3"], s["iso_s0.3"], s["iso_l0.3"],
        aH05=s["iso_o0.5"] + s["iso_s0.5"] + s["iso_l0.5"])

for e, p, lab in [
    ("lattice", "ws", "lattice (WS)"),
    ("lattice", "gauss", "lattice (Gauss)"),
    ("stiff", "ws", "lattice, stiffer above 180 MeV (WS)"),
    ("softremoved", "ws", "lattice, soft region removed (WS)"),
]:
    r = sorted([o for o in L if o["e"] == e and o["prof"] == p], key=lambda o: o["f"])
    s = fit(r, "f", ["meanpt", "io", "is_", "il"])
    row(lab, s["meanpt"], s["io"], s["is_"], s["il"])

print("\n=== Central expansion rate d ln theta_f / d ln N (lattice WS, above knee) ===")
r_lat = sorted([o for o in L if o["e"] == "lattice" and o["prof"] == "ws"], key=lambda o: o["f"])
lf = np.log([o["f"] for o in r_lat])
th = np.array([(1.0 + 2.0 * o["omega"]) / o["tauf"] for o in r_lat])
sl_th = float(np.polyfit(lf, np.log(th), 1)[0])
print(f"lattice (WS): d ln theta_f / d ln N = {sl_th:+.4f}")

print("\n=== Table III: (1+1)D viscous slopes vs final pion yield ===")
for k in [
    "Ideal",
    "Shear 0.08 (+df)",
    "Shear 0.12 (+df)",
    "Shear 0.16 (+df)",
    "Bulk 0.05 (+df)",
    "Shear 0.12 + Bulk 0.05 (+df)",
    "Shear 0.16 + Bulk 0.08 (+df)",
    "Visc + Stiffened EoS",
    "Visc + Tf drift -0.05",
    "Visc Gauss lat x=0",
    "Visc Gauss lat x=-0.05",
    "Visc Gauss lat x=1/3 (t0~R)",
]:
    r = V[k]
    row(k, r["meanpt"], r["Ro0.3"], r["Rs0.3"], r["Rl0.3"], aH05=r["V0.5"])
    print(f"{'':34s} S_f/S_0={r['S_ratio_mid']:.3f}")

print("\n=== Table IV: (2+1)D event-by-event perfect-fluid hydro (trimmed check) ===")
pr, pe = F["pure_resc"], F["pure_resc_se"]
xh = (1.0 - pr["V03"]) / (2.0 * pr["meanpt"])
print(
    f"pure rescaling: a_pT={pr['meanpt']:.4f}({pe['meanpt']:.4f}) "
    f"a_VHBT={pr['V03']:.3f}({pe['V03']:.3f}) Xi_HBT={xh:.2f}"
)
for k, m in F["models"].items():
    ap, sap = m["a_pT_cv"]
    aV, saV = m["a_V_cv"]
    xi = (1.0 - aV) / (2.0 * ap)
    sxi = xi * np.hypot(saV / (1.0 - aV), sap / ap)
    print(
        f"{m['label']:14s} n={m['n_ev']:2d} x_Q={m['xQ_pop'][0]:+.4f}({m['xQ_pop'][1]:.4f}) "
        f"x_R={m['xR_pop'][0]:+.4f}({m['xR_pop'][1]:.4f}) "
        f"beta_RQ/beta_N={m['ratio_pT'][0]:+.2f}({m['ratio_pT'][1]:.2f}) "
        f"R2={m['R2_pT']:.3f} Xi_HBT={xi:.2f}({sxi:.2f})"
    )
p108 = F["pooled_108"]
print(
    f"Pooled (108): beta_N={p108['pT_bN'][0]:.4f}({p108['pT_bN'][1]:.4f}), "
    f"beta_RQ/beta_N={p108['pT_ratio'][0]:+.3f}({p108['pT_ratio'][1]:.3f}), "
    f"R2={p108['pT_R2']:.3f}; "
    f"V_HBT: beta_N^V={p108['V_bN'][0]:.3f}({p108['V_bN'][1]:.3f}), "
    f"beta_R^V={p108['V_bR'][0]:+.3f}({p108['V_bR'][1]:.3f}), R2={p108['V_R2']:.3f}"
)

print("\n=== Below-the-knee b-scans (b <= 3 fm) ===")
for k, b in B.items():
    r = [o for o in b if o["b"] <= 3.0001]
    s = fit([o["ell"] for o in r], "yield_", ["meanpt", "Ro03", "Rs03", "Rl03"])
    print(f"{k}: b_pT={s['meanpt']:+.4f}  b_VHBT={s['Ro03'] + s['Rs03'] + s['Rl03']:.3f}")
