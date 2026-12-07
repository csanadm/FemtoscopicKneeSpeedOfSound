"""Figures of the Letter.

Fig. 1  The (2 a_<pT>, 1 - a_V) plane for (a) V = R_side^2 R_long and
        (b) V_HBT = R_out R_side R_long (thermal pions, K_T = 0.3 GeV):
        x moves a point along a ray through the pure-dilation point at the origin;
        the EoS and dissipation set the ray's slope, Xi_V = (1 - a_V)/(2 a_<pT>).
        Late-stage limit in (a): Xi_V = 1 (the diagonal).
Fig. 2  Illustrative femtoscopic knee from Eqs. (12)-(13), with b_VHBT = 1 below
        the knee and a_VHBT = 1 - 2 Xi_HBT a_<pT> above it, combining the CMS
        charged-hadron slope a_<pT> = 0.241 (Rep. Prog. Phys. 87, 077801 (2024))
        with the thermal-pion hydrodynamic band Xi_HBT in [0.7, 0.9] at K_T = 0.3 GeV.

Both figures are single-column and wider than tall (panels side by side),
which keeps their APS length equivalent, 150/aspect + 20 words, small.

Run from anywhere:  python3 paper/make_figures.py [REPO_ROOT]   (writes paper/figs/)
"""
import os
import sys
import json
import numpy as np
from scipy.special import erfc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.2,
    "lines.linewidth": 1.4,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "mathtext.fontset": "cm",
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)
CALC = os.path.join(ROOT, "letter_calc")
HYDRO = os.path.join(ROOT, "hydro")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "0.45"

# CMS knee parameters (Rep. Prog. Phys. 87, 077801 (2024))
NK = 1.11
SIG = 0.0272
A_PT_CMS = 0.241


def nbar_cond(N, Nk=NK, sig=SIG):
    """Conditional mean geometric multiplicity <Nbar | N^norm> of Eq. (12)."""
    z = (N - Nk) / (np.sqrt(2.0) * sig)
    return N - sig * np.sqrt(2.0 / np.pi) * np.exp(-z * z) / erfc(z)


def make_fig1():
    C = json.load(open(os.path.join(HYDRO, "cscan.json")))
    L = json.load(open(os.path.join(HYDRO, "lscan.json")))
    V = json.load(open(os.path.join(CALC, "viscous1d_results.json")))

    def slc(name):
        r = sorted([o for o in C if o["name"] == name], key=lambda o: o["f"])
        lf = np.log([o["f"] for o in r])
        s = lambda k: float(np.polyfit(lf, np.log([o[k] for o in r]), 1)[0])
        return (
            s("meanpt"),
            2.0 * s("iso_s0.3") + s("iso_l0.3"),
            s("iso_o0.3") + s("iso_s0.3") + s("iso_l0.3"),
        )

    def sll(e, prof):
        r = sorted([o for o in L if o["e"] == e and o["prof"] == prof], key=lambda o: o["f"])
        lf = np.log([o["f"] for o in r])
        s = lambda k: float(np.polyfit(lf, np.log([o[k] for o in r]), 1)[0])
        return s("meanpt"), 2.0 * s("is_") + s("il"), s("io") + s("is_") + s("il")

    vb = V["Shear 0.12 + Bulk 0.05 (+df)"]
    pts = [
        (slc("resc_0.150"), "o", BLUE, r"$c_s^2=0.15,\ 0.25,\ 1/3$"),
        (slc("resc_0.250"), "o", BLUE, None),
        (slc("resc_0.333"), "o", BLUE, None),
        (sll("lattice", "ws"), "D", GREEN, "lattice EoS"),
        (sll("stiff", "ws"), "v", GREEN, "lattice, stiffer above 180 MeV"),
        (sll("softremoved", "ws"), "^", "#56B4E9", "lattice, soft region removed"),
        ((vb["meanpt"], vb["V2s0.3"], vb["V0.3"]), "*", ORANGE, "lattice, viscous"),
    ]
    x_neg = slc("x-0.050_0.250")
    x_pos = slc("x0.500_0.250")

    # Two panels side by side with a shared y axis; the legend sits in a strip
    # above them, so the figure is wider than tall.
    fig, axs = plt.subplots(
        1, 2, figsize=(3.4, 2.62), sharey=True, gridspec_kw=dict(wspace=0.07)
    )
    xa = np.linspace(-0.40, 0.80, 60)
    titles = (
        r"$V=R_{\rm side}^2R_{\rm long}$",
        r"$V_{\rm HBT}=R_{\rm out}R_{\rm side}R_{\rm long}$",
    )
    for j, ax in enumerate(axs):
        idx = 1 + j
        if j == 0:
            ax.plot(
                xa, xa, color="0.2", lw=1.1,
                label=r"late-stage limit, $\Xi_V=1$",
            )
        for p, m, c, lab in pts:
            ap, av = 2.0 * p[0], 1.0 - p[idx]
            k = av / ap
            ax.plot(xa, k * xa, color=c, lw=0.6, ls="--", alpha=0.8)
            ax.scatter(
                [ap], [av], marker=m, s=46 if m == "*" else 17, color=c, zorder=5,
                label=lab if j == 0 else None,
            )
        # Open circles for x = -0.05 and x = +0.5
        for p in (x_neg, x_pos):
            ax.scatter(
                [2.0 * p[0]], [1.0 - p[idx]], marker="o", s=19, facecolors="white",
                edgecolors=BLUE, lw=1.0, zorder=6,
            )
        lab_kw = dict(textcoords="data", fontsize=6.3, color=BLUE,
                      arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.55,
                                      shrinkA=1, shrinkB=2.5))
        ax.annotate(r"$x=+0.5$", (2.0 * x_pos[0], 1.0 - x_pos[idx]),
                    xytext=(-0.26, 0.10), ha="left", va="bottom", **lab_kw)
        ax.annotate(r"$x=-0.05$", (2.0 * x_neg[0], 1.0 - x_neg[idx]),
                    xytext=(0.30, 0.62), ha="right", va="center", **lab_kw)
        ax.scatter([0.0], [0.0], marker="s", s=20, color="k", zorder=7)
        ax.annotate(
            "pure dilation", (0.0, 0.0), xytext=(4, -9),
            textcoords="offset points", fontsize=6.4,
        )
        ax.set_xlim(-0.30, 0.72)
        ax.set_ylim(-0.30, 0.72)
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.tick_params(axis="x", labelsize=7.2)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.set_title(titles[j], fontsize=7.6, pad=3)
        ax.text(0.05, 0.94, ("(a)", "(b)")[j], transform=ax.transAxes,
                ha="left", va="top", fontweight="bold")

    axs[0].set_ylabel(r"$1-a_V$")
    left, right, bottom, top = 0.145, 0.975, 0.135, 0.765
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fig.text(
        0.5 * (left + right), 0.015,
        r"$2a_{\langle p_T\rangle}$",
        ha="center", va="bottom", fontsize=9,
    )
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="upper center", bbox_to_anchor=(0.5 * (left + right), 1.0),
        ncol=2, frameon=False, fontsize=6.3, handletextpad=0.3,
        labelspacing=0.25, columnspacing=1.0, handlelength=1.6,
    )
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_rays.{ext}"), dpi=250)
    plt.close(fig)


def make_fig2():
    """Illustrative femtoscopic knee from Eqs. (12)-(13) for Xi_HBT in [0.7, 0.9]."""
    xi_lo, xi_mid, xi_hi = 0.70, 0.80, 0.90
    a_hi = 1.0 - 2.0 * xi_lo * A_PT_CMS   # 0.663
    a_mid = 1.0 - 2.0 * xi_mid * A_PT_CMS # 0.614
    a_lo = 1.0 - 2.0 * xi_hi * A_PT_CMS   # 0.566

    Ng = np.linspace(0.84, 1.24, 401)
    nb = nbar_cond(Ng)

    def v_curve(a_above, b_below=1.0):
        v = (nb ** b_below) * ((Ng / nb) ** a_above)
        v1 = (nbar_cond(1.0) ** b_below) * ((1.0 / nbar_cond(1.0)) ** a_above)
        return v / v1

    V_lo = v_curve(a_lo)
    V_mid = v_curve(a_mid)
    V_hi = v_curve(a_hi)
    V_lin = v_curve(1.0)

    lslope = lambda V: np.gradient(np.log(V), np.log(Ng))

    # Two panels side by side; panel (b) carries its y axis on the right.
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(3.4, 2.2), gridspec_kw=dict(wspace=0.07)
    )
    ax1.fill_between(Ng, V_lo, V_hi, color=BLUE, alpha=0.30, lw=0)
    ax1.plot(Ng, V_mid, color=BLUE, lw=1.4, label=r"$\Xi_{\rm HBT}\in[0.7,0.9]$")
    ax1.plot(Ng, V_lin, color=PINK, lw=1.4, ls=":", label=r"$V_{\rm HBT}\propto N$")
    ax1.set_ylabel(r"$V_{\rm HBT}^{\rm norm}$", labelpad=2)
    ax1.set_ylim(0.84, 1.30)
    ax1.yaxis.set_major_locator(MultipleLocator(0.1))
    ax1.legend(frameon=False, loc="upper left", fontsize=6.3, handlelength=1.6,
               handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3)
    ax1.text(0.95, 0.05, "(a)", transform=ax1.transAxes, ha="right",
             fontweight="bold")

    ax2.fill_between(Ng, lslope(V_lo), lslope(V_hi), color=BLUE, alpha=0.30, lw=0)
    ax2.plot(Ng, lslope(V_mid), color=BLUE, lw=1.4)
    ax2.plot(Ng, lslope(V_lin), color=PINK, lw=1.4, ls=":")
    ax2.yaxis.set_label_position("right")
    ax2.tick_params(axis="y", labelleft=False, labelright=True)
    ax2.set_ylabel(r"$\mathrm{d}\ln V_{\rm HBT}/\mathrm{d}\ln N$", labelpad=3)
    ax2.set_ylim(0.50, 1.12)
    ax2.yaxis.set_major_locator(MultipleLocator(0.1))
    ax2.text(0.06, 0.05, "(b)", transform=ax2.transAxes, fontweight="bold")

    # In (a) the knee line stops below the legend.
    ax1.axvline(NK, ymax=0.78, color=GREY, ls="--", lw=0.8)
    ax2.axvline(NK, color=GREY, ls="--", lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlim(0.84, 1.24)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.set_xlabel(r"$N^{\rm norm}$", labelpad=2)
    ax1.text(NK - 0.007, 0.865, r"$\overline{N}_{\rm knee}$", color=GREY,
             fontsize=7.5, ha="right")
    fig.subplots_adjust(left=0.145, right=0.86, top=0.975, bottom=0.165)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig2_knee.{ext}"), dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("figures written to", OUT)
