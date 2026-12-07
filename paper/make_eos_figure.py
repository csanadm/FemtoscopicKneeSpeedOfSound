"""Fig. S1 of the Supplemental Material: speed of sound squared c_s^2(T) of the equations of state used
(HotQCD lattice, stiffened, soft region removed, constant c_s^2), from hydro/eos.py.
Run from anywhere:  python3 make_eos_figure.py [ROOT [OUTDIR]]
ROOT defaults to the parent of this script's folder, OUTDIR to figs/ next to this script."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "hydro"))
from eos import EoS, EoSModified, EoSSoftRemoved

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.2,
    "lines.linewidth": 1.4, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "mathtext.fontset": "cm",
})
BLUE, GREEN, LBLUE = "#0072B2", "#009E73", "#56B4E9"

lat, stiff, soft = EoS("lattice"), EoSModified(1.15), EoSSoftRemoved(0.07)
fig, ax = plt.subplots(figsize=(3.4, 2.45))
fig.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.97)

T = np.linspace(0.10, 0.60, 2000)
for c2, lab in [(0.15, "0.15"), (0.25, "0.25"), (1 / 3, "1/3")]:
    ax.axhline(c2, color=BLUE, lw=0.8, ls=(0, (5, 3)))
    ax.text(0.262, c2 + 0.004, r"$c_s^2=%s$" % lab, color="k", fontsize=6.5, ha="left", va="bottom")
ax.plot(T, lat.cs2_of_T(T), color=GREEN, lw=1.5, label="HotQCD lattice")
ax.plot(T, stiff.cs2_of_T(T), color=GREEN, lw=1.2, ls=(0, (1.2, 1.2)), label=r"stiffened ($\times1.15$ above 180 MeV)")
ax.plot(T, soft.cs2_of_T(T), color=LBLUE, lw=1.4, ls="-.", label=r"soft region removed ($+0.07$ below 180 MeV)")

ax.axvline(0.140, color="0.45", lw=0.7, ls=":")
ax.text(0.143, 0.095, r"$T_{\rm f}$", fontsize=7.5, color="0.25")
ax.axvline(0.180, color="0.45", lw=0.7, ls=":")
ax.text(0.183, 0.128, "180 MeV", fontsize=6.5, color="0.25")
ax.axvspan(0.478, 0.498, color="0.88", lw=0, zorder=0)
ax.text(0.488, 0.22, r"$T_0$", fontsize=7.5, color="0.25", ha="center")

ax.set_xlim(0.10, 0.60); ax.set_ylim(0.0, 0.36)
ax.xaxis.set_major_locator(MultipleLocator(0.1)); ax.yaxis.set_major_locator(MultipleLocator(0.05))
ax.set_xlabel(r"$T$ [GeV]"); ax.set_ylabel(r"$c_s^2$")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=6.3, handlelength=2.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "figS1_eos." + ext), dpi=300)
print("written", OUT)
