"""Fig: same input, two paths. a-h064 1 bar (RK's repeat, stays cubic) vs laamps's copy (needle), first 1 ns,
with the other six 08 runs as grey context. Panels: box aspect, hydride-metal bonds, octahedral share of hydride Mg
(700 K alpha / gamma reference lines from ref700.csv), E_pot.
    ~/anaconda3/envs/PEM/bin/python plot_two_paths.py   # -> fig_two_paths.{png,svg}
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = Path(__file__).resolve().parent
INK, MUTED, HAIR, CTX = "#1A1A1A", "#6B6B6B", "#C9D6D4", "#BFC7C6"
CUBIC, NEEDLE = "#C64756", "#184D47"          # validated pair: CVD dE 9.6, normal dE 22.7
TMAX, W = 1000, 9


def load(name):
    R = list(csv.DictReader(open(H / "parts" / f"{name}.csv")))
    A = {k: np.array([float(r[k]) if r[k] else np.nan for r in R]) for k in R[0] if k != "run"}
    L = np.stack([A["a"], A["b"], A["c"]])
    A["asp"] = L.max(0) / L.min(0)
    A["octh"] = A["oct"] / A["hyd"]
    A["E"] = A["e_atom"] * 1000
    m = A["t_ps"] <= TMAX
    return {k: v[m] for k, v in A.items()}


def sm(y, w=W):
    k = np.ones(w) / w
    return np.convolve(np.pad(y, w // 2, mode="edge"), k, mode="valid")


def main():
    names = ["a-h064-700K-P1", "a-h064-700K-P1@laamps", "a-h064-700K-P100", "a-h064-700K-P10000",
             "d-h064-700K-P1", "d-h064-700K-P1@laamps", "d-h064-700K-P100", "d-h064-700K-P10000"]
    D = {n: load(n) for n in names}
    ref = {r["ref"]: float(r["oct"].split("±")[0]) for r in csv.DictReader(open(H / "ref700.csv"))}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": HAIR, "axes.linewidth": 0.8,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK})
    panels = [("asp", "box aspect\n(longest / shortest edge)", None),
              ("mixed", "hydride–metal bonds\nper Mg", None),
              ("octh", "octahedral share\nof hydride Mg", None),
              ("E", "E_pot (meV/atom)", None)]
    fig, axs = plt.subplots(len(panels), 1, figsize=(7.2, 8.4), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, (k, lab, _) in zip(axs, panels):
        ax.axvline(313.5, color="#F0BB62", lw=6, alpha=0.35, zorder=0)
        for n in names[2:4] + names[4:]:
            if k == "E" and "P10000" in n:
                continue                                  # different PV state; not comparable
            ax.plot(D[n]["t_ps"], sm(D[n][k]), color=CTX, lw=1, zorder=1)
        for n, c in ((names[1], NEEDLE), (names[0], CUBIC)):
            ax.plot(D[n]["t_ps"], sm(D[n][k]), color=c, lw=2, solid_capstyle="round", zorder=3)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(axis="y", color=HAIR, lw=0.6)
        ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, TMAX)
        if k == "octh":
            for nm, lbl in (("04-MgH2-alpha-333", "α-MgH₂ at 700 K"), ("06-MgH2-gamma-333", "γ-MgH₂ at 700 K")):
                ax.axhline(ref[nm], color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=2)
                ax.text(TMAX - 5, ref[nm] + 0.02, lbl, ha="right", va="bottom", fontsize=8, color=MUTED)
            ax.set_ylim(0, 1)
    # direct labels on the top panel (supplementing the legend)
    a0, a1 = D[names[0]], D[names[1]]
    axs[0].text(990, sm(a0["asp"])[-1] + 0.6, "repeat: stays cubic", ha="right", va="bottom", color=INK, fontsize=9, fontweight="bold")
    axs[0].text(990, sm(a1["asp"])[-1] - 0.8, "laamps copy: needle (10 × 13 × 127 Å)", ha="right", va="top", color=INK, fontsize=9, fontweight="bold")
    axs[2].annotate("hydride orders within 3 ps\noct/hyd 0.25 → 0.77", xy=(330, 0.76), xytext=(480, 0.40), fontsize=8.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    axs[3].annotate("−45 meV/atom vs the needle", xy=(345, -2430), xytext=(470, -2360), fontsize=8.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    axs[-1].set_xlabel("time (ps)")
    h = [plt.Line2D([], [], color=CUBIC, lw=2), plt.Line2D([], [], color=NEEDLE, lw=2), plt.Line2D([], [], color=CTX, lw=1),
         plt.Line2D([], [], color="#F0BB62", lw=6, alpha=0.5)]
    fig.legend(h, ["a-h064, 1 bar (RK repeat)", "a-h064, 1 bar (laamps, same input)",
                   "other 08 runs (100, 10⁴ bar; d-h064)", "jump at 312–315 ps"],
               loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.53, 0.955))
    fig.suptitle("Same input, two paths: only the cubic cell orders its hydride", x=0.02, ha="left",
                 fontsize=11.5, fontweight="bold", y=0.995)
    fig.text(0.02, 0.012, "512 Mg + 512 H, gen3_dis MACE, 700 K, Nosé–Hoover NPT aniso, 1 seed per setting; 9-ps moving "
             "average. E panel omits 10⁴ bar (different PV state). Source: 08_pressure_tests/parts/*.csv, ref700.csv.",
             fontsize=7.2, color=MUTED, wrap=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.08)
    for ext in ("png", "svg"):
        fig.savefig(H / f"fig_two_paths.{ext}", dpi=200, facecolor="white")
    print("wrote", H / "fig_two_paths.png")


if __name__ == "__main__":
    main()
