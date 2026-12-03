"""Figures for the 4 Dec meeting with Nalinpat: fig1 synthetic, fig2 D1 state maps (A, B-SOAP, B-oct, C1), fig3 cubic vs
needle pressure runs. Reads intervals/*.csv and series/*.npz written by run_all.py (and synthetic_test logic)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from zigzag_h0 import zigzag, measure

C8, C7, C3, C1, C6, C4 = "#184D47", "#417E77", "#C64756", "#F0BB62", "#6E9A50", "#882E39"
INK, MUTED, HAIR = "#1A1A1A", "#6B6B6B", "#C9D6D4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": HAIR, "axes.linewidth": 0.8,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})


def iv(name): return np.loadtxt(f"intervals/{name}.csv", delimiter=",", ndmin=2)
def ser(name): return np.load(f"series/{name}.npz")


def barcode(ax, I, T, minlen=3, star=None, maxbars=60):
    ln = I[:, 1] - I[:, 0]
    J = I[ln >= minlen]; J = J[np.argsort(J[:, 0])]
    if len(J) > maxbars:                       # keep the longest bars, still ordered by birth
        J = J[np.sort(np.argsort(-(J[:, 1] - J[:, 0]))[:maxbars])]
        J = J[np.argsort(J[:, 0])]
    for y, (b, d, s, _) in enumerate(J):
        long = star is not None and (d - b) >= star
        ax.plot([b, d], [y, y], color=C3 if long else C7, lw=2.2 if long else 1.2, solid_capstyle="butt")
    ax.set_xlim(0, T); ax.set_ylim(-1, max(len(J), 1)); ax.set_yticks([])
    n_short = int((ln < minlen).sum())
    return f"{len(I)} bars ({n_short} < {minlen} fr. hidden)"


def countplot(ax, s, m, T):
    ax.step(s["theta"], s["count"], where="post", color=C8, lw=1.6)
    ax.set_yscale("symlog", linthresh=1); ax.set_xlim(0, T); ax.set_ylim(0, max(s["count"].max() * 1.5, 3))
    if m["plateau"]:
        ax.axvspan(*m["plateau"], color=C1, alpha=0.25, lw=0)
        ax.text(0.97, 0.9, f"plateau ϑ = {m['plateau'][0]}–{m['plateau'][1]}\nβ₀ = {m['beta_at']}, t* = {m['tstar_at']:g} ps",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
    else:
        ax.text(0.97, 0.9, "no plateau ≥ 10 % of T\n→ no onset", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=C3, fontweight="bold")


def fig1():
    rng = np.random.default_rng(1)
    a, n1, F, t0 = 3.2, 8, 300, 100
    g = np.stack(np.meshgrid(*[np.arange(n1)] * 3, indexing="ij"), -1).reshape(-1, 3) * a
    L = np.full(3, n1 * a); d = np.linalg.norm(g - L / 2, axis=1)
    ps = [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15]; ts, nm = [], []
    keep = None
    for p in ps:
        M = rng.random((F, len(g))) < p
        for t in range(t0, F):
            M[t] |= d <= 0.6 * a + 0.05 * a * (t - t0)
        I, q = zigzag(M, np.repeat(g[None], F, 0), np.repeat(L[None], F, 0), 4.1); m = measure(I, F - 1)
        ts.append(m["tstar_at"]); nm.append(np.argmax(q["Nmax"] >= 10))
        if p == 0.05: keep = (I, m)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
    info = barcode(ax[0], keep[0], F - 1, minlen=2, star=keep[1]["theta_star"])
    ax[0].axvline(t0, color=C1, lw=1.2, ls="--"); ax[0].text(t0 + 4, ax[0].get_ylim()[1] * 0.04, "planted onset (frame 100)", color=INK, fontsize=8, va="bottom")
    ax[0].set_xlabel("frame"); ax[0].set_title("H₀ zigzag barcode, flip noise p = 0.05\n" + info, fontsize=9, loc="left", color=INK)
    ax[1].plot(ps, ts, "o-", color=C8, lw=2, ms=6, label="zigzag t*(ϑ*)")
    ax[1].plot(ps, nm, "s--", color=C3, lw=1.5, ms=6, label="first frame with N_max ≥ 10")
    ax[1].axhline(t0, color=C1, lw=1, ls=":"); ax[1].set_xlabel("flip probability p per atom per frame")
    ax[1].set_ylabel("detected onset (frame)"); ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    ax[1].set_title("onset vs noise", fontsize=9.5, loc="left", color=INK)
    fig.tight_layout(); fig.savefig("fig1_synthetic.png"); plt.close(fig)
    return dict(zip(ps, zip(ts, nm)))


def fig2():
    cases = [("D1_A_hydride", "(A) composition, cn_H ≥ 4"),
             ("D1_B_soap_raw", "(B) SOAP, d_rut < 600"),
             ("D1_B_oct2", "(B) octahedral, ≥ 2 trans"),
             ("D1_C1_25deg", "(C1) 25°, r_P 3.25 Å")]
    fig, ax = plt.subplots(3, 4, figsize=(9.4, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 0.8, 0.9]))
    T = 671
    for j, (nm, title) in enumerate(cases):
        I, s = iv(nm), ser(nm); m = measure(I, T)
        info = barcode(ax[0, j], I, T, minlen=5, star=m["theta_star"])
        ax[0, j].set_title(title + "\n" + info, fontsize=7.5, loc="left", color=INK)
        ax[1, j].plot(np.arange(T + 1), s["fP"], color=C8, lw=1.2, label="f_P")
        ax[1, j].plot(np.arange(T + 1), s["Nmax"] / 512, color=C3, lw=1.0, label="N_max / 512")
        ax[1, j].set_ylim(0, 0.6)
        countplot(ax[2, j], s, m, T)
        for a in ax[:, j]:
            a.axvspan(245, 300, color=HAIR, alpha=0.45, lw=0, zorder=0)
        ax[2, j].set_xlabel("ps  /  ϑ (frames)")
    ax[1, 0].legend(frameon=False, fontsize=7, loc="lower right"); ax[1, 0].set_ylabel("fraction", fontsize=8)
    ax[2, 0].set_ylabel("β₀^ϑ (bars ≥ ϑ)", fontsize=8)
    ax[0, 0].set_ylabel("lineages ≥ 5 frames", fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.6); fig.savefig("fig2_d1.png"); plt.close(fig)


def fig3():
    T = 1000
    runs = [("R_a-h064-P1_repeat_alpha", "cubic a-h064 1 bar: α-MgH₂"),
            ("R_a-h064-P1_laamps_alpha", "needle twin (same input): α-MgH₂"),
            ("R_a-h064-P1_repeat_cryst", "cubic: crystalline Mg")]
    e0 = np.genfromtxt("../08_pressure_tests/parts/a-h064-700K-P1.csv", delimiter=",", names=True, dtype=None, encoding=None)
    e1 = np.genfromtxt("../08_pressure_tests/parts/a-h064-700K-P1@laamps.csv", delimiter=",", names=True, dtype=None, encoding=None)
    fig, ax = plt.subplots(3, 3, figsize=(9.4, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 0.9, 0.9]))
    for j, (nm, title) in enumerate(runs):
        I, s = iv(nm), ser(nm); m = measure(I, T)
        info = barcode(ax[0, j], I, T, minlen=3, star=m["theta_star"])
        ax[0, j].set_title(title + "\n" + info, fontsize=8, loc="left", color=INK)
        ax[1, j].plot(np.arange(T + 1), s["fP"], color=C8, lw=1.1, label="f_P")
        ax[1, j].plot(np.arange(T + 1), s["Nmax"] / 512, color=C3, lw=1.0, label="N_max / 512")
        ax[1, j].set_ylim(0, 0.35)
        countplot(ax[2, j], s, m, T)
        for a in ax[:, j]:
            a.axvspan(312, 315, color=C1, alpha=0.6, lw=0, zorder=0)
        ax[2, j].set_xlabel("ps  /  ϑ (frames)")
    ax[1, 0].legend(frameon=False, fontsize=7, loc="upper left"); ax[1, 0].set_ylabel("fraction", fontsize=8)
    ax[2, 0].set_ylabel("β₀^ϑ", fontsize=8); ax[0, 0].set_ylabel("lineages ≥ 3 frames", fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.6); fig.savefig("fig3_pressure.png"); plt.close(fig)


def fig4():
    import csv
    rows = list(csv.DictReader(open("stability_c1.csv")))
    TH = sorted({int(r["theta0_deg"]) for r in rows}); R = sorted({float(r["r_P"]) for r in rows})
    G = np.full((len(TH), len(R)), np.nan)
    for r in rows:
        G[TH.index(int(r["theta0_deg"])), R.index(float(r["r_P"]))] = float(r["tstar"]) if r["tstar"] != "nan" else np.nan
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("t", ["#E3EEE9", C7, C8]); cm.set_bad("#FFFFFF")
    ax.imshow(G, cmap=cm, vmin=200, vmax=280, aspect="auto", origin="lower")
    for i in range(len(TH)):
        for j in range(len(R)):
            v = G[i, j]
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="white", lw=2))
            ax.text(j, i, "no onset" if np.isnan(v) else f"{v:g}", ha="center", va="center", fontsize=8.5,
                    color=MUTED if np.isnan(v) else ("white" if v > 240 else INK), fontweight="normal" if np.isnan(v) else "bold")
    ax.set_xticks(range(len(R)), [f"{x:g}" for x in R]); ax.set_yticks(range(len(TH)), [f"{x}°" for x in TH])
    ax.set_xlabel("r_P, complex cutoff (Å)"); ax.set_ylabel("θ₀, alignment angle")
    ax.add_patch(plt.Rectangle((-.5, 1.5), 1, 1, fill=False, ec=C3, lw=2.2, ls="--"))
    ax.text(0, 2.38, "proposal setting", fontsize=6.5, ha="center", va="top", color=C3)
    ax.spines[:].set_visible(False)
    ax.set_title("(C1) t*(ϑ*) in ps; predicted 245–270", fontsize=9.5, loc="left", color=INK)
    fig.tight_layout(); fig.savefig("fig4_c1_stability.png"); plt.close(fig)


if __name__ == "__main__":
    print(fig1()); fig2(); fig3(); fig4()
