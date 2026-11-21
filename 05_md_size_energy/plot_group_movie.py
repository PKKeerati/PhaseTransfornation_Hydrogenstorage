#!/usr/bin/env python3
"""MP4 of all six H/Mg loadings of one cell size side by side: separation and crystallisation vs time.

Usage:  python plot_group_movie.py SIZE [--colour class|soap] [--window 9] [--xtal 0.2] [--fps 24] [--stride 1]
                                   [--dpi 110]
  SIZE  2 (512 Mg) or 3 (1728 Mg)
Reads traj/<run>.extxyz, classes/<run>.cls.npz (compute_group_classes.py) and results/<run>.mace.npz.

Mg classes (cn = H within 2.6 A, centred moving average over --window frames):
  hydride      cn >= 5
  interface    2 <= cn < 5
  metal, xtal  cn < 2 and CNA hcp/fcc in >= --xtal of the window (a crystalline Mg is recognised in only
               ~40 % of frames at 650 K with a fixed cutoff, a liquid one in ~0 %)
  metal, disordered  cn < 2 otherwise
Frame layout: (top) 2 x 3 atom views along z, full depth, one per loading; a run that has ended keeps its last
frame; (bottom) E/atom - first 10 ps, crystalline fraction of metal Mg, hydride fraction of Mg, with a cursor.
--colour soap: Mg coloured instead by the 01 SOAP diff score (d_hcp - d_rut)/(d_hcp + d_rut) from the extxyz,
  same --window average (-1 hcp-like, +1 rutile-like); the middle curve becomes the SOAP hcp-like fraction (score < 0).
Writes group_<512|1728>Mg.mp4 (or group_<512|1728>Mg_soap.mp4) next to this script.
Needs: numpy, matplotlib, imageio-ffmpeg -> conda env PEM.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "01_structure_phase_transition"))
sys.dont_write_bytecode = True     # keep 01 free of __pycache__
from plot_phase_movie import read_extxyz, moving_average, COL  # noqa: E402

CLASSES = ["hydride", "interface", "xtal", "disordered"]
CCOL = {"hydride": COL["rutile"], "interface": COL["other"], "xtal": COL["hcp"], "disordered": "#A6C8E8"}
LABEL = {"hydride": "Mg, hydride (≥ 5 H)", "interface": "Mg, interface (2–4 H)",
         "xtal": "Mg, metal crystalline (CNA hcp/fcc)", "disordered": "Mg, metal disordered"}
SOAP_CMAP = LinearSegmentedColormap.from_list("soap", [COL["hcp"], "#DDDDDD", COL["rutile"]])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("size", type=int, choices=(2, 3))
    p.add_argument("--colour", choices=("class", "soap"), default="class")
    p.add_argument("--window", type=int, default=9)
    p.add_argument("--xtal", type=float, default=0.2)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--dpi", type=int, default=110)
    return p.parse_args()


def load(size, a):
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, "traj", f"soap.{size}.md.*.diff.extxyz"))):
        stem = os.path.basename(f).replace(".extxyz", "")
        species, pos, dist, cells, ts = read_extxyz(f)
        c = np.load(os.path.join(HERE, "classes", f"{stem}.cls.npz"))
        e = np.load(os.path.join(HERE, "results", f"{stem}.mace.npz"))
        assert np.array_equal(c["timestep"], ts) and np.array_equal(e["timestep"], ts), stem
        mg = species == "Mg"
        L = np.einsum("fii->fi", cells)
        cn = moving_average(c["cn"].astype(float), a.window)
        xt = moving_average(np.isin(c["cna"], (1, 2)).astype(float), a.window)
        cls = np.where(cn >= 5, 0, np.where(cn >= 2, 1, np.where(xt >= a.xtal, 2, 3)))
        metal = c["cn"] < 2
        d = dist[:, mg]
        score = (d[..., 0] - d[..., 1]) / (d[..., 0] + d[..., 1])
        epa = 1e3 * e["energy"] / len(species)
        runs.append(dict(
            x=(~mg).sum() / mg.sum(), tag=re.search(r"md\.(\d+)", stem).group(1), species=species, mg=mg,
            pos=pos - L[:, None] * np.floor(pos / L[:, None]), L=L, t=ts / 1e3, cls=cls,
            e=epa - epa[:10].mean(),
            xfrac=np.where(metal.sum(1) > 0, (np.isin(c["cna"], (1, 2)) & metal).sum(1) / np.maximum(metal.sum(1), 1), np.nan),
            hfrac=(c["cn"] >= 5).mean(1), soap=moving_average(score, a.window), sfrac=(score < 0).mean(1)))
        print(f"{stem}: {len(ts)} frames, end: " + "  ".join(f"{k} {(cls[-1] == i).mean():.2f}" for i, k in enumerate(CLASSES)))
    return runs


def main():
    a = parse_args()
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        print("imageio-ffmpeg not found; relying on ffmpeg in PATH")
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    runs = load(a.size, a)
    nMg = int(runs[0]["mg"].sum())
    tmax = max(r["t"][-1] for r in runs)
    T = np.arange(0, tmax + 1e-9, 1.0)[::a.stride]                         # movie clock, 1 ps per frame
    lcol = plt.get_cmap("viridis")(np.linspace(0, 0.95, len(runs)))

    fig = plt.figure(figsize=(14, 10.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[2.1, 2.1, 1.25], hspace=0.42, wspace=0.28)
    axv = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(len(runs))]
    axE, axX, axH = (fig.add_subplot(gs[2, i]) for i in range(3))
    sc, boxes, ttl = [], [], []
    for ax, r in zip(axv, runs):
        ax.set_xlim(-1.5, r["L"][:, 0].max() + 1.5); ax.set_ylim(-1.5, r["L"][:, 1].max() + 1.5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8.5)
        ttl.append(ax.set_title("", fontsize=10, loc="left"))
        boxes.append(ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1.0, ec="#000000")))
        sc.append(ax.scatter([], [], edgecolors="#333333", linewidths=0.2))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.85 if a.colour == "soap" else 0.87, bottom=0.06)
    fig.canvas.draw()
    for ax, r in zip(axv, runs):                                            # marker size in points^2 from Å radii
        bb = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        r["size"] = (2 * np.where(r["mg"], 0.65, 0.22) * bb.width * 72 / np.diff(ax.get_xlim())[0]) ** 2
    for r, c in zip(runs, lcol):
        axE.plot(r["t"], moving_average(r["e"][:, None], 5)[:, 0], color=c, lw=1.2, label=f"{r['x']:.2f}")
        if a.colour == "soap":
            axX.plot(r["t"], r["sfrac"], color=c, lw=1.2)
        else:
            axX.plot(r["t"], moving_average(r["xfrac"][:, None], 5)[:, 0], color=c, lw=1.2)
        axH.plot(r["t"], r["hfrac"], color=c, lw=1.2)
    axE.set_ylabel("E/atom − first 10 ps (meV)")
    if a.colour == "soap":
        axX.set_ylabel("SOAP hcp-like Mg\n(score < 0)"); axX.set_ylim(0, 1.02)
    else:
        axX.set_ylabel("metal Mg that is crystalline\n(CNA hcp/fcc, per frame)"); axX.set_ylim(0, 0.6)
    axH.set_ylabel("Mg in hydride (≥ 5 H)"); axH.set_ylim(0, 1)
    axE.legend(title="H/Mg", frameon=False, fontsize=8, title_fontsize=8, ncol=2)
    for ax in (axE, axX, axH):
        ax.set_xlim(0, tmax); ax.set_xlabel("time (ps)")
    curs = [ax.axvline(0, color="#000000", lw=1) for ax in (axE, axX, axH)]
    hH = Line2D([], [], marker="o", ls="", ms=4, mfc=COL["H"], mec="#333333", label="H")
    if a.colour == "soap":
        cax = fig.add_axes([0.06, 0.905, 0.26, 0.011])
        cb = fig.colorbar(ScalarMappable(Normalize(-1, 1), SOAP_CMAP), cax=cax, orientation="horizontal")
        cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(["−1 hcp-like", "0", "+1 rutile-like"]); cb.ax.tick_params(labelsize=8.5)
        cax.set_title("Mg: SOAP diff score (d$_{hcp}$ − d$_{rut}$)/(d$_{hcp}$ + d$_{rut}$)", fontsize=9, loc="left", pad=3)
        fig.legend(handles=[hH], frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.36, 0.93))
        sub = (f"MACE A3 gen-4 energy; Mg coloured by the 01 SOAP score (r$_{{cut}}$ 5 Å, n 8, l 6; unnormalised), "
               f"{a.window}-frame average; view along z, full depth; ended runs hold their last frame")
    else:
        handles = [Line2D([], [], marker="o", ls="", ms=8, mfc=CCOL[c], mec="#333333", label=LABEL[c]) for c in CLASSES]
        fig.legend(handles=handles + [hH], frameon=False, fontsize=9.5, ncol=5, loc="upper left", bbox_to_anchor=(0.04, 0.962))
        sub = ("MACE A3 gen-4 energy; Mg classes from Mg–H coordination (2.6 Å) and CNA of the Mg "
               f"sublattice (3.9 Å), {a.window}-frame average; view along z, full depth; ended runs hold their last frame")
    head = fig.text(0.04, 0.995, "", fontsize=13, va="top")
    fig.text(0.04, 0.972, sub, fontsize=8.5, va="top", color="#555555")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.85 if a.colour == "soap" else 0.87, bottom=0.06)

    out = os.path.join(HERE, f"group_{nMg}Mg{'_soap' if a.colour == 'soap' else ''}.mp4")
    writer = FFMpegWriter(fps=a.fps, bitrate=8000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    tmp = out.replace(".mp4", ".part.mp4")                                # unplayable until the encoder closes
    with writer.saving(fig, tmp, dpi=a.dpi):
        for j, tt in enumerate(T):
            for i, r in enumerate(runs):
                k = min(np.searchsorted(r["t"], tt), len(r["t"]) - 1)
                p = r["pos"][k]
                o = np.argsort(p[:, 2])                                   # painter's order back-to-front
                col = np.empty(len(p), object)
                if a.colour == "soap":
                    col = np.zeros((len(p), 4))
                    col[r["mg"]] = SOAP_CMAP((r["soap"][k] + 1) / 2)
                    col[~r["mg"]] = matplotlib.colors.to_rgba(COL["H"])
                    col = col[o]
                else:
                    col[r["mg"]] = [CCOL[CLASSES[c]] for c in r["cls"][k]]
                    col[~r["mg"]] = COL["H"]
                    col = col[o].tolist()
                sc[i].set_offsets(p[o, :2]); sc[i].set_facecolors(col); sc[i].set_sizes(r["size"][o])
                boxes[i].set_width(r["L"][k, 0]); boxes[i].set_height(r["L"][k, 1])
                f = [(r["cls"][k] == c).mean() for c in range(4)]
                end = "  (ended)" if tt > r["t"][-1] else ""
                if a.colour == "soap":
                    ttl[i].set_text(f"H/Mg {r['x']:.2f}{end}\nSOAP hcp-like {r['sfrac'][k]:.2f} · ⟨score⟩ "
                                    f"{r['soap'][k].mean():+.2f} · hyd {f[0]:.2f}")
                else:
                    ttl[i].set_text(f"H/Mg {r['x']:.2f}{end}\nhyd {f[0]:.2f} · int {f[1]:.2f} · xtal {f[2]:.2f} · dis {f[3]:.2f}")
            for cu in curs:
                cu.set_xdata([tt, tt])
            head.set_text(f"{nMg} Mg, 650 K, plain MD  ·  t = {tt:6.0f} ps")
            writer.grab_frame()
            if j % 100 == 0:
                print(f"  t {tt:.0f}/{tmax:.0f} ps", flush=True)
    plt.close(fig)
    os.replace(tmp, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
