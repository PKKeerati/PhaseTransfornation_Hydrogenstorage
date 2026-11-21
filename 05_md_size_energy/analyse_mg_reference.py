#!/usr/bin/env python3
"""Why does the size-2 near-pure-Mg run (H/Mg 0.016) drop 45 meV/atom while size 3 does not?

Usage:  python analyse_mg_reference.py [--rc 3.9] [--stride 5]
Reads traj/soap.{2,3}.md.001.diff.extxyz and results/soap.{2,3}.md.001.diff.mace.npz (this folder).

Per analysed frame (every frame of the first 200 ps, then every --stride):
  cell        a, b, c (A) and volume per Mg (A^3)
  CNA         common-neighbour analysis of Mg, fixed cutoff --rc (between the 1st and 2nd hcp shell, 3.2 / 4.5 A):
              fcc = 12 x (421); hcp = 6 x (421) + 6 x (422); bcc = 8 x (666) + 6 x (444); else other
  H           shortest H-H distance (H2 bond 0.74 A) and mean number of Mg within 2.6 A of each H
  RDF         Mg-Mg g(r), averaged over the first and last 20 analysed frames
Writes mg_reference.png and mg_reference.csv next to this script.
Needs: numpy, scipy, matplotlib, ase -> conda env PEM.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np
from ase.io import iread
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "01_structure_phase_transition"))
sys.dont_write_bytecode = True     # keep 01 free of __pycache__
from plot_phase_movie import moving_average, COL  # noqa: E402

KINDS = ["hcp", "fcc", "bcc", "other"]
KCOL = {"hcp": COL["hcp"], "fcc": "#228833", "bcc": "#AA3377", "other": COL["other"]}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rc", type=float, default=3.9)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--window", type=int, default=9)
    return p.parse_args()


def cna(pos, L, rc):
    """Conventional CNA in an orthorhombic periodic box -> list of structure labels."""
    pos = np.mod(pos, L)
    nb = [set(x) - {i} for i, x in enumerate(cKDTree(pos, boxsize=L).query_ball_point(pos, rc))]
    out = []
    for i, ni in enumerate(nb):
        sig = Counter()
        for j in ni:
            com = ni & nb[j]
            cl = list(com)
            bonds = [(p, q) for a, p in enumerate(cl) for q in cl[a + 1:] if q in nb[p]]
            # longest chain = bonds in the largest bond-connected cluster
            parent = {b: b for b in range(len(bonds))}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for a in range(len(bonds)):
                for b in range(a + 1, len(bonds)):
                    if set(bonds[a]) & set(bonds[b]):
                        parent[find(a)] = find(b)
            lc = max(Counter(find(b) for b in range(len(bonds))).values()) if bonds else 0
            sig[(len(com), len(bonds), lc)] += 1
        n = len(ni)
        if n == 12 and sig[(4, 2, 1)] == 12:
            out.append("fcc")
        elif n == 12 and sig[(4, 2, 1)] == 6 and sig[(4, 2, 2)] == 6:
            out.append("hcp")
        elif n == 14 and sig[(6, 6, 6)] == 8 and sig[(4, 4, 4)] == 6:
            out.append("bcc")
        else:
            out.append("other")
    return out


def rdf(pos, L, rmax=8.0, nbin=160):
    pos = np.mod(pos, L)
    d = cKDTree(pos, boxsize=L).sparse_distance_matrix(cKDTree(pos, boxsize=L), rmax, output_type="ndarray")["v"]
    d = d[d > 1e-6]
    h, e = np.histogram(d, bins=nbin, range=(0, rmax))
    r = 0.5 * (e[1:] + e[:-1])
    n = len(pos)
    return r, h / (n * n / np.prod(L) * 4 * np.pi * r ** 2 * (e[1] - e[0]))


def analyse(size, a):
    xyz = os.path.join(HERE, "traj", f"soap.{size}.md.001.diff.extxyz")
    res = np.load(os.path.join(HERE, "results", f"soap.{size}.md.001.diff.mace.npz"))
    n = len(res["species"])
    rows, gs = [], []
    for k, at in enumerate(iread(xyz, index=":", format="extxyz")):
        if not (k < 200 or k % a.stride == 0):
            continue
        L = np.diag(at.cell.array)
        sp = np.array(at.get_chemical_symbols())
        mg, hy = at.positions[sp == "Mg"], at.positions[sp == "H"]
        lab = Counter(cna(mg, L, a.rc))
        th = cKDTree(np.mod(hy, L), boxsize=L)
        dhh = th.query(np.mod(hy, L), k=2)[0][:, 1].min()
        hmg = np.mean([len(x) for x in cKDTree(np.mod(mg, L), boxsize=L).query_ball_point(np.mod(hy, L), 2.6)])
        rows.append(dict(t=res["timestep"][k] / 1e3, e=1e3 * res["energy"][k] / n, a=L[0], b=L[1], c=L[2],
                         v=np.prod(L) / len(mg), dhh=dhh, hmg=hmg, **{x: lab[x] / len(mg) for x in KINDS}))
        gs.append(rdf(mg, L))
        if k % 100 == 0:
            print(f"size {size} frame {k}: " + " ".join(f"{x} {lab[x] / len(mg):.2f}" for x in KINDS), flush=True)
    r = gs[0][0]
    g = np.array([x[1] for x in gs])
    return rows, r, g[:20].mean(0), g[-20:].mean(0)


def main():
    a = parse_args()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    data = {s: analyse(s, a) for s in (2, 3)}
    with open(os.path.join(HERE, "mg_reference.csv"), "w", newline="") as f:
        keys = ["size", "t", "e", "a", "b", "c", "v", "dhh", "hmg"] + KINDS
        wr = csv.writer(f)
        wr.writerow(keys)
        for s, (rows, *_) in data.items():
            for x in rows:
                wr.writerow([s] + [f"{x[k]:.4f}" for k in keys[1:]])
    for s, (rows, *_) in data.items():
        first, last = rows[:10], rows[-max(10, len(rows) // 5):]
        print(f"size {s}: " + "  ".join(f"{k} {np.mean([x[k] for x in first]):.3f}->{np.mean([x[k] for x in last]):.3f}"
                                        for k in ["e", "a", "b", "c", "v", "dhh", "hmg"] + KINDS))

    fig, axs = plt.subplots(5, 2, figsize=(11, 13), sharex="col")
    for j, (s, (rows, r, g0, g1)) in enumerate(data.items()):
        t = np.array([x["t"] for x in rows])
        sl = lambda k: moving_average(np.array([x[k] for x in rows])[:, None], a.window)[:, 0]  # noqa: E731
        e = np.array([x["e"] for x in rows])
        axs[0, j].plot(t, e - e[:10].mean(), color="#888888", lw=0.4, alpha=0.5)
        axs[0, j].plot(t, sl("e") - e[:10].mean(), color="#222222", lw=1.6)
        axs[0, j].set_title(f"size {s}: {'512' if s == 2 else '1728'} Mg, H/Mg 0.016", loc="left", fontsize=11)
        for k, c in (("a", "#4477AA"), ("b", "#228833"), ("c", "#AA3377")):
            axs[1, j].plot(t, sl(k), color=c, lw=1.4, label=k)
        axs[2, j].plot(t, sl("v"), color="#222222", lw=1.4)
        for k in KINDS:
            axs[3, j].plot(t, sl(k), color=KCOL[k], lw=1.6, label=k)
        axs[3, j].set_ylim(0, 1)
        axs[4, j].plot(t, sl("dhh"), color=COL["H"], lw=1.6, label="shortest H–H (Å)")
        axs[4, j].plot(t, sl("hmg"), color=COL["rutile"], lw=1.6, label="Mg per H (< 2.6 Å)")
        axs[4, j].axhline(0.74, color=COL["H"], lw=0.8, ls=":")
        axs[4, j].set_xlabel("time (ps)")
    for ax, lab in zip(axs[:, 0], ["E/atom − first 10 ps\n(meV)", "box length (Å)", "volume per Mg (Å$^3$)",
                                   "CNA fraction of Mg", "H environment"]):
        ax.set_ylabel(lab)
    axs[1, 1].legend(frameon=False, fontsize=9, ncol=3); axs[3, 1].legend(frameon=False, fontsize=9, ncol=4)
    axs[4, 1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mg_reference.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for s, ls in ((2, "-"), (3, "--")):
        _, r, g0, g1 = data[s]
        ax.plot(r, g0, color="#888888", ls=ls, lw=1.3, label=f"size {s}, start")
        ax.plot(r, g1, color="#222222", ls=ls, lw=1.3, label=f"size {s}, end")
    ax.set_xlabel("r (Å)"); ax.set_ylabel("g$_{Mg–Mg}$(r)"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mg_reference_rdf.png"), dpi=200); plt.close(fig)
    print("wrote mg_reference.png mg_reference_rdf.png mg_reference.csv")


if __name__ == "__main__":
    main()
