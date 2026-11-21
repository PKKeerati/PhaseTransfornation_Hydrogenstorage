#!/usr/bin/env python3
"""Energy drop vs time and mixing energy vs H/Mg for the 12 plain-MD runs (MACE A3 gen-4 energies).

Usage:  python analyse_energy.py [RESULTS_DIR] [--window 20] [--late 0.3]
  RESULTS_DIR  default: results/ next to this script (the <run>.mace.npz from mace_energy_eval.py)

Per run:
  drop        <E/atom> of the first 10 frames (10 ps) minus <E/atom> of the last --late fraction
  hcp-like    fraction of Mg with SOAP diff score < 0 (01 column phase_id)
  e(x)        <E> / N_Mg over the last --late fraction, error = std of 5 block means / sqrt(5)
Mixing energy per Mg, with the H/Mg = 0.016 and 2.0 runs of the same size as end members:
  dE_mix(x) = e(x) - [e(x0) + (x - x0) / (x1 - x0) * (e(x1) - e(x0))]
The thermal potential energy (~3/2 kT per atom) is linear in x, so it cancels in dE_mix.
Writes energy_vs_time.png, mixing_energy.png and energy_summary.csv next to RESULTS_DIR.
Needs: numpy, matplotlib -> conda env PEM.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "01_structure_phase_transition"))
sys.dont_write_bytecode = True     # keep 01 free of __pycache__
from plot_phase_movie import moving_average, COL  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("results", nargs="?", default=os.path.join(HERE, "results"))
    p.add_argument("--window", type=int, default=20, help="moving average for the plotted curves (frames = ps)")
    p.add_argument("--late", type=float, default=0.3, help="fraction of the run used as the end state")
    return p.parse_args()


def load(results):
    runs = []
    for f in sorted(glob.glob(os.path.join(results, "soap.*.md.*.diff.mace.npz"))):
        size, load_ = re.search(r"soap\.(\d)\.md\.(\d+)\.", os.path.basename(f)).groups()
        r = np.load(f)
        mg = r["species"] == "Mg"
        nMg, nH = int(mg.sum()), int((~mg).sum())
        runs.append(dict(size=int(size), tag=load_, x=nH / nMg, nMg=nMg, n=len(mg), t=r["timestep"] / 1e3,
                         e=r["energy"], hcp=(r["phase_id"][:, mg] < 0).mean(1)))
    return runs


def block_err(y, nb=5):
    b = np.array([c.mean() for c in np.array_split(y, nb)])
    return b.std(ddof=1) / np.sqrt(nb)


def main():
    a = parse_args()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    runs = load(a.results)
    if not runs:
        sys.exit(f"no .mace.npz in {a.results}")
    for r in runs:
        late = slice(int((1 - a.late) * len(r["e"])), None)
        epa = r["e"] / r["n"]
        r["drop"] = 1e3 * (epa[:10].mean() - epa[late].mean())                       # meV/atom, > 0 = energy fell
        r["e_mg"], r["e_mg_err"] = r["e"][late].mean() / r["nMg"], block_err(r["e"][late] / r["nMg"])
        r["hcp_end"] = r["hcp"][late].mean()
        # drift over the end window: slope of E/atom, meV/atom per 100 ps
        tl = r["t"][late]
        r["drift"] = 1e3 * 100 * np.polyfit(tl, epa[late], 1)[0] if len(tl) > 2 else np.nan

    for s in (2, 3):
        rs = sorted([r for r in runs if r["size"] == s], key=lambda r: r["x"])
        if len(rs) < 3:
            continue
        e0, e1 = rs[0], rs[-1]
        for r in rs:
            lin = e0["e_mg"] + (r["x"] - e0["x"]) / (e1["x"] - e0["x"]) * (e1["e_mg"] - e0["e_mg"])
            r["dE_mix"] = 1e3 * (r["e_mg"] - lin)                                        # meV/Mg
            r["dE_mix_err"] = 1e3 * r["e_mg_err"]

    out = os.path.dirname(os.path.abspath(a.results))
    keys = ["size", "tag", "x", "nMg", "n", "frames", "t_end_ps", "drop", "drift", "hcp_end", "e_mg", "e_mg_err",
            "dE_mix", "dE_mix_err"]
    with open(os.path.join(out, "energy_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        print(f"{'run':10s} {'H/Mg':>5s} {'ps':>5s} {'drop meV/at':>11s} {'drift/100ps':>11s} {'hcp-like':>8s} "
              f"{'e/Mg eV':>10s} {'dEmix meV/Mg':>13s}")
        for r in runs:
            r["frames"], r["t_end_ps"] = len(r["e"]), r["t"][-1]
            wr.writerow([r.get(k, "") if not isinstance(r.get(k), float) else f"{r[k]:.5f}" for k in keys])
            print(f"{r['size']}.md.{r['tag']}  {r['x']:5.3f} {r['t'][-1]:5.0f} {r['drop']:11.2f} {r['drift']:11.2f} "
                  f"{r['hcp_end']:8.2f} {r['e_mg']:10.4f} {r.get('dE_mix', np.nan):8.1f} ± {r.get('dE_mix_err', np.nan):.1f}")

    # --- energy and hcp-like fraction vs time ---
    xs = sorted({round(r["x"], 3) for r in runs})
    cmap = plt.get_cmap("viridis")
    cx = {x: cmap(i / max(1, len(xs) - 1)) for i, x in enumerate(xs)}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    for j, s in enumerate((2, 3)):
        if not any(r["size"] == s for r in runs):
            continue
        for r in sorted([r for r in runs if r["size"] == s], key=lambda r: r["x"]):
            c = cx[round(r["x"], 3)]
            epa = 1e3 * (r["e"] / r["n"] - (r["e"] / r["n"])[:10].mean())
            axs[0, j].plot(r["t"], epa, color=c, lw=0.4, alpha=0.3)
            axs[0, j].plot(r["t"], moving_average(epa[:, None], a.window)[:, 0], color=c, lw=1.6,
                           label=f"H/Mg {r['x']:.2f}")
            axs[1, j].plot(r["t"], moving_average(r["hcp"][:, None], a.window)[:, 0], color=c, lw=1.6)
        axs[0, j].set_title(f"size {s} ({[r['nMg'] for r in runs if r['size'] == s][0]} Mg)", loc="left", fontsize=11)
        axs[1, j].set_xlabel("time (ps)")
    axs[0, 0].set_ylabel("E/atom − first 10 ps (meV)")
    axs[1, 0].set_ylabel("hcp-like Mg fraction\n(SOAP score < 0)")
    axs[0, 1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "energy_vs_time.png"), dpi=200); plt.close(fig)

    # --- mixing energy vs composition ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for s, mk, c in ((2, "o", COL["hcp"]), (3, "s", COL["rutile"])):
        rs = sorted([r for r in runs if r["size"] == s and "dE_mix" in r], key=lambda r: r["x"])
        if rs:
            ax.errorbar([r["x"] for r in rs], [r["dE_mix"] for r in rs], yerr=[r["dE_mix_err"] for r in rs],
                        marker=mk, color=c, lw=1.4, capsize=3, label=f"size {s} ({rs[0]['nMg']} Mg)")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xlabel("H/Mg"); ax.set_ylabel("ΔE$_{mix}$ (meV per Mg)")
    ax.set_title("> 0: unstable vs Mg + MgH$_2$ (end of run, 650 K)", loc="left", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "mixing_energy.png"), dpi=200); plt.close(fig)
    print("wrote", os.path.join(out, "energy_vs_time.png"), os.path.join(out, "mixing_energy.png"),
          os.path.join(out, "energy_summary.csv"))


if __name__ == "__main__":
    main()
