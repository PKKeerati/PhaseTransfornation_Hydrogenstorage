#!/usr/bin/env python3
"""Per-frame Mg classes for the 12 plain-MD runs: hydride / interface / crystalline metal / disordered metal.

Usage:  python compute_group_classes.py [--rc 3.9] [--rc-mgh 2.6] [--jobs 12]
Reads traj/soap.{2,3}.md.*.diff.extxyz (this folder). Per frame and per Mg:
  cn    number of H within --rc-mgh (rutile MgH2: 6, hcp Mg: 0)
  cna   common-neighbour analysis label of the Mg sublattice (cutoff --rc): 0 other, 1 hcp, 2 fcc, 3 bcc
The SOAP diff score in the extxyz is not used: it calls liquid Mg "hcp-like" (see mg_reference.png).
Writes classes/<run>.cls.npz (cn, cna int8 (F, n_Mg); timestep). Runs in parallel, one process per run.
Needs: numpy, scipy -> conda env PEM.
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT + "/01_structure_phase_transition")
sys.dont_write_bytecode = True     # keep 01 free of __pycache__
from plot_phase_movie import read_extxyz  # noqa: E402
from analyse_mg_reference import cna  # noqa: E402

CODE = {"other": 0, "hcp": 1, "fcc": 2, "bcc": 3}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rc", type=float, default=3.9)
    p.add_argument("--rc-mgh", type=float, default=2.6)
    p.add_argument("--jobs", type=int, default=12)
    return p.parse_args()


def run(job):
    path, rc, rc_mgh = job
    stem = os.path.basename(path).replace(".extxyz", "")
    out = os.path.join(HERE, "classes", f"{stem}.cls.npz")
    if os.path.exists(out):
        return f"exists {out}"
    species, pos, _, cells, ts = read_extxyz(path)
    mg, hy = species == "Mg", species == "H"
    F = len(pos)
    cn = np.zeros((F, mg.sum()), np.int8)
    lab = np.zeros((F, mg.sum()), np.int8)
    for k in range(F):
        L = np.diag(cells[k])
        pm, ph = np.mod(pos[k, mg], L), np.mod(pos[k, hy], L)
        cn[k] = [len(x) for x in cKDTree(ph, boxsize=L).query_ball_point(pm, rc_mgh)]
        lab[k] = [CODE[x] for x in cna(pm, L, rc)]
    np.savez_compressed(out, cn=cn, cna=lab, timestep=ts)
    return f"wrote {out} ({F} frames x {mg.sum()} Mg)"


def main():
    a = parse_args()
    os.makedirs(os.path.join(HERE, "classes"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(HERE, "traj", "soap.*.md.*.diff.extxyz")), key=os.path.getsize, reverse=True)
    with Pool(min(a.jobs, len(files))) as pool:
        for msg in pool.imap_unordered(run, [(f, a.rc, a.rc_mgh) for f in files]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
