#!/usr/bin/env python3
"""Per-frame structure of thinned MC-MD / MD trajectories from Hydrogen_Storage-/08_lanta_shared (any cell shape).

Per frame: original frame index, n_H, H/Mg, volume per Mg, energy per atom, and Mg fractions:
  hyd   >= 5 H within 2.6 A           (rutile MgH2: 6)
  oct   >= 2 H-Mg-H pairs at >= 160 deg among those H (rutile: 3)
  cryst Mg with < 2 H and CNA hcp/fcc on the Mg sublattice (cutoff 3.9 A)
  hcp, fcc separately (all Mg, any H count) - for the melting runs
Same definitions as 06_d1_check (D1), but with ASE neighbour lists so hexagonal / triclinic cells work.

Usage: python analyse_structure.py OUT.csv TRAJ.extxyz.gz [...]     (several files -> one csv with a 'run' column)
"""
import csv
import gzip
import re
import sys
from collections import Counter

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

RC_MGH, RC_MG, ANG = 2.6, 3.9, 160.0


def frames(path):
    lines = gzip.open(path, "rt").read().splitlines()
    i = 0
    while i < len(lines):
        n = int(lines[i]); h = lines[i + 1]
        L = np.array(re.search(r'Lattice="([^"]+)"', h).group(1).split(), float).reshape(3, 3)
        rows = [l.split() for l in lines[i + 2:i + 2 + n]]
        fr = re.search(r"\bframe=(\d+)", h); e = re.search(r"energy=(\S+)", h)
        yield (Atoms([r[0] for r in rows], positions=[[float(x) for x in r[1:4]] for r in rows], cell=L, pbc=True),
               int(fr.group(1)) if fr else None, float(e.group(1)) if e else np.nan)
        i += n + 2


def cna_labels(i, j, S, n):
    """Image-aware conventional CNA. In small periodic cells an atom can neighbour both i and j through different
    images, so neighbours are keyed (index, integer image shift S from ase neighbor_list). -> 0 other, 1 hcp, 2 fcc."""
    key = lambda k, v: (int(k), tuple(int(x) for x in v))
    nbs = [dict() for _ in range(n)]
    for a, b, v in zip(i, j, S):
        nbs[a][key(b, v)] = np.asarray(v, int)
    sets = [set(x) for x in nbs]
    out = np.zeros(n, int)
    for a in range(n):
        if len(nbs[a]) != 12:
            continue
        sig = Counter()
        for (b, _), vab in nbs[a].items():
            shifted = {key(k, vab + v) for (k, _), v in nbs[b].items()}
            com = [kk for kk in sets[a] if kk in shifted]
            bonds = []
            for x in range(len(com)):
                for y in range(x + 1, len(com)):
                    p, q = com[x], com[y]
                    if key(q[0], nbs[a][q] - nbs[a][p]) in sets[p[0]]:
                        bonds.append((x, y))
            parent = list(range(len(bonds)))

            def find(z):
                while parent[z] != z:
                    parent[z] = parent[parent[z]]; z = parent[z]
                return z
            for x in range(len(bonds)):
                for y in range(x + 1, len(bonds)):
                    if set(bonds[x]) & set(bonds[y]):
                        parent[find(x)] = find(y)
            lc = max(Counter(find(z) for z in range(len(bonds))).values()) if bonds else 0
            sig[(len(com), len(bonds), lc)] += 1
        if sig[(4, 2, 1)] == 12:
            out[a] = 2
        elif sig[(4, 2, 1)] == 6 and sig[(4, 2, 2)] == 6:
            out[a] = 1
    return out


def analyse(at):
    sym = np.array(at.get_chemical_symbols())
    mg = np.flatnonzero(sym == "Mg"); nMg = len(mg)
    # Mg-Mg neighbours
    mga = at[mg]
    i, j, S = neighbor_list("ijS", mga, RC_MG)
    cna = cna_labels(i, j, S, nMg)
    # Mg-H neighbours with vectors
    cn = np.zeros(nMg, int); ntr = np.zeros(nMg, int)
    if (sym == "H").any():
        i, j, D = neighbor_list("ijD", at, RC_MGH)
        sel = (sym[i] == "Mg") & (sym[j] == "H")
        i, D = i[sel], D[sel]
        pos_of = {m: k for k, m in enumerate(mg)}
        cosmax = np.cos(np.radians(ANG))
        for m in np.unique(i):
            v = D[i == m]
            k = pos_of[m]; cn[k] = len(v)
            if len(v) >= 2:
                u = v / np.linalg.norm(v, axis=1)[:, None]
                ntr[k] = int(np.sum(np.triu(u @ u.T <= cosmax, 1)))
    cryst = (cn < 2) & (cna > 0)
    return {"nMg": nMg, "nH": int((sym == "H").sum()), "hyd": (cn >= 5).mean(), "oct": (ntr >= 2).mean(),
            "cryst": cryst.mean(), "hcp": (cna == 1).mean(), "fcc": (cna == 2).mean(),
            "vol_mg": at.get_volume() / nMg, "cn_mean": cn.mean()}


def main():
    out, files = sys.argv[1], sys.argv[2:]
    cols = ["run", "k", "frame", "nMg", "nH", "H_Mg", "vol_mg", "e_atom", "hyd", "oct", "cryst", "hcp", "fcc", "cn_mean"]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for f in files:
            run = f.split("08_lanta_shared/")[-1]
            for k, (at, fr, e) in enumerate(frames(f)):
                r = analyse(at)
                w.writerow([run, k, fr, r["nMg"], r["nH"], round(r["nH"] / r["nMg"], 4), round(r["vol_mg"], 3),
                            round(e / len(at), 5) if e == e else "", *(round(r[c], 4) for c in ("hyd", "oct", "cryst", "hcp", "fcc", "cn_mean"))])
            print("done", run, flush=True)


if __name__ == "__main__":
    main()
