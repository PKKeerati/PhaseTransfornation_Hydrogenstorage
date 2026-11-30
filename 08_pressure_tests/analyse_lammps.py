#!/usr/bin/env python3
"""Per-frame structure of LAMMPS md.lammpstrj runs (48-Hconc-nucleate, 512 Mg + H), same labels as 07:
hyd (>=5 H within 2.6 A), oct (>=2 H-Mg-H pairs >=160 deg), cryst (<2 H and CNA hcp/fcc on Mg, 3.9 A), hcp, fcc.
Extra: metal (<2 H), mixed = Mg-Mg bonds (3.9 A) joining a hydride Mg to a metal Mg, per Mg (interface proxy);
box a, b, c; E_pot per atom from out/md.csv at the same step.

Usage: python analyse_lammps.py OUT.csv STRIDE RUNDIR [...]   (RUNDIR holds out/md.lammpstrj and out/md.csv)
"""
import csv, os, sys
import numpy as np
from ase.io import iread
from ase.neighborlist import neighbor_list
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "07_shared_runs"))
from analyse_structure import analyse, RC_MG  # noqa: E402

def main():
    out, stride, runs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    cols = ["run", "t_ps", "a", "b", "c", "vol_mg", "e_atom", "hyd", "oct", "metal", "cryst", "hcp", "fcc", "cn_mean", "mixed"]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for rd in runs:
            ep = {}
            with open(os.path.join(rd, "out", "md.csv")) as f:
                for r in csv.DictReader(f):
                    if r.get("epot") and r["step"][0] != "#":
                        ep[int(r["step"])] = float(r["epot"])
            name = os.path.basename(rd.rstrip("/")) + ("@laamps" if "3-attempt-laamps" in rd else "")
            for k, at in enumerate(iread(os.path.join(rd, "out", "md.lammpstrj"), index=f"::{stride}",
                                         format="lammps-dump-text")):
                step = k * stride * 1000
                at.set_chemical_symbols(["Mg" if z == 2 else "H" for z in at.get_array("type")]) \
                    if "type" in at.arrays else None
                r = analyse(at)
                sym = np.array(at.get_chemical_symbols()); mg = np.flatnonzero(sym == "Mg")
                i, j, d = neighbor_list("ijd", at, 2.6)
                sel = (sym[i] == "Mg") & (sym[j] == "H")
                cn = np.bincount(i[sel], minlength=len(at))[mg]
                a, b = neighbor_list("ij", at[mg], RC_MG)
                hy, me = cn >= 5, cn < 2
                mixed = np.sum(hy[a] & me[b]) / len(mg)
                L = at.cell.lengths()
                w.writerow([name, step // 1000, *np.round(L, 2), round(r["vol_mg"], 3),
                            round(ep[step] / len(at), 5) if step in ep else "",
                            *(round(x, 4) for x in (r["hyd"], r["oct"], me.mean(), r["cryst"], r["hcp"], r["fcc"],
                                                     r["cn_mean"], mixed))])
                fh.flush()
            print("done", name, flush=True)

if __name__ == "__main__":
    main()
