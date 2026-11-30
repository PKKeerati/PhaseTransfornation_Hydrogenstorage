"""/pressure — 08: RK's barostat-pressure tests (a-h064 / d-h064, 512 Mg + 512 H, 700 K, P = 1, 100, 1e4 bar, 1 ns)
plus laamps's 1 bar runs from the same inputs (3 ns). Time series of energy, box aspect and structure labels,
snapshot viewer coloured by class, summary table, 700 K reference values.

Inputs: 08_pressure_tests/{parts/*.csv, ref700.csv}; trajectories in Hydrogen_Storage-/08_lanta_shared (tests) and
Hydrogen_Storage-/09_manuscript_rk (laamps).
    ~/anaconda3/envs/PEM/bin/python build_pressure.py     # -> site/public/pressure.html
"""
import csv
import sys

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

from common import ROOT, build, pack

D = ROOT / "08_pressure_tests"
sys.path.insert(0, str(ROOT / "07_shared_runs"))
from analyse_structure import cna_labels, RC_MG, RC_MGH, ANG  # noqa: E402

HS = ROOT.parent / "Hydrogen_Storage-"
TRAJ = {"test": HS / "08_lanta_shared/kkaewkwa/hstorage/48-Hconc-nucleate/0-test-pressures/results/macemh1_gen3_dis",
        "laamps": HS / "09_manuscript_rk/48-Hconc-nucleate/results/3-attempt-laamps/results/macemh1_gen3_dis"}
SNAP = [0, 200, 400, 1000, 3000]
MAXPTS = 600
# classes: 0 hydride octahedral, 1 hydride other, 2 interface (2-4 H), 3 metal crystalline, 4 metal disordered


def classify(at):
    sym = np.array(at.get_chemical_symbols()); mg = np.flatnonzero(sym == "Mg"); n = len(mg)
    i, j, S = neighbor_list("ijS", at[mg], RC_MG)
    cna = cna_labels(i, j, S, n)
    i, j, Dv = neighbor_list("ijD", at, RC_MGH)
    sel = (sym[i] == "Mg") & (sym[j] == "H"); i, Dv = i[sel], Dv[sel]
    pos = {m: k for k, m in enumerate(mg)}
    cn = np.zeros(n, int); ntr = np.zeros(n, int); c = np.cos(np.radians(ANG))
    for m in np.unique(i):
        v = Dv[i == m]; k = pos[m]; cn[k] = len(v)
        if len(v) >= 2:
            u = v / np.linalg.norm(v, axis=1)[:, None]; ntr[k] = int(np.sum(np.triu(u @ u.T <= c, 1)))
    cl = np.full(n, 4, np.uint8)
    cl[(cn < 2) & (cna > 0)] = 3
    cl[(cn >= 2) & (cn <= 4)] = 2
    cl[cn >= 5] = 1
    cl[(cn >= 5) & (ntr >= 2)] = 0
    return mg, cl


def snapshots(path, tmax):
    out = []
    for t in [s for s in SNAP if s <= tmax]:
        at = read(path, index=t, format="lammps-dump-text")
        mg, cl = classify(at)
        h = np.flatnonzero(np.array(at.get_chemical_symbols()) == "H")
        L = at.cell.lengths()
        P = np.mod(at.get_positions()[np.r_[mg, h]], L)
        out.append((t, L, len(mg), P, cl))
    return out


def main():
    ref = list(csv.DictReader(open(D / "ref700.csv")))
    runs, blobs = [], {}
    order = ["a-h064-700K-P1", "a-h064-700K-P1@laamps", "a-h064-700K-P100", "a-h064-700K-P10000",
             "d-h064-700K-P1", "d-h064-700K-P1@laamps", "d-h064-700K-P100", "d-h064-700K-P10000"]
    for name in order:
        R = list(csv.DictReader(open(D / "parts" / f"{name}.csv")))
        A = {k: np.array([float(r[k]) if r[k] else np.nan for r in R]) for k in R[0] if k != "run"}
        t = A["t_ps"]; tmax = int(t[-1])
        L = np.stack([A["a"], A["b"], A["c"]])
        asp = L.max(0) / L.min(0)
        s = max(1, int(np.ceil(len(t) / MAXPTS)))
        side, P = name[0], name.split("-P")[1].split("@")[0]
        src = "laamps" if "@laamps" in name else "test"
        key = name.replace("@", "_").replace("-", "_")
        snaps = snapshots(TRAJ[src] / name.split("@")[0] / "out" / "md.lammpstrj", tmax)
        sn = []
        for k, (ts, Lc, nMg, Pos, cl) in enumerate(snaps):
            blobs[f"{key}_{k}_pos"] = pack(np.round(Pos * 100), "<i2")
            blobs[f"{key}_{k}_cls"] = pack(cl, "u1")
            sn.append({"t": ts, "cell": Lc.round(2), "nMg": nMg, "n": len(Pos),
                       "fr": [float((cl == c).mean()) for c in range(5)]})
        last = t >= t[-1] - 100
        w = t >= 0; first = t <= 10
        runs.append({
            "key": key, "name": name, "side": side, "P": float(P), "src": src,
            "t": t[::s], "E": (A["e_atom"][::s] * 1000).round(1),
            "asp": asp[::s].round(2), "hyd": A["hyd"][::s], "oct": A["oct"][::s], "cryst": A["cryst"][::s],
            "metal": A["metal"][::s], "mixed": A["mixed"][::s], "vol": A["vol_mg"][::s].round(2),
            "snaps": sn,
            "tab": {"t_end": float(t[-1]), "E0": float(np.nanmean(A["e_atom"][first]) * 1000),
                    "E_end": float(np.nanmean(A["e_atom"][last]) * 1000),
                    "box": [float(np.nanmean(x[last])) for x in L], "asp": float(np.nanmean(asp[last])),
                    "hyd": float(np.nanmean(A["hyd"][last])), "oct": float(np.nanmean(A["oct"][last])),
                    "oct_hyd": float(np.nanmean(A["oct"][last]) / max(np.nanmean(A["hyd"][last]), 1e-9)),
                    "cryst": float(np.nanmean(A["cryst"][last])), "mixed": float(np.nanmean(A["mixed"][last]))},
        })
        print(name, f"{len(t)} frames to {tmax} ps, stride {s}", {k: (round(v, 3) if isinstance(v, float) else v)
                                                                 for k, v in runs[-1]["tab"].items()})
    build("pressure_page.html", "pressure.html", {"runs": runs, "ref": ref}, blobs)


if __name__ == "__main__":
    main()
