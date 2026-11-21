"""/runs — the 12 plain-MD runs of 05 (512 / 1728 Mg x six H loadings, NequIP, 650 K): MACE energy, hydride and
crystalline-metal fractions vs time, the summary table, and a final-frame viewer coloured by class.

Inputs: 05_md_size_energy/{energy_summary.csv, results/*.mace.npz, classes/*.cls.npz, traj/*.extxyz (last frame only)}.
Classes as in 05 plot_group_movie.py: hydride >= 5 H within 2.6 A, interface 2-4 H, metal < 2 H split by CNA (hcp/fcc
= crystalline, else disordered). Final frame uses the single last frame (no time average).
    ~/anaconda3/envs/PEM/bin/python build_runs.py     # -> site/public/runs.html
"""
import csv
import os
import re

import numpy as np

from common import ROOT, build, pack

D = ROOT / "05_md_size_energy"
MAXPTS = 500


def last_frame(fn):
    with open(fn, "rb") as fh:
        n = int(fh.readline())
        size = os.path.getsize(fn)
        chunk = min(size, (n + 2) * 140)
        fh.seek(size - chunk)
        lines = fh.read().decode().splitlines()
    for i in range(len(lines) - n - 1, -1, -1):
        if lines[i].strip() == str(n) and lines[i + 1].startswith("Lattice="):
            break
    else:
        raise RuntimeError(f"no frame header in tail of {fn}")
    cell = np.array(re.search(r'Lattice="([^"]+)"', lines[i + 1]).group(1).split(), float).reshape(3, 3)
    rows = [l.split() for l in lines[i + 2:i + 2 + n]]
    assert len(rows) == n
    return np.array([r[0] for r in rows]), np.array([r[1:4] for r in rows], float), np.diag(cell)


def classes(cn, cna):
    c = np.full(cn.shape, 3, np.uint8)                   # metal disordered
    c[(cn < 2) & ((cna == 1) | (cna == 2))] = 2          # metal crystalline
    c[(cn >= 2) & (cn <= 4)] = 1                         # interface
    c[cn >= 5] = 0                                       # hydride
    return c


def main():
    summ = list(csv.DictReader(open(D / "energy_summary.csv")))
    runs, blobs = [], {}
    for r in summ:
        stem = f"soap.{r['size']}.md.{r['tag']}.diff"
        e = np.load(D / "results" / f"{stem}.mace.npz")
        c = np.load(D / "classes" / f"{stem}.cls.npz")
        assert np.array_equal(e["timestep"], c["timestep"]), stem
        t = e["timestep"] / 1000.0
        n, nMg = int(r["n"]), int(r["nMg"])
        epa = e["energy"] / n
        dE = (epa - epa[t <= 10].mean()) * 1000
        cl = classes(c["cn"].astype(int), c["cna"].astype(int))
        fr = np.stack([(cl == k).mean(1) for k in range(4)])                # (4, F)
        vol = e["volume"] / nMg
        s = max(1, int(np.ceil(len(t) / MAXPTS)))
        k = max(1, len(t) // 10)
        sp, pos, L = last_frame(D / "traj" / f"{stem}.extxyz")
        assert len(sp) == n and (sp[:nMg] == "Mg").all()
        key = f"{r['size']}_{r['tag']}"
        blobs[key + "_pos"] = pack(np.round(np.mod(pos, L) * 100), "<i2")
        blobs[key + "_cls"] = pack(cl[-1], "u1")
        runs.append({
            "key": key, "size": int(r["size"]), "nMg": nMg, "n": n, "x": float(r["x"]), "tag": r["tag"],
            "t": t[::s].round(1), "dE": dE[::s].round(2), "vol": vol[::s].round(3), "fr": fr[:, ::s].round(4),
            "cell": L.round(3),
            "tab": {"t_end": float(r["t_end_ps"]), "drop": float(r["drop"]), "drift": float(r["drift"]),
                    "dE_mix": float(r["dE_mix"]), "dE_mix_err": float(r["dE_mix_err"]),
                    "hyd_end": float(fr[0, -k:].mean()), "int_end": float(fr[1, -k:].mean()),
                    "cry_end": float(fr[2, -k:].mean()), "dis_end": float(fr[3, -k:].mean())},
        })
        print(key, f"{len(t)} frames, stride {s}", {kk: round(v, 3) for kk, v in runs[-1]["tab"].items()})
    build("runs_page.html", "runs.html", {"runs": runs}, blobs)


if __name__ == "__main__":
    main()
