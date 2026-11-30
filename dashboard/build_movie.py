"""/movie (a-h064) and /movie-d (d-h064) — animated MD of the 08 pressure runs, 0-1000 ps, each Mg coloured by its SOAP
phase (09_soap_phase) or by the geometric labels of 07/08 (H count, CNA, octahedral test). Two viewers per page; any
two runs of the group can be compared.

Inputs: 09_soap_phase/<stem>.npz (soap_phase.py apply). Geometric labels are cached in 09_soap_phase/<stem>.geo.npy
(about 4 min per run the first time; run several in parallel with: python build_movie.py geo STEM...).
Also writes 09_soap_phase/soap_vs_geometry.csv (all 8 runs) and soap_summary.csv (per-run means over 400-1000 ps).
Positions are stored to 0.1 A (int16 x 10) so that four runs fit under the 25 MiB page limit.
    ~/anaconda3/envs/PEM/bin/python build_movie.py     # -> site/public/movie.html, movie-d.html
"""
import csv
import sys

import numpy as np
from ase import Atoms

from common import ROOT, build, pack

D = ROOT / "09_soap_phase"
sys.path.insert(0, str(ROOT / "dashboard"))
from build_pressure import classify  # noqa: E402  (0 hyd oct, 1 hyd other, 2 interface, 3 metal cryst, 4 metal disordered)

GROUPS = {
    "movie": ("a-h064 (start: absorption frames)", [
        ("a-h064-P1_repeat", "a-h064, 1 bar — RK repeat (stays cubic)"),
        ("a-h064-P1_laamps", "a-h064, 1 bar — laamps copy (needle)"),
        ("a-h064-P100", "a-h064, 100 bar"),
        ("a-h064-P10000", "a-h064, 10⁴ bar")]),
    "movie-d": ("d-h064 (start: desorption frames)", [
        ("d-h064-P1_repeat", "d-h064, 1 bar — RK repeat"),
        ("d-h064-P1_laamps", "d-h064, 1 bar — laamps copy"),
        ("d-h064-P100", "d-h064, 100 bar"),
        ("d-h064-P10000", "d-h064, 10⁴ bar")]),
}
GEO = ["hydride, octahedral", "hydride, other", "interface (2–4 H)", "metal, crystalline (CNA)", "metal, disordered"]
QUANT = 10


def geo_labels(stem):
    z = np.load(D / f"{stem}.npz"); pos, cell, nMg = z["pos"], z["cell"], int(z["nMg"])
    F, n = pos.shape[:2]
    cache = D / f"{stem}.geo.npy"
    if cache.exists() and np.load(cache).shape == (F, nMg):
        return np.load(cache)
    geo = np.zeros((F, nMg), np.uint8)
    for f in range(F):
        at = Atoms(["Mg"] * nMg + ["H"] * (n - nMg), positions=pos[f], cell=cell[f], pbc=True)
        mg, cl = classify(at)
        assert (mg == np.arange(nMg)).all()
        geo[f] = cl
        if f % 200 == 0:
            print(stem, "geo", f, flush=True)
    np.save(cache, geo)
    return geo


def main():
    cross, summ = None, []
    for page, (gtitle, runs) in GROUPS.items():
        meta, blobs = {"runs": [], "geo": GEO, "group": gtitle, "page": page, "quant": QUANT,
                       "other": {"movie": "movie-d", "movie-d": "movie"}[page]}, {}
        for stem, title in runs:
            z = np.load(D / f"{stem}.npz")
            t, cell, pos, lab, near, nMg = z["t"], z["cell"], z["pos"], z["lab"], z["near"], int(z["nMg"])
            classes = [str(c) for c in z["classes"]]
            F, n = pos.shape[:2]
            geo = geo_labels(stem)
            if cross is None:
                cross = np.zeros((len(classes), len(GEO)), int)
            for a in range(len(classes)):
                for b in range(len(GEO)):
                    cross[a, b] += int(np.sum((lab == a) & (geo == b)))
            key = stem.replace("-", "_")
            blobs[f"{key}_pos"] = pack(np.round(pos * QUANT), "<i2")
            blobs[f"{key}_lab"] = pack(lab, "u1")
            blobs[f"{key}_near"] = pack(near, "u1")
            blobs[f"{key}_geo"] = pack(geo, "u1")
            frac = np.stack([(lab == c).mean(1) for c in range(len(classes))])
            gfrac = np.stack([(geo == c).mean(1) for c in range(len(GEO))])
            late = t >= 400
            L = cell[late]
            row = {"run": stem, "title": title, **{c: float(frac[i, late].mean()) for i, c in enumerate(classes)},
                   "aspect": float((L.max(1) / L.min(1)).mean())}
            summ.append(row)
            meta["runs"].append({"key": key, "title": title, "F": F, "n": n, "nMg": nMg, "t": t, "cell": cell.round(2),
                                 "frac": frac.round(4), "gfrac": gfrac.round(4), "late": row})
            meta["classes"] = classes
            print(page, stem, F, "frames", {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
        meta["cross"] = None  # filled after both groups
        GROUPS[page] = (gtitle, runs, meta, blobs)
    with open(D / "soap_vs_geometry.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["soap \\ geometric"] + GEO + ["total"])
        for a, c in enumerate(classes):
            w.writerow([c] + list(cross[a]) + [int(cross[a].sum())])
    with open(D / "soap_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for page, (gtitle, runs, meta, blobs) in GROUPS.items():
        meta["cross"] = cross; meta["summary"] = summ
        build("movie_page.html", f"{page}.html", meta, blobs)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "geo":
        for s in sys.argv[2:]:
            geo_labels(s)
    else:
        main()
