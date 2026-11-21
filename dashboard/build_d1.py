"""/d1 — D1 trajectory viewer (soap.2.md.064, Mg512H512, 672 frames = 0-671 ps) with SOAP / CNA / H-count / octahedral
colouring, linked to the 06 structure time series, the 03 MACE energy and nematic S, and partial g(r).

Inputs: 06_d1_check/soap.2.md.064.diff.struct.extxyz (+ _timeseries.csv, _partial_rdf.csv), 03_mace_descriptors/energy_drop.csv.
    ~/anaconda3/envs/PEM/bin/python build_d1.py      # -> site/public/d1.html
"""
import csv
import sys

import numpy as np

from common import ROOT, build, pack, read_extxyz_frames

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "01_structure_phase_transition"))
from plot_phase_movie import moving_average, classify  # noqa: E402

SRC = ROOT / "06_d1_check"


def main():
    pos, props, cells, dist = [], [], [], []
    for sp, p, x, L, _ in read_extxyz_frames(SRC / "soap.2.md.064.diff.struct.extxyz"):
        mg = sp == "Mg"
        pos.append(np.mod(p, L)); cells.append(L)
        dist.append(x[mg, :2])                                   # dist_hcp, dist_rutile
        props.append(x[mg, 3:6].T)                               # cn_h, cna, n_trans  (phase_id is col 2)
    pos, cells, dist, props = np.array(pos), np.array(cells), np.array(dist), np.array(props)   # props (F, 3, nMg)
    F, nMg = len(pos), dist.shape[1]
    soap = classify(moving_average(dist[..., 0], 5), moving_average(dist[..., 1], 5), 600.0)    # 0 hcp 1 rutile 2 other
    A = np.concatenate([soap[:, None, :], props], 1)            # (F, 4, nMg): soap, cn_h, cna, n_trans
    assert np.round(pos * 100).max() < 32767

    ts = list(csv.DictReader(open(SRC / "d1_structure_timeseries.csv")))
    assert len(ts) == F
    col = lambda k: [float(r[k]) if r[k] != "" else None for r in ts]
    e = col("energy_eV")
    e0 = np.mean([v for v in e[:5]])
    rdf = list(csv.DictReader(open(SRC / "d1_partial_rdf.csv")))
    rcols = [k for k in rdf[0] if k != "r"]
    meta = {
        "nMg": int(nMg), "nH": int(pos.shape[1] - nMg), "F": F, "t": [int(r["timestep"]) / 1000 for r in ts],
        "cells": cells.round(3).tolist(),
        "series": {k: col(k) for k in ts[0] if k not in ("frame", "timestep", "energy_eV", "S")},
        "dE": [(v - e0) / 1024 * 1000 if v is not None else None for v in e], "S": col("S"),
        "rdf": {"r": [float(r["r"]) for r in rdf], **{k: [float(r[k]) for r in rdf] for k in rcols}},
    }
    blobs = {"pos": pack(np.round(pos * 100), "<i2"), "props": pack(np.clip(A, 0, 255), "u1")}
    build("d1_page.html", "d1.html", meta, blobs)


if __name__ == "__main__":
    main()
