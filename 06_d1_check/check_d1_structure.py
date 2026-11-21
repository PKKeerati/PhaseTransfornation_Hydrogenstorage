#!/usr/bin/env python3
"""Item 1b for the zigzag-PH proposal: do the D1 SOAP labels mean crystalline structure?

D1 = 01_structure_phase_transition/soap.2.md.064.diff.extxyz (identical md5 to 05 traj/soap.2.md.064).
Per frame and per Mg:
  cn_h    H within 2.6 A (first minimum of g_MgH)
  cna     common-neighbour analysis of the Mg sublattice, cutoff 3.9 A (05 setting): 0 other 1 hcp 2 fcc 3 bcc
  n_trans number of H-Mg-H pairs with angle >= 160 deg among H within 2.6 A (rutile MgH6: 3, octahedral test)
  soap    01 rule: centred 5-frame average of d_hcp, d_rut; hcp / rutile if nearer distance < 600, else other
Outputs (this folder):
  d1_structure_timeseries.csv   per-frame counts
  d1_partial_rdf.csv            g_MgMg, g_MgH, g_HH in five time windows; first minima printed
  d1_structure.png              fractions vs time with the 03 energy and nematic S
  soap.2.md.064.diff.struct.extxyz   D1 with extra per-atom columns cn_h, cna, n_trans (-1 for H)
Usage: python check_d1_structure.py   (numpy, scipy, matplotlib; CNA is read from 05 classes/ if present)
"""
import csv
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT + "/01_structure_phase_transition")
sys.path.insert(0, ROOT + "/05_md_size_energy")
from plot_phase_movie import read_extxyz, moving_average, classify  # noqa: E402
from analyse_mg_reference import cna  # noqa: E402

D1 = ROOT + "/01_structure_phase_transition/soap.2.md.064.diff.extxyz"
CLS = ROOT + "/05_md_size_energy/classes/soap.2.md.064.diff.cls.npz"
E03 = ROOT + "/03_mace_descriptors/energy_drop.csv"
RC_MGH, RC_CNA, DCUT, ANG = 2.6, 3.9, 600.0, 160.0
CODE = {"other": 0, "hcp": 1, "fcc": 2, "bcc": 3}
WINDOWS = [(0, 10), (100, 150), (200, 245), (300, 345), (600, 672)]   # frames = ps


def n_trans(pm, ph, L):
    """Per Mg: number of H-Mg-H pairs within RC_MGH with angle >= ANG (minimum image)."""
    out = np.zeros(len(pm), np.int8)
    tree = cKDTree(ph, boxsize=L)
    cosmax = np.cos(np.radians(ANG))
    for i, nb in enumerate(tree.query_ball_point(pm, RC_MGH)):
        if len(nb) < 2:
            continue
        v = ph[nb] - pm[i]
        v -= L * np.round(v / L)
        v /= np.linalg.norm(v, axis=1)[:, None]
        c = v @ v.T
        out[i] = np.sum(np.triu(c <= cosmax, 1))
    return out


def partial_rdf(a, b, L, same, rmax=7.0, nbin=140):
    ta, tb = cKDTree(a, boxsize=L), cKDTree(b, boxsize=L)
    d = ta.sparse_distance_matrix(tb, rmax, output_type="ndarray")["v"]
    d = d[d > 1e-6]
    h, e = np.histogram(d, bins=nbin, range=(0, rmax))
    r = 0.5 * (e[1:] + e[:-1])
    dens = len(b) / np.prod(L)
    return r, h / (len(a) * dens * 4 * np.pi * r ** 2 * (e[1] - e[0]))


def first_min(r, g):
    i = int(np.argmax(g))
    j = i + int(np.argmin(g[i:i + int(1.5 / (r[1] - r[0]))]))
    return r[j]


def main():
    species, pos, dist, cells, ts = read_extxyz(D1)
    assert np.allclose(cells - np.array([np.diag(np.diag(c)) for c in cells]), 0), "non-orthorhombic cell"
    mg, hy = species == "Mg", species == "H"
    F, nmg = len(pos), mg.sum()
    if os.path.exists(CLS):
        c = np.load(CLS)
        assert np.array_equal(c["timestep"], ts)
        cn, lab = c["cn"].astype(int), c["cna"].astype(int)
        print("CNA and cn_h from", CLS)
    else:
        cn = np.zeros((F, nmg), int); lab = np.zeros((F, nmg), int)
    nt = np.zeros((F, nmg), int)
    rdf_acc = {w: {"MgMg": 0, "MgH": 0, "HH": 0, "n": 0} for w in WINDOWS}
    for k in range(F):
        L = np.diag(cells[k])
        pm, ph = np.mod(pos[k, mg], L), np.mod(pos[k, hy], L)
        if not os.path.exists(CLS):
            cn[k] = [len(x) for x in cKDTree(ph, boxsize=L).query_ball_point(pm, RC_MGH)]
            lab[k] = [CODE[x] for x in cna(pm, L, RC_CNA)]
        nt[k] = n_trans(pm, ph, L)
        for w in WINDOWS:
            if w[0] <= k < w[1]:
                acc = rdf_acc[w]
                r, g1 = partial_rdf(pm, pm, L, True); _, g2 = partial_rdf(pm, ph, L, False)
                _, g3 = partial_rdf(ph, ph, L, True)
                acc["MgMg"] += g1; acc["MgH"] += g2; acc["HH"] += g3; acc["n"] += 1; acc["r"] = r
    dh, dr = moving_average(dist[:, mg, 0], 5), moving_average(dist[:, mg, 1], 5)
    soap = classify(dh, dr, DCUT)                       # 0 hcp, 1 rutile, 2 other
    cryst = (lab == 1) | (lab == 2)
    metal, hyd, octa = cn <= 1, cn >= 4, nt >= 2

    e03 = {int(r["timestep"]): r for r in csv.DictReader(open(E03))}
    cols = ["frame", "timestep", "n_soap_hcp", "n_soap_hcp_cna_cryst", "n_soap_hcp_cn_le1",
            "n_metal_cn_le1", "n_metal_cna_hcp", "n_metal_cna_fcc", "n_cna_cryst_all",
            "n_soap_rut", "n_soap_rut_octa", "n_hydride_cn_ge4", "n_hydride_octa", "n_octa_all",
            "energy_eV", "S"]
    rows = []
    for k in range(F):
        sh, sr = soap[k] == 0, soap[k] == 1
        e = e03.get(int(ts[k]), {})
        rows.append([k, ts[k], sh.sum(), (sh & cryst[k]).sum(), (sh & metal[k]).sum(),
                     metal[k].sum(), (metal[k] & (lab[k] == 1)).sum(), (metal[k] & (lab[k] == 2)).sum(),
                     cryst[k].sum(), sr.sum(), (sr & octa[k]).sum(), hyd[k].sum(), (hyd[k] & octa[k]).sum(),
                     octa[k].sum(), e.get("energy_eV", ""), e.get("S", "")])
    with open(os.path.join(HERE, "d1_structure_timeseries.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols); w.writerows(rows)

    with open(os.path.join(HERE, "d1_partial_rdf.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["r"] + [f"{p}_{a}-{b}ps" for (a, b) in WINDOWS for p in ("MgMg", "MgH", "HH")]
        w.writerow(hdr)
        r = rdf_acc[WINDOWS[0]]["r"]
        data = [r] + [rdf_acc[wd][p] / rdf_acc[wd]["n"] for wd in WINDOWS for p in ("MgMg", "MgH", "HH")]
        w.writerows(np.array(data).T.round(4))
    for wd in WINDOWS:
        a = rdf_acc[wd]
        print(f"g(r) {wd[0]:3d}-{wd[1]:3d} ps: first min MgMg {first_min(r, a['MgMg']/a['n']):.2f}  "
              f"MgH {first_min(r, a['MgH']/a['n']):.2f}  HH {first_min(r, a['HH']/a['n']):.2f} A; "
              f"MgMg 2nd-peak region max g(5.3-6.5) {np.max((a['MgMg']/a['n'])[(r>5.3)&(r<6.5)]):.2f}")

    write_struct(D1, os.path.join(HERE, "soap.2.md.064.diff.struct.extxyz"), mg, cn, lab, nt)
    plot(np.array(rows, dtype=object), ts, nmg)


def write_struct(src, dst, mg, cn, lab, nt):
    """Copy D1 and append cn_h, cna, n_trans per atom (H: -1)."""
    out = open(dst, "w")
    lines = open(src).read().splitlines()
    i = k = 0
    imap = np.cumsum(mg) - 1
    while i < len(lines):
        n = int(lines[i]); h = lines[i + 1]
        h = h.replace("phase_id:R:1", "phase_id:R:1:cn_h:I:1:cna:I:1:n_trans:I:1")
        out.write(f"{n}\n{h}\n")
        for a, l in enumerate(lines[i + 2:i + 2 + n]):
            if mg[a]:
                j = imap[a]
                out.write(f"{l} {cn[k, j]} {lab[k, j]} {nt[k, j]}\n")
            else:
                out.write(f"{l} -1 -1 -1\n")
        i += n + 2; k += 1
    out.close()
    print("wrote", dst)


def plot(R, ts, nmg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = ts / 1000.0          # ps (1 fs step, 1 frame = 1000 steps)
    f = lambda c: moving_average(R[:, c].astype(float), 9) / nmg
    fig, ax = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True)
    ax[0].plot(t, f(2), c="#417E77", label="SOAP 'hcp'")
    ax[0].plot(t, f(3), c="#184D47", label="SOAP 'hcp' and CNA hcp/fcc")
    ax[0].plot(t, f(5), c="#C9D6D4", lw=2, label="metal by H count (≤1 H)")
    ax[0].plot(t, f(6) + f(7), c="#C64756", label="metal and CNA hcp/fcc")
    ax[0].set_ylabel("fraction of Mg"); ax[0].legend(fontsize=8, frameon=False); ax[0].set_title("Metal side")
    ax[1].plot(t, f(9), c="#AD935B", label="SOAP 'rutile'")
    ax[1].plot(t, f(10), c="#882E39", label="SOAP 'rutile' and ≥2 trans H–Mg–H")
    ax[1].plot(t, f(11), c="#C9D6D4", lw=2, label="hydride by H count (≥4 H)")
    ax[1].plot(t, f(12), c="#F0BB62", label="hydride and ≥2 trans H–Mg–H")
    ax[1].set_ylabel("fraction of Mg"); ax[1].legend(fontsize=8, frameon=False); ax[1].set_title("Hydride side")
    e = np.array([float(x) if x != "" else np.nan for x in R[:, 14]]) / 1024
    s = np.array([float(x) if x != "" else np.nan for x in R[:, 15]])
    ax[2].plot(t, (e - e[0]) * 1000, c="#1A1A1A"); ax[2].set_ylabel("ΔE (meV/atom, MACE)")
    a2 = ax[2].twinx(); a2.plot(t, moving_average(s, 9), c="#6E9A50"); a2.set_ylabel("nematic S (03)", color="#6E9A50")
    for a in ax:
        a.axvspan(245, 300, color="#F0BB62", alpha=0.15, lw=0)
    ax[2].set_xlabel("time (ps; 1 frame = 1000 steps of 1 fs)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "d1_structure.png"), dpi=150)
    print("wrote d1_structure.png")


if __name__ == "__main__":
    main()
