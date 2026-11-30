#!/usr/bin/env python3
"""SOAP phase labels for every Mg, trained on thermal reference MD (not on perfect lattices).

References (per-Mg SOAP, frames split even/odd into train/test, training balanced per class):
  crystalline Mg (hcp + fcc cells), alpha/beta/gamma-MgH2 : 09_manuscript_rk/22-md-only, 700 K NPT, last 10 ps
  liquid Mg                             : 09-melting-point macemh1 at 925 K (melted by CNA), last third of the run
Classifier: unit-normalised SOAP -> PCA (fit on references) -> kNN (k = 15) vote. A Mg whose mean distance to its 15
nearest training neighbours exceeds the 99th percentile of the held-out distances of the winning class is
'unassigned' (an environment unlike every reference: interface, disordered hydride, defect).

SOAP: dscribe, species H + Mg, centres = Mg, r_cut 5 A, n_max 8, l_max 6, sigma 0.5 A, periodic (01 used r_cut 5, n 8, l 6).

Usage:
  python soap_phase.py train                     -> model.npz, refs_report.txt (held-out confusion matrix)
  python soap_phase.py apply OUT.npz DUMP STRIDE [TMAX_PS]
        -> per frame: t, cell, wrapped positions (Mg first, then H), SOAP label per Mg (with 'unassigned'),
     nearest reference class per Mg (before the distance cut), kNN distance per Mg
"""
import glob
import gzip
import io
import sys
from pathlib import Path

import numpy as np
from ase.io import iread, read
from dscribe.descriptors import SOAP
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

H = Path(__file__).resolve().parent
HS = Path("/mnt/c/Users/Keerati/Documents/GitHub/Hydrogen_Storage-")
REF = HS / "09_manuscript_rk/22-md-only/results/2-attempt/01-rdf/processed_data/last10ps"
LIQ = HS / "08_lanta_shared/mgh2-mlip-valid/09-melting-point/01_attemp/npt.0925.100/npt.0925.macemh1.traj.thin.extxyz.gz"
CLASSES = ["crystalline Mg", "liquid Mg", "α-MgH₂", "β-MgH₂", "γ-MgH₂"]
# hcp and fcc are merged: at 700 K the hcp reference reads mostly fcc in CNA and 69 % fcc in a separate-class SOAP kNN.
UNASSIGNED = len(CLASSES)
SOAPD = SOAP(species=["H", "Mg"], r_cut=5.0, n_max=8, l_max=6, sigma=0.5, periodic=True)
K, NPC = 15, 40


def soap_mg(at):
    mg = [i for i, s in enumerate(at.get_chemical_symbols()) if s == "Mg"]
    X = SOAPD.create(at, centers=mg).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def ref_frames():
    files = {"crystalline Mg": ["01-Mg-hcp-333-0700K-P1e0.traj", "02-Mg-fcc-333-0700K-P1e0.traj"],
             "α-MgH₂": ["04-MgH2-alpha-333-0700K-P1e0.traj"], "β-MgH₂": ["05-MgH2-beta-333-0700K-P1e0.traj"],
             "γ-MgH₂": ["06-MgH2-gamma-333-0700K-P1e0.traj"]}
    out = {c: [a for f in fs for a in read(REF / f, "::10")] for c, fs in files.items()}           # 100 frames, 0.1 ps apart -> every 1 ps
    with gzip.open(LIQ, "rt") as fh:
        liq = read(io.StringIO(fh.read()), ":", format="extxyz")
    out["liquid Mg"] = liq[2 * len(liq) // 3:]
    return out


def train():
    X, y, split = [], [], []
    for c, frs in ref_frames().items():
        for k, at in enumerate(frs):
            s = soap_mg(at); X.append(s); y += [CLASSES.index(c)] * len(s); split += [k % 2] * len(s)
        print(c, len(frs), "frames", flush=True)
    X = np.vstack(X); y = np.array(y); split = np.array(split)
    tr, te = split == 0, split == 1
    # balance the training set: the same number of environments per class
    rng = np.random.default_rng(0); nmin = min(np.sum(tr & (y == c)) for c in range(len(CLASSES)))
    keep = np.zeros_like(tr)
    for c in range(len(CLASSES)):
        keep[rng.choice(np.flatnonzero(tr & (y == c)), nmin, replace=False)] = True
    tr = keep
    pca = PCA(NPC).fit(X[tr])
    Z = pca.transform(X)
    knn = KNeighborsClassifier(K).fit(Z[tr], y[tr])
    nn = NearestNeighbors(n_neighbors=K).fit(Z[tr])
    pred = knn.predict(Z[te]); dist = nn.kneighbors(Z[te])[0].mean(1)
    thr = np.array([np.percentile(dist[(y[te] == c) & (pred == c)], 99) if np.any((y[te] == c) & (pred == c)) else np.inf
                    for c in range(len(CLASSES))])
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y[te], pred):
        cm[a, b] += 1
    lines = [f"held-out accuracy {np.mean(pred == y[te]):.4f} on {te.sum()} Mg environments",
             f"PCA {NPC} components keep {pca.explained_variance_ratio_.sum():.3f} of the variance", "",
             "rows = true, cols = predicted: " + " | ".join(CLASSES)]
    lines += [f"{CLASSES[i]:10s} " + " ".join(f"{v:6d}" for v in cm[i]) for i in range(len(CLASSES))]
    lines += ["", "training: " + str(nmin) + " environments per class (balanced)", "unassigned threshold (99th pct of held-out kNN distance): " +
              ", ".join(f"{c} {t:.4f}" for c, t in zip(CLASSES, thr))]
    (H / "refs_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.savez_compressed(H / "model.npz", Ztr=Z[tr].astype(np.float32), ytr=y[tr], thr=thr,
                        mean=pca.mean_, comp=pca.components_)


def load_model():
    m = np.load(H / "model.npz")
    knn = KNeighborsClassifier(K).fit(m["Ztr"], m["ytr"])
    nn = NearestNeighbors(n_neighbors=K).fit(m["Ztr"])
    return m, knn, nn


def apply(out, dump, stride, tmax=None):
    m, knn, nn = load_model()
    T, CELL, POS, LAB, NEAR, DIST = [], [], [], [], [], []
    for k, at in enumerate(iread(dump, index=f"::{stride}", format="lammps-dump-text")):
        t = k * stride
        if tmax is not None and t > tmax:
            break
        sym = np.array(at.get_chemical_symbols())
        mg, h = np.flatnonzero(sym == "Mg"), np.flatnonzero(sym == "H")
        Z = (soap_mg(at) - m["mean"]) @ m["comp"].T
        lab = knn.predict(Z); d = nn.kneighbors(Z)[0].mean(1)
        near = lab.copy()
        lab = np.where(d > m["thr"][lab], UNASSIGNED, lab)
        L = at.cell.lengths()
        T.append(t); CELL.append(L); POS.append(np.mod(at.get_positions()[np.r_[mg, h]], L).astype(np.float32))
        LAB.append(lab.astype(np.uint8)); NEAR.append(near.astype(np.uint8)); DIST.append(d.astype(np.float32))
        if k % 100 == 0:
            print(t, "ps", np.bincount(lab, minlength=UNASSIGNED + 1) / len(lab), flush=True)
    np.savez_compressed(out, t=np.array(T), cell=np.array(CELL), pos=np.array(POS), lab=np.array(LAB), near=np.array(NEAR),
                        dist=np.array(DIST), nMg=len(mg), classes=np.array(CLASSES + ["unassigned"]))
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        apply(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else None)
