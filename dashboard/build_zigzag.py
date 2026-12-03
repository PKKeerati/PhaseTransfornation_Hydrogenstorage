"""/zigzag — first run of Nalinpat's zigzag-H0 pipeline (10_zigzag, 3 Dec 2026): case picker with barcode, f_P / N_max
and the β0^ϑ plateau; scorecard of the D1 predictions; (θ0, r_P) stability map of state map C1; summary table.
Inputs: 10_zigzag/{summary.csv, stability_c1.csv, intervals/*.csv, series/*.npz} (run 10_zigzag/run_all.py first).
    python build_zigzag.py      # -> site/public/zigzag.html
"""
import csv
import sys

import numpy as np

from common import ROOT, build, pack

Z = ROOT / "10_zigzag"
sys.path.insert(0, str(Z))
from zigzag_h0 import measure, zigzag  # noqa: E402
from run_all import build_jobs  # noqa: E402

QUANT = 10   # positions to 0.1 Å (int16 x 10), as on /movie
# movie key -> title, case keys shown with it
MOVIES = {
    "d1": ("D1 (soap.2.md.064, NequIP, 650 K)", ["D1_A_hydride", "D1_B_soap_raw", "D1_B_oct2", "D1_B_oct3", "D1_C1_25deg", "D1_C1_25deg_r4.1", "D1_C1_30deg_r4.1"]),
    "cubic": ("a-h064 1 bar, RK repeat (cubic)", ["R_a-h064-P1_repeat_alpha", "R_a-h064-P1_repeat_cryst"]),
    "needle": ("a-h064 1 bar, laamps copy (needle)", ["R_a-h064-P1_laamps_alpha", "R_a-h064-P1_laamps_cryst"]),
}


def movies():
    """Positions, cells, energy (meV/atom) and SOAP labels per movie; lineage class per case (0 not P, 1 short, 2 long)."""
    from scipy.ndimage import uniform_filter1d
    meta, blobs = {}, {}
    z = np.load(Z / "d1_cache.npz")
    pos = np.concatenate([z["pos"], z["hpos"]], 1)
    dh, dr = (uniform_filter1d(z[k], 5, axis=0, mode="nearest") for k in ("d_hcp", "d_rut"))
    soap = np.full(dh.shape, 2, np.uint8); soap[(dh < 600) & (dh < dr)] = 0; soap[(dr < 600) & (dr < dh)] = 1
    e = np.genfromtxt(ROOT / "03_mace_descriptors" / "energy_drop.csv", delimiter=",", names=True)["energy_eV"] / 1024 * 1000
    src = {"d1": (pos, z["cell"], soap, e, ["SOAP hcp-like", "SOAP rutile-like", "other"], ["--c7", "--c3", "--neutral"],
                  "MACE A3g4 re-scored energy (03)", "01 SOAP distances, 5-frame average, d_cut 600: follows the local H count (06), not crystal structure")}
    for key, stem, part in (("cubic", "a-h064-P1_repeat", "a-h064-700K-P1"), ("needle", "a-h064-P1_laamps", "a-h064-700K-P1@laamps")):
        s = np.load(ROOT / "09_soap_phase" / f"{stem}.npz")
        r = np.genfromtxt(ROOT / "08_pressure_tests" / "parts" / f"{part}.csv", delimiter=",", names=True, dtype=None, encoding=None)
        en = r["e_atom"][r["t_ps"] <= 1000] * 1000
        src[key] = (s["pos"], s["cell"], s["lab"], en, [str(c) for c in s["classes"]],
                    ["--c7", "--c5", "--c3", "--c4", "--c1", "--neutral"], "gen3_dis MACE potential energy (08)",
                    "09 SOAP kNN classifier trained on 700 K reference MD; grey = unassigned")
    jobs = build_jobs()
    for key, (title, cases) in MOVIES.items():
        p, cell, lab, en, names, cols, enote, snote = src[key]
        F, n = p.shape[:2]
        blobs[f"{key}_pos"] = pack(np.round(p * QUANT), "<i2")
        blobs[f"{key}_soap"] = pack(lab, "u1")
        meta[key] = dict(title=title, F=F, n=n, nMg=lab.shape[1], cell=np.round(cell, 2), E=np.round(en[:F], 2),
                         names=names, cols=cols, enote=enote, snote=snote, cases=cases)
        for ck in cases:
            M, X, L, rP, _ = jobs[ck]
            iv, q = zigzag(M, X, L, rP, track=True); m = measure(iv, F - 1)
            ln = iv[:, 1] - iv[:, 0]; o = q["owner"]
            cls = np.where(o < 0, 0, 1).astype(np.uint8)
            if m["theta_star"] is not None:
                cls[(o >= 0) & (ln[np.maximum(o, 0)] >= m["theta_star"])] = 2
            blobs[f"own_{ck}"] = pack(cls, "u1")
    return meta, blobs

# key, group, label, state-map note, n atoms, highlight band (ps) and its label
CASES = [
    ("D1_A_hydride", "D1 (NequIP, 650 K)", "(A) composition", "Mg with cn_H ≥ 4, r_P 4.1 Å", 512, [245, 300], "245–300 ps event"),
    ("D1_B_soap_raw", "D1 (NequIP, 650 K)", "(B) SOAP", "hydride and SOAP d_rut < 600, per frame (no averaging)", 512, [245, 300], "245–300 ps event"),
    ("D1_B_oct2", "D1 (NequIP, 650 K)", "(B) octahedral", "hydride and ≥ 2 H–Mg–H angles ≥ 160° (proposal §7.4)", 512, [245, 300], "245–300 ps event"),
    ("D1_B_oct3", "D1 (NequIP, 650 K)", "(B) full octahedron", "hydride and 3 trans pairs", 512, [245, 300], "245–300 ps event"),
    ("D1_C1_25deg", "D1 (NequIP, 650 K)", "(C1) 25°, r_P 3.25 Å", "proposal setting: chain director within 25° of the final n*, chain bonds < 3.25 Å", 512, [245, 300], "245–300 ps event"),
    ("D1_C1_25deg_r4.1", "D1 (NequIP, 650 K)", "(C1) 25°, r_P 4.1 Å", "same state map, complex cutoff 4.1 Å", 512, [245, 300], "245–300 ps event"),
    ("D1_C1_30deg_r4.1", "D1 (NequIP, 650 K)", "(C1) 30°, r_P 4.1 Å", "within 30° of n*, complex cutoff 4.1 Å", 512, [245, 300], "245–300 ps event"),
    ("R_a-h064-P1_repeat_alpha", "Pressure runs (MACE, 700 K)", "a-h064 1 bar cubic: α", "SOAP α-MgH₂ (09 classifier)", 512, [312, 315], "08 ordering switch"),
    ("R_a-h064-P1_laamps_alpha", "Pressure runs (MACE, 700 K)", "a-h064 1 bar needle: α", "SOAP α-MgH₂; same input as the cubic run", 512, [312, 315], "08 switch (cubic run)"),
    ("R_a-h064-P100_alpha", "Pressure runs (MACE, 700 K)", "a-h064 100 bar: α", "SOAP α-MgH₂", 512, None, None),
    ("R_a-h064-P10000_alpha", "Pressure runs (MACE, 700 K)", "a-h064 10⁴ bar: α", "SOAP α-MgH₂", 512, None, None),
    ("R_d-h064-P1_repeat_alpha", "Pressure runs (MACE, 700 K)", "d-h064 1 bar: α", "SOAP α-MgH₂", 512, None, None),
    ("R_d-h064-P1_laamps_alpha", "Pressure runs (MACE, 700 K)", "d-h064 1 bar laamps: α", "SOAP α-MgH₂", 512, None, None),
    ("R_d-h064-P100_alpha", "Pressure runs (MACE, 700 K)", "d-h064 100 bar: α", "SOAP α-MgH₂", 512, None, None),
    ("R_d-h064-P10000_alpha", "Pressure runs (MACE, 700 K)", "d-h064 10⁴ bar: α", "SOAP α-MgH₂", 512, None, None),
    ("R_a-h064-P1_repeat_cryst", "Pressure runs (MACE, 700 K)", "a-h064 cubic: cryst. Mg", "SOAP crystalline Mg (hcp + fcc)", 512, [312, 315], "08 ordering switch"),
    ("R_a-h064-P1_laamps_cryst", "Pressure runs (MACE, 700 K)", "a-h064 needle: cryst. Mg", "SOAP crystalline Mg", 512, None, None),
    ("R_d-h064-P1_repeat_cryst", "Pressure runs (MACE, 700 K)", "d-h064 1 bar: cryst. Mg", "SOAP crystalline Mg", 512, None, None),
    ("R_d-h064-P1_laamps_cryst", "Pressure runs (MACE, 700 K)", "d-h064 laamps: cryst. Mg", "SOAP crystalline Mg", 512, None, None),
]

SCORE = [
    ["(A) composition", "One lineage born at t = 0, surviving to T; β₀^ϑ = 1 beyond a few frames",
     "One lineage 0–671 ps (264 Mg), β₀^ϑ = 1 from ϑ = 2; same at r_P 3.9 and 4.3 Å.", "ok"],
    ["(B) local order", "First long-lived lineage at 8–15 ps; growth with no quiet period",
     "SOAP label: t* = 9.5 ps (8.5 with the 5-frame average), as predicted. Octahedral label (§7.4): t* = 242.5 ps after ~10 transient clusters (≤ 49 Mg, ≤ 42 ps). The prediction must name its label.", "flag"],
    ["(C) orientation", "Many short bars, then one lineage born at 245–270 ps that survives to T",
     "At r_P 3.25 Å: no plateau at any θ₀ ≤ 30°. For θ₀ ≥ 25° and r_P ≥ 3.45–3.6 Å: t* = 242.5–253.5 ps, β₀ = 1. C1 uses the final director, so a late aligned lineage is partly built in.", "flag"],
    ["(C) only late plateau", "(C) is the only state map with a clear late plateau",
     "Fails: octahedral (B) also gives one late survivor, at 242.5 ps.", "bad"],
    ["Null control", "(not in the proposal)",
     "SOAP α in the 8 pressure runs: one onset (cubic a-h064 1 bar, 310.5 ps); the needle twin and the other 6 give none.", "ok"],
]

# conclusions for Nalinpat (numbers from 10_zigzag: summary.csv, stability_c1.csv, energies of 03 and 08)
CONCL = [
    ["Zigzag works on MD as an onset detector.",
     "It recovers a planted onset (99.5 vs 100) up to 10 % random label flips, and on D1 it ignores the thermal flicker that fools the cluster-size baseline (octahedral: first N_max ≥ 10 at 6 ps, t* = 242.5 ps)."],
    ["The barcode separates three kinds of kinetics.",
     "(i) No induction: one lineage from t ≈ 0 — D1 composition (0 ps) and SOAP (9.5 ps): H demixing, not nucleation. "
     "(ii) Induction with transient clusters, then one survivor — D1 octahedral (242.5 ps) and C1 (≈ 251 ps): nucleation-like. "
     "(iii) One-shot switch with no precursors — cubic α (310.5 ps; no earlier cluster above 3 Mg, grows to ~100 Mg in a few ps)."],
    ["t* comes just before the energy release.",
     "D1: steepest energy drop at 255 ps, E 200–240 → 300–340 ps: −34 meV/atom; t* = 242.5 (octahedral), 250.5–253.5 (C1). "
     "Cubic run: steepest drop at 313 ps, −46 meV/atom; t* = 310.5. Needle twin: no α lineage and no drop at that time. This is the order the proposal's baseline (d) asks for: onset before fastest growth."],
    ["Size does not decide survival.",
     "In D1 an octahedral cluster of 55 Mg dissolved before 242.5 ps, while the surviving lineage was born from 1 Mg. So a CNT-like critical size cannot be read from these lineages; whatever lets the 242.5 ps lineage survive is not its size (the metal disorders and the hydride aligns at the same time)."],
    ["The labels and cutoffs, not the topology, decide the answer.",
     "Same trajectory, (B) gives 9.5 ps with SOAP and 242.5 ps with the octahedral test; (C) gives nothing at r_P 3.25 Å and 242.5–253.5 ps at ≥ 3.45 Å. State maps should be checked against geometry (octahedral test, CNA), and r_P set from g(r) at the run temperature."],
    ["What we cannot conclude yet.",
     "β₀ = 1 on every plateau: one nucleus per 512-Mg cell, so no nucleation statistics. One seed per condition. Lineages from union-find, not yet an exact zigzag code. C1 uses the final director. For D2: ≥ 3 seeds of the a-h064 cubic/needle system, larger cells, and committor shots from t*."],
]

SYNTH = {"p": [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15], "tstar": [99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 104.0],
         "nmax10": [117, 117, 117, 111, 112, 86, 4], "t0": 100}


def case(key, group, label, note, n, band, band_label):
    iv = np.loadtxt(Z / "intervals" / f"{key}.csv", delimiter=",", ndmin=2)
    s = np.load(Z / "series" / f"{key}.npz")
    T = len(s["fP"]) - 1
    m = measure(iv, T)
    ln = iv[:, 1] - iv[:, 0]
    keep = iv[ln >= 2]
    keep = keep[np.argsort(keep[:, 0])]
    if len(keep) > 400:                         # keep the 400 longest, ordered by birth
        keep = keep[np.sort(np.argsort(-(keep[:, 1] - keep[:, 0]))[:400])]
        keep = keep[np.argsort(keep[:, 0])]
    cnt = s["count"]
    last = int(np.max(np.nonzero(cnt)[0])) + 1 if cnt.any() else 1
    return dict(key=key, group=group, label=label, note=note, T=T, band=band, bandLabel=band_label,
                nbars=len(iv), nshort=int((ln < 2).sum()), shown=len(keep),
                bars=np.round(keep[:, :3], 1), fP=np.round(s["fP"], 4), Nmax=np.round(s["Nmax"] / n, 4),
                count=cnt[:last + 1], tstar=m["tstar_at"], plateau=m["plateau"], beta=m["beta_at"],
                theta_star=m["theta_star"], t_inf=m["t_inf"],
                nmax10=int(np.argmax(s["Nmax"] >= 10)) if (s["Nmax"] >= 10).any() else None)


def main():
    cases = [case(*c) for c in CASES]
    stab = [[int(r["theta0_deg"]), float(r["r_P"]), float(r["tstar"]) if r["tstar"] != "nan" else None,
             r["plateau_lo"], r["plateau_hi"]] for r in csv.DictReader(open(Z / "stability_c1.csv"))]
    mov, blobs = movies()
    build("zigzag_page.html", "zigzag.html", {"cases": cases, "score": SCORE, "stab": stab, "synth": SYNTH,
                                               "movies": mov, "concl": CONCL, "quant": QUANT}, blobs)


if __name__ == "__main__":
    main()
