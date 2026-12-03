"""/proposal — tracker for Nalinpat Ponoi's zigzag-persistent-homology proposal (Nov 2026 revision, `proposal (1).pdf`):
what we were asked for, its status, corrections to send, how the pre-registered D1 predictions look against our data,
and the questions for Mano. Edit the lists below, then rebuild.
    python build_proposal.py     # -> site/public/proposal.html
"""
from common import build

PROPOSAL = {
    "title": "Zigzag persistent homology as a nucleation-time measure for MD trajectories",
    "who": "Nalinpat Ponoi (Mathematics, Mahidol) with Keerati Keeratikarn",
    "version": "Research proposal, November 2026 (revised after reading this repository, cloned 1 Nov)",
    "gist": [
        "The per-atom labels (SOAP, CNA, H count …) are the input; the method adds how to turn them into one onset time.",
        "Spectral counting and fixed-radius PH both give β₀ of the bond graph at one scale (Cor. 4.6), and that number cannot see a condensed phase forming.",
        "The frame-wise phase complexes form a zigzag diagram K_t → K_t ∪ K_t+1 ← K_t+1. Its H₀ splits into intervals, i.e. lineages of target-phase clusters (Gabriel's theorem).",
        "t*(ϑ) = birth of the first lineage that lasts at least ϑ frames, with ϑ taken from the plateau of the number of surviving lineages.",
        "Three state maps on D1: (A) composition, (B) local rutile order, (C) grain orientation. Each has a prediction stated in advance (§7.8c).",
    ],
    "data": [["D1", "available", "soap.2.md.064: Mg₅₁₂H₅₁₂, random start, 672 frames; a test case with no barrier"],
             ["D2", "us, to make", "Runs from a metastable crystalline start: ≥ 512 Mg, 600/700/800 K, ≥ 3 seeds, frames every 100–500 steps, logs kept"],
             ["D3", "Nalinpat", "Lennard-Jones supercooled liquid, about 10⁴ atoms (LAMMPS)"]],
    "plan": [["Month 0", "Data request: D2 specification, D1 metadata"],
             ["1–3", "Theory proofs, synthetic data, D1 with state maps A/B/C (gate: synthetic onsets within ±2 frames; D1 predictions hold or are understood)"],
             ["4–7", "LJ benchmark, (d_cut, ϑ) stability maps, GMM split"],
             ["8–12", "D2 nucleation statistics, H₁ zigzag, committor (gate: p_B(t*) in [0.35, 0.65])"],
             ["13–16", "Paper and Python package"]],
}

# status: done | open | todo | run
REQUESTS = [
    ["1a", "D1 metadata (time step, T, barostat, SOAP settings)", "Keerati", "done", "22 Nov",
     "NequIP, LAMMPS NPT Nosé–Hoover aniso, 650 K, 1 bar, 1 fs, 1 frame = 1 ps (0–671 ps); SOAP DScribe r_cut 5 Å, n 8, l 6, MP references. To confirm with Mano: the plain-MD input itself (in pv914010) and how the start structure was made.",
     "06_d1_check/README.md §1a"],
    ["1b", "CNA / g(r) check of the SOAP labels on D1", "Keerati", "done", "22 Nov",
     "SOAP 'hcp' ≠ crystalline (0 % CNA-crystalline at 100–150 ps); metal crystallises at 165–185 ps; at 245–300 ps the hydride's octahedral order doubles while the metal loses CNA order. Per-atom columns delivered in soap.2.md.064.diff.struct.extxyz.",
     "06_d1_check/README.md §1b; /d1"],
    ["1c", "Per-atom labels for state maps (A) composition and (C) chain director", "Keerati", "open", "",
     "(A): cn_h is in the struct.extxyz. (C1) directors computed in 10_zigzag/director.py (d1_dir.npz); export as extxyz columns still to do.", "10_zigzag/"],
    ["zz", "First zigzag-H₀ run: synthetic check, D1 predictions A/B/C, pressure runs", "Keerati", "done", "3 Dec",
     "Union-find lineages (not yet exact zigzag). See /zigzag and the deck 10_zigzag/zigzag_first_results.pptx; to discuss on 4 Dec.", "10_zigzag/README.md"],
    ["1d", "Is the twofold box stretch along x real? Restart from about frame 50 with an MTK barostat", "Keerati", "todo", "",
     "D1 used Nosé–Hoover, not Berendsen. In the parent project the gen3_dis runs elongate under both LAMMPS NH and ASE Berendsen (PROGRESS_UPDATE, 17 Nov), so the stretch is probably not a barostat artefact. A D1-specific test is still open.",
     "Hydrogen_Storage-/PROGRESS_UPDATE.md"],
    ["ref", "650 K reference runs of perfect hcp Mg and rutile MgH₂ (calibrate the CNA and octahedral fractions)", "Keerati", "todo", "", "[CALC NEEDED] for the absolute fractions in 1b.", "—"],
    ["full", "Full-rate D1 dump (every 0.1 ps)", "Mano", "open", "", "The file exists at pv914010-mlpmmc/mano/…/normal_md_2/064/dump.meta; we have no read access.", "LANTA symlink"],
    ["D2p", "D2 pilot: hcp Mg with H at x = 0.1–0.4, 700 K, 1 seed, about 1 ns, ≥ 512 Mg", "Keerati", "todo", "",
     "Find the x where rutile appears after a quiet induction period. Without that window there is no nucleation to measure. Submit to the gpu partition.", "—"],
    ["D2", "D2 production: 600/700/800 K × ≥ 3 seeds, frames every 200 steps, thermo logs", "Keerati", "todo", "", "After the pilot.", "—"],
    ["comm", "Committor shooting (≥ 20 short runs) from t*", "Keerati + Nalinpat", "todo", "", "Months 8–12, on D2.", "proposal §7.8f"],
    ["D3", "Lennard-Jones benchmark", "Nalinpat", "todo", "", "Theirs.", "proposal §7.1"],
]

CORRECTIONS = [
    ["Abstract, §1.5, §A.1", "D1 was produced with a fine-tuned MACE potential.", "D1 was driven by NequIP (Mano). MACE A3g4 only re-scored the energies (03).", "done"],
    ["§A.1", "The D1 barostat is anisotropic Berendsen.", "LAMMPS fix npt (Nosé–Hoover), aniso, couple none, τ_T = τ_P = 1 ps. Berendsen belongs to the ASE MC/MD protocol.", "done"],
    ["§7.1, §A.3, §B.2", "The time step is not recorded.", "1 fs; 1 frame = 1000 steps = 1 ps; 0–671 ps.", "done"],
    ["§1.6, §7.8c (B)", "Rutile clusters reach 10/50/100 Mg at 12/27/40k steps.", "SOAP 'rutile' tracks the H count: only 6 % of Mg pass the octahedral test at 100 ps (vs 32 % SOAP 'rutile'). These milestones date H enrichment, not rutile order. Use an angle-based state map for (B).", "done"],
    ["§1.6", "An hcp Mg slab forms.", "The metal is CNA-disordered until 165 ps and only 6–8 % of Mg are CNA hcp/fcc after 300 ps (single frame).", "done"],
    ["§1.6, (C)", "The 245–300k event is orientational coarsening inside the hydride.", "At the same time the hydride's octahedral order doubles (0.10 → 0.21 of Mg) and the metal slab loses CNA order (0.19 → 0.06). Track it with (B, octahedral) and metal-CNA state maps as well.", "done"],
    ["§1.2", "'H is fast, Mg is slow' (Mg MSD 153 Å²).", "153 Å² is about 12 Å RMS and includes the early demixing from a random start. Check the MSD after 300 ps before using Mg as the slow variable.", "todo"],
]

PREDICTIONS = [
    ["(A) composition", "One lineage born at t = 0 and surviving to T; no induction",
     "Zigzag (10): one lineage 0–671 ps, β₀ = 1 from ϑ = 2, same at r_P ± 0.2 Å. As predicted.", "ok"],
    ["(B) local order", "First long-lived lineage at 8–15k steps; growth with no quiet period",
     "Zigzag (10): SOAP label t* = 9.5 ps (as predicted); octahedral label t* = 242.5 ps after ~10 transient clusters. The prediction must name the label.", "flag"],
    ["(C) orientation", "Many short bars for about 200k steps, then one lineage born at 245–270k that survives",
     "Zigzag (10): no onset at r_P 3.25 Å; t* = 242.5–253.5 ps for θ₀ ≥ 25°, r_P ≥ 3.45 Å. Octahedral (B) also has a late survivor, so (C) is not the only one.", "flag"],
]

QUESTIONS_MANO = [
    "The plain-MD LAMMPS input for normal_md_2 (is it lammps.inp without fix plumed?)",
    "How the disordered start structures were made (melt-quench? at what T?)",
    "Read access to the full-rate dumps in pv914010 (every 0.1 ps)",
    "Is there any run that starts from crystalline hcp Mg plus H (a ready-made D2 candidate)?",
]


def main():
    build("proposal_page.html", "proposal.html",
          {"p": PROPOSAL, "req": REQUESTS, "corr": CORRECTIONS, "pred": PREDICTIONS, "qm": QUESTIONS_MANO})


if __name__ == "__main__":
    main()
