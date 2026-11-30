"""/ — overview: what the project is, status of each analysis folder with its key number, the dashboard pages,
next steps, and a LANTA snapshot. Edit the lists below, then rebuild.
    python build_index.py      # -> site/public/index.html
"""
from common import build

FOLDERS = [
    ["01", "structure_phase_transition", "done", "D1 trajectory + SOAP phase movie",
     "Last 20 %: SOAP hcp 0.35 / rutile 0.35 / other 0.30; the Mg–H count gives 0.45 / 0.48 / 0.07 (lever rule 0.5 / 0.5).",
     "01_structure_phase_transition/"],
    ["02", "graph_laplacian_clustering", "done", "Spectral clustering of Mg (CN, SOAP, MACE features)",
     "CN feature: eigengap λ₃/λ₂ 11.7, split 0.499 / 0.501; the gap opens at 11–32 ps. The H-rich domain is one connected cluster from frame 0.",
     "02_graph_laplacian_clustering/"],
    ["03", "mace_descriptors", "done", "MACE embeddings + per-atom energies for every frame",
     "E falls by 108 meV/atom in two stages: 0–60 ps growth, then 245–300 ps (−40 meV/atom in the hydride, S 0.04 → 0.19).",
     "03_mace_descriptors/"],
    ["04", "descriptor_comparison", "done", "CN vs SOAP vs MACE under one rule",
     "Agreement CN–MACE 0.95, SOAP–MACE 0.77, CN–SOAP 0.74: MACE ≈ CN (local H count).",
     "04_descriptor_comparison/"],
    ["05", "md_size_energy", "open", "12 plain-MD runs: 2 sizes × 6 H loadings",
     "512-Mg cells crystallise, 1728-Mg cells stay liquid-like at 650 K. Size-3 runs at H/Mg 0.5 and 1.0 are not converged (drift −3.3, −12.4 meV/atom per 100 ps).",
     "05_md_size_energy/"],
    ["06", "d1_check", "done", "Proposal items 1a + 1b: D1 metadata, CNA / g(r) check (22 Nov)",
     "D1 = NequIP run. SOAP 'hcp' is not crystalline; the metal crystallises at 165–185 ps; at 245–300 ps the hydride octahedral order doubles while the metal loses CNA order.",
     "06_d1_check/"],
    ["07", "shared_runs", "open", "Group's MC-MD absorption / desorption runs (54–64 Mg) + 61 melting-point runs (22 Nov)",
     "Desorption = H leaves, then Mg crystallises 170–2,700 frames later. The 'oct ≈ 0.5, not rutile' hydride may be γ-like (γ reads 0.60 at 700 K, 08). Melting write-up pending.",
     "07_shared_runs/"],
    ["08", "pressure_tests", "open", "RK's barostat-pressure tests, a/d-h064 at 1, 100, 10⁴ bar + laamps 1 bar repeats (27 Nov)",
     "Same input, two paths: one 1 bar cell stays cubic and orders its hydride in a 3-ps switch (oct 0.13 → 0.33, −40 meV/atom); the laamps twin and 5 more become needles with disordered hydride (oct ≈ 0.07).",
     "08_pressure_tests/"],
    ["09", "soap_phase", "open", "SOAP phase classifier (thermal references) + MD movies of all 8 pressure runs (27 Nov)",
     "All 8 pressure runs labelled. Only the cubic a-h064 1 bar repeat forms α-MgH₂ (20 % of Mg, + γ 9 %); six needle cells keep a disordered hydride; at 10⁴ bar the ordered hydride is β/γ-like (4–8 %).",
     "09_soap_phase/"],
]

PAGES = [
    ["d1", "D1 viewer", "The proposal's test trajectory: 3D viewer coloured by SOAP / CNA / H count / octahedral test, linked to the structure, energy and S time series."],
    ["runs", "Size / H runs", "The 12 runs of 05: energy, hydride and crystalline-metal fractions vs time per size; final-frame viewer."],
    ["pressure", "Pressure tests", "08: 8 runs at H/Mg 1.0 (512 Mg, 700 K): energy, box aspect, octahedral / crystalline fractions vs time, snapshot viewer, 700 K reference values."],
    ["movie", "MD movie a-h064", "09: the four a-h064 runs (1 bar ×2, 100, 10⁴ bar); pick any two to play side by side, Mg coloured by SOAP phase or geometric labels."],
    ["movie-d", "MD movie d-h064", "09: the same for the four d-h064 runs, with a table of SOAP phase fractions for all 8 runs."],
    ["proposal", "Proposal tracker", "Nalinpat's zigzag-PH proposal: our requests and their status, corrections to send, D1 predictions vs data."],
]

FINDINGS = [
    ["SOAP distance labels track the local H count, not crystal structure.", "05 (liquid Mg is 100 % SOAP 'hcp-like'); 06 (0 % CNA-crystalline among SOAP-hcp Mg at 100–150 ps)."],
    ["All plain-MD runs start from disordered Mg; only the 512-Mg cells crystallise at 650 K.", "05 README: CNA, g(r), energy, volume."],
    ["D1 was driven by NequIP (LAMMPS Nosé–Hoover NPT, 1 fs, 1 frame = 1 ps), not by the fine-tuned MACE.", "06 §1a; LANTA from_boss_to_rk."],
    ["The cell elongation at 1 bar depends on the path taken, not on the barostat: identical inputs gave a needle and a cubic cell; only the cubic one ordered its hydride.", "08 (a-h064 1 bar vs laamps copy)."],
    ["SOAP trained on 700 K reference MD finds α-MgH₂ only in the cubic a-h064 1 bar run; 1 GPa gives β/γ-like hydride.", "09 soap_summary.csv (8 runs, 96.5 % held-out accuracy)."],
    ["At 700 K, CNA finds only about 55 % of a perfect Mg crystal and cannot separate hcp from fcc; the octahedral test reads α 0.89, β 0.76, γ 0.60.", "08 ref700.csv (22-md-only reference MD)."],
    ["The 245–300 ps energy drop happens together with hydride octahedral ordering and metal disordering.", "06 §1b; 03 energy_drop.csv."],
]

NEXT = [
    ["1c", "State-map labels (A) and (C) as extxyz columns for Nalinpat", "todo"],
    ["1d", "D1 MTK restart: largely answered by 08 (elongation is path-dependent at fixed settings); keep only as a check", "open"],
    ["ref", "Reference runs to calibrate CNA and the octahedral test: done at 700 K (08, 22-md-only); 650 K still missing for D1/05", "open"],
    ["08", "3–5 seeds of a-h064 at 1 bar: how often does the cubic, ordered path occur? (~25 GPU-h each, ask RK)", "todo"],
    ["48", "Analyse laamps's other 8 H/Mg runs (0.25–1.75, 3 ns) with the 08 labels; agree scope with RK first", "todo"],
    ["D2", "Pilot of runs from a metastable start (hcp Mg + H, x = 0.1–0.4, 700 K, ≥ 512 Mg) on the LANTA gpu partition", "todo"],
    ["Mano", "Plain-MD input, start-structure recipe, full-rate dump access", "open"],
    ["05", "Extend size-3 runs at H/Mg 0.5 and 1.0 until the energy stops drifting", "todo"],
]

LANTA = {
    "date": "27 Nov 2026",
    "lines": [
        "RK's pressure tests (0-test-pressures, 6 runs at 1, 100, 10⁴ bar) finished 18 Nov; 10⁶ bar not run. No kkaewkwa jobs queued.",
        "Last job: 6476326 (MACE energy re-scoring of the 12 runs, lt200205, 1 × A100, 17 min 44 s, 26 Oct).",
        "Dashboard redeployed 27 Nov (pages /pressure, /movie, /movie-d); Cloudflare Access still off.",
        "New jobs go to the gpu partition (gpu-limited was full: 141/141 nodes, about 1,470 jobs pending).",
    ],
}


def main():
    build("index_page.html", "index.html",
          {"folders": FOLDERS, "pages": PAGES, "findings": FINDINGS, "next": NEXT, "lanta": LANTA})


if __name__ == "__main__":
    main()
