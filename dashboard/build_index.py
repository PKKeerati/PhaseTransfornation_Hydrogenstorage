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
]

PAGES = [
    ["d1", "D1 viewer", "The proposal's test trajectory: 3D viewer coloured by SOAP / CNA / H count / octahedral test, linked to the structure, energy and S time series."],
    ["runs", "Size / H runs", "The 12 runs of 05: energy, hydride and crystalline-metal fractions vs time per size; final-frame viewer."],
    ["proposal", "Proposal tracker", "Nalinpat's zigzag-PH proposal: our requests and their status, corrections to send, D1 predictions vs data."],
]

FINDINGS = [
    ["SOAP distance labels track the local H count, not crystal structure.", "05 (liquid Mg is 100 % SOAP 'hcp-like'); 06 (0 % CNA-crystalline among SOAP-hcp Mg at 100–150 ps)."],
    ["All plain-MD runs start from disordered Mg; only the 512-Mg cells crystallise at 650 K.", "05 README: CNA, g(r), energy, volume."],
    ["D1 was driven by NequIP (LAMMPS Nosé–Hoover NPT, 1 fs, 1 frame = 1 ps), not by the fine-tuned MACE.", "06 §1a; LANTA from_boss_to_rk."],
    ["The 245–300 ps energy drop happens together with hydride octahedral ordering and metal disordering.", "06 §1b; 03 energy_drop.csv."],
]

NEXT = [
    ["1c", "State-map labels (A) and (C) as extxyz columns for Nalinpat", "todo"],
    ["1d", "D1 restart from about frame 50 with an MTK barostat (is the x-stretch real?)", "todo"],
    ["ref", "650 K reference runs of perfect hcp and rutile, to calibrate CNA and the octahedral test", "todo"],
    ["D2", "Pilot of runs from a metastable start (hcp Mg + H, x = 0.1–0.4, 700 K, ≥ 512 Mg) on the LANTA gpu partition", "todo"],
    ["Mano", "Plain-MD input, start-structure recipe, full-rate dump access", "open"],
    ["05", "Extend size-3 runs at H/Mg 0.5 and 1.0 until the energy stops drifting", "todo"],
]

LANTA = {
    "date": "22 Nov 2026",
    "lines": [
        "No jobs for this project are running or queued.",
        "Last job: 6476326 (MACE energy re-scoring of the 12 runs, lt200205, 1 × A100, 17 min 44 s, 26 Oct).",
        "New jobs go to the gpu partition (gpu-limited was full: 141/141 nodes, about 1,470 jobs pending).",
    ],
}


def main():
    build("index_page.html", "index.html",
          {"folders": FOLDERS, "pages": PAGES, "findings": FINDINGS, "next": NEXT, "lanta": LANTA})


if __name__ == "__main__":
    main()
