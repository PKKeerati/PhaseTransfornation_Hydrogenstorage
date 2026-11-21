# 06 — D1 metadata and structure check (items 1a, 1b for the zigzag-PH proposal)

D1 = `01_structure_phase_transition/soap.2.md.064.diff.extxyz`. This file is **byte-identical** (md5 `590e16d4…`)
to `05_md_size_energy/traj/soap.2.md.064.diff.extxyz`: Mano's plain-MD run, size 2 (512 Mg), H/Mg = 1.0.

## 1a. D1 settings (for proposal §A.1 / A.8)

| Item | Value | Source |
|---|---|---|
| Potential driving the MD | **NequIP** (`compiled.model.nequip.pth`, Mano), **not** the fine-tuned MACE | 05 README; LANTA `from_boss_to_rk/03_render/traj/plain_md/dump.2.md.064` → `pv914010-mlpmmc/mano/02_hydrogen/03_bulk/05_lammps_nequip/normal_md_2/064/` |
| MACE A3g4 | only re-scored the energies afterwards (03, 05) | 03 / 05 README |
| Engine | LAMMPS, `units metal`, `boundary p p p` | `from_boss_to_rk/03_render/lammps.inp` |
| Time step | 1 fs (`timestep 0.001`) | lammps.inp |
| Ensemble | `fix npt temp 650 650 1 aniso 1.0 1.0 1 couple none`: **Nosé–Hoover** thermostat and barostat (not Berendsen), τ_T = τ_P = 1 ps | lammps.inp ⚠ |
| Preparation | `box/relax iso` minimisation → velocities at 650 K (seed 112) → NVT 2.5 ps (τ_T 0.2 ps) → NPT | lammps.inp ⚠ |
| T, P | 650 K, 1 bar | lammps.inp |
| Saving | dump every 100 steps; extxyz keeps every 10th dump → **1 frame = 1000 steps = 1 ps**; 672 frames = 0–671 ps (walltime cut; input asks 1.5 ns) | lammps.inp, `1-gen-extxyz.py` (`STEP = 10`), 05 README |
| Full-rate dump (every 0.1 ps) | exists, in `pv914010` — **not readable by us**; ask Mano | LANTA symlink |
| Start structure | disordered Mg + H (CNA 0 % crystalline Mg at t = 0); how it was made is unknown (melt-quench?) | 05 README; ask Mano |
| SOAP | DScribe, species [Mg, H], r_cut 5.0 Å, n_max 8, l_max 6, periodic, `average="off"`, other parameters DScribe defaults (σ, rbf); DScribe version not recorded | `1-gen-extxyz.py` |
| SOAP references | Materials Project primitive cells, unrelaxed: hcp Mg a = 3.172, c = 5.141 Å; rutile MgH₂ a = 4.477, c = 2.993 Å; reference vector = first Mg of each cell | `03_render/crystal/*.vasp` |
| `dist_hcp`, `dist_rutile` | Euclidean distance between the unnormalised SOAP vector of each Mg and the reference Mg | `1-gen-extxyz.py` |
| `phase_id` | `NORM_MODE = 'diff'`: (d_hcp − d_rut)/(d_hcp + d_rut), H = 0 | `1-gen-extxyz.py` |

⚠ `lammps.inp` in the shared folder is the **metadynamics** input (it has `fix plumed`). The plain-MD input itself is
in `pv914010` and could not be read; the settings above assume the plain run used the same file without PLUMED.
Confirm with Mano.

**Corrections the proposal needs:** (i) D1 was driven by NequIP, not the fine-tuned MACE (abstract, §1.5, §A.1);
(ii) the D1 barostat is Nosé–Hoover in LAMMPS, not anisotropic Berendsen (§A.1; Berendsen belongs to the ASE MC/MD
protocol); (iii) the time axis is known: 1 frame = 1 ps, 671 ps in total (§7.1, §A.3, §B.2).

## 1b. Do the SOAP labels mean crystalline structure?

`check_d1_structure.py` (env `PEM`, 30 s). Per Mg and frame: H count within 2.6 Å, CNA of the Mg sublattice
(cutoff 3.9 Å, taken from 05 `classes/`), and number of H–Mg–H pairs with an angle ≥ 160° (rutile MgH₆ has 3).
SOAP labels use the 01 rule (5-frame average, nearer distance < 600). Outputs: `d1_structure.png`,
`d1_structure_timeseries.csv`, `d1_partial_rdf.csv`, and `soap.2.md.064.diff.struct.extxyz` (D1 plus per-atom columns
`cn_h`, `cna` (0 other, 1 hcp, 2 fcc, 3 bcc), `n_trans`; −1 for H).

Window means, as a fraction of all 512 Mg (from `d1_structure_timeseries.csv`):

| ps | SOAP "hcp" | …and CNA hcp/fcc | metal (≤ 1 H) CNA hcp/fcc | SOAP "rutile" | …and ≥ 2 trans H–Mg–H | hydride (≥ 4 H) ≥ 2 trans |
|---|---|---|---|---|---|---|
| 0–10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 |
| 40–60 | 0.25 | 0.00 | 0.00 | 0.22 | 0.05 | 0.08 |
| 100–150 | 0.34 | **0.00** | 0.00 | 0.32 | 0.06 | 0.09 |
| 150–200 | 0.35 | 0.12 | 0.13 | 0.32 | 0.06 | 0.09 |
| 200–245 | 0.35 | 0.18 | 0.19 | 0.33 | 0.07 | 0.10 |
| 245–270 | 0.35 | 0.17 | 0.18 | 0.32 | 0.10 | 0.13 |
| 270–300 | 0.35 | 0.09 | 0.10 | 0.34 | 0.15 | 0.19 |
| 300–345 | 0.35 | 0.05 | 0.06 | 0.34 | 0.16 | 0.21 |
| 600–672 | 0.35 | 0.08 | 0.08 (fcc 0.05) | 0.35 | 0.16 | 0.20 |

Findings:
1. **SOAP "hcp" is not crystalline Mg.** From 100 to 150 ps SOAP calls 34 % of Mg "hcp", and CNA finds none of them
   crystalline. SOAP "hcp" = "few H nearby" (it equals the ≤ 1-H count to within 0.1). Same failure as in 05.
2. **The metal crystallises late and suddenly:** CNA hcp first exceeds 5 % / 20 % of all Mg (9-frame mean) at
   165 / 185 ps. This crystallisation produces **no visible step in the MACE energy**.
3. **At 245–300 ps both sides change at once:** octahedral order in the hydride doubles (≥ 2 trans pairs: 0.10 →
   0.21 of Mg), at the same time as the 03 nematic S jump (0.04 → 0.19) and the 40 meV/atom energy drop. Meanwhile the
   metal slab **loses** CNA order (0.19 → 0.06, with some fcc appearing). So the event is not only grain alignment
   inside the hydride: the hydride gains local rutile geometry, and the metal slab partly disorders or
   reorients. The 05 README line "the 1.0 step lines up with crystallisation of the metal Mg" is **wrong** for
   2.md.064: the metal crystallises at 165–185 ps and loses order during the step.
4. **SOAP "rutile" mostly counts H, not rutile geometry:** 0.32 of Mg are SOAP "rutile" by 100 ps, but only 0.06
   pass the octahedral test. The proposal's cluster-growth milestones (10/50/100 Mg at 12/27/40 ps) therefore date
   H enrichment, not rutile nucleation.
5. **g(r) first minima** (Å; 0–10 / 300–345 / 600–672 ps): Mg–Mg 4.38 / 4.12 / 4.12; Mg–H 2.83 / 2.62 / 2.62;
   H–H 3.48 / 3.53 / 3.48. The proposal's 4.1 and 2.6 Å hold for the late frames; early frames are wider.

Caveats: single-frame CNA and a strict 160° test under-count at 650 K (thermal noise). The absolute fractions need a
reference: a perfect hcp Mg and a perfect rutile MgH₂ cell run at 650 K with the same potential [CALC NEEDED]. The
*timing* of the changes does not depend on that calibration.

## I / R / C

| Claim | I | R | C |
|---|---|---|---|
| D1 was driven by NequIP in LAMMPS NPT (Nosé–Hoover), 1 fs, 1 ps per frame | ✓ | Mano's lammps.inp + LANTA path | ✓ (md5 match, file checks) — plain-MD input not seen ⚠ |
| SOAP "hcp" ≠ crystalline Mg in D1 | ✓ | — | ✓ (CNA 0 % of SOAP-hcp Mg crystalline at 100–150 ps) |
| SOAP distance tracks the H count | ✓ | [REF NEEDED] | ✓ (here and 05) |
| Metal crystallises at 165–185 ps without an energy step | ? | — | ✓ (CNA); the energy is MACE re-scored, not NequIP ⚠ |
| 245–300 ps: hydride octahedral order doubles while metal loses CNA order | ✓ (hydride ordering releases energy) | — | ✓; absolute fractions [CALC NEEDED] (650 K references) |
| Cutoffs 4.1 / 2.6 Å valid for late frames | ✓ | proposal §7.2 | ✓ (partial g(r)) |
