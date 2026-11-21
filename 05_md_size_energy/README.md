# 05 — Energy drop vs H loading and cell size (plain MD, 12 runs)

Mano's plain-MD runs at two cell sizes and six H loadings
(LANTA `/project/lt200362-hydrog/share/from_boss_to_rk/render/output_try_md_on_medium_and_large_size/`),
re-scored with the fine-tuned MACE model (A3 gen-4) and analysed for phase separation and crystallisation.

## The runs

| | size 2 | size 3 |
|---|---|---|
| Mg | 512 | 1728 |
| H/Mg | 0.016, 0.25, 0.5, 1.0, 1.5, 2.0 (file suffix 001…128 = H per 8 Mg) | same |
| length | 1500 → 384 ps (shorter with more H) | 748 → 114 ps |

- MD: **NequIP** potential (`for_RK/compiled.model.nequip.pth`), 650 K, 1 bar, NPT `aniso couple none`, 1 fs,
  dump every 100 steps; the extxyz keeps every 10th dump → **1 frame = 1 ps**. Only 2.md.001 reaches the 1.5 ns in
  `lammps.inp`; the others look cut by walltime.
- SOAP columns from `render/1-gen-extxyz.py`: r_cut 5 Å, n 8, l 6, unnormalised; `phase_id` = (d_hcp − d_rut)/(d_hcp + d_rut).
- Energies here are **MACE energies of NequIP configurations**, not the energies that drove the dynamics.

## Method

1. `mace_energy_eval.py` (+ `mace_energy_eval.sh`, LANTA GPU): one MACE forward pass per frame, no forces, head
   `Default`, float32 → `results/<run>.mace.npz` (energy, node_energy, volume, cell, timestep, phase_id).
   Job 6476326 (`-A lt200205`, 1 × A100), 17 min 44 s for all 12 runs. Float64 runs out of memory at 5184 atoms on a
   40 GB A100. Float32 reproduces the earlier CPU run of 2.md.064 (03) to ≤ 1.7 meV total. cuEquivariance was **not**
   enabled (`enable_cueq=False`, the default).
2. `analyse_energy.py` → `energy_vs_time.png`, `mixing_energy.png`, `energy_summary.csv`:
   drop = ⟨E/atom⟩ first 10 ps − ⟨E/atom⟩ last 30 %; drift = slope over the last 30 %;
   ΔE_mix per Mg relative to the H/Mg 0.016 and 2.0 runs of the same size.
3. `analyse_mg_reference.py` → `mg_reference.png`, `mg_reference_rdf.png`, `mg_reference.csv`: box, volume,
   common-neighbour analysis (CNA, cutoff 3.9 Å), H–H distance and Mg–Mg g(r) of the two near-pure-Mg runs.
4. `compute_group_classes.py` → `classes/<run>.cls.npz`: per Mg and frame, H count within 2.6 Å and CNA label.
5. `plot_group_movie.py SIZE [--colour soap]` → `group_{512,1728}Mg[_soap].mp4`. Classes (9-frame average):
   hydride (≥ 5 H), interface (2–4 H), metal crystalline (< 2 H and CNA hcp/fcc), metal disordered.

## Results

| H/Mg | drop 512 / 1728 (meV/atom) | drift at end (meV/atom per 100 ps) | hydride Mg, end | crystalline metal Mg, end |
|---|---|---|---|---|
| 0.016 | **45** / **0** | −0.1 / −0.2 | 0 / 0 | **0.84 / 0.00** |
| 0.25 | 30 / 34 | −0.6 / −0.9 | 0.05 / 0.08 | 0.71 / 0.01 |
| 0.5 | 80 / 53 | +0.2 / **−3.3** | 0.19 / 0.20 | 0.38 / 0.00 |
| 1.0 | 98 / 51 | −0.5 / **−12.4** | 0.46 / 0.47 | 0.24 / 0.00 |
| 1.5 | 48 / 46 | **−2.1** / −1.3 | 0.70 / 0.69 | 0.15 / 0.14 |
| 2.0 | 1 / −1 | +0.1 / −1.4 | 1 / 1 | 0 / 0 |

- **Both sizes start from disordered (liquid-like) Mg.** CNA finds 0 % crystalline Mg at t = 0 in both near-pure-Mg runs;
  g(r) has a liquid-like second shell.
- **Size 2 crystallises, size 3 does not.** In 2.md.001 the energy (−45 meV/atom), volume (24.37 → 23.69 Å³/Mg), box
  shape and CNA (0 → 37 % hcp + 5 % fcc) all jump together at ~75 ps. 3.md.001 stays disordered for all 748 ps, with a
  wandering box (no shear resistance) — a supercooled liquid/glass at 650 K (Mg melts at 923 K).
- **H separates the same way at both sizes:** the hydride fraction agrees within 0.01–0.03 at every loading. At 1728 Mg
  the hydride forms a droplet (0.25), a band (0.5) or a slab (1.0); its lattice is not visibly ordered below H/Mg 1.5
  (not yet measured).
- **So the drop has two parts:** H separation (both sizes, ~35–55 meV/atom) plus Mg crystallisation (size 2 only).
  The size-2 delayed steps line up with crystallisation of the metal Mg at ~75 ps (0.016) and ~200 ps (0.5).
  **Corrected 2026-11-22 (06_d1_check):** at 1.0 the metal crystallises at 165–185 ps without an energy step. The
  ~280 ps step (the 03 grain-alignment drop) comes with hydride octahedral ordering, and the metal *loses* CNA order then.
- **ΔE_mix > 0 at every intermediate loading** (60–170 meV/Mg): a uniform MgH_x costs energy relative to Mg + MgH₂.
  These numbers are **not** comparable between sizes yet: the size-3 Mg reference is liquid (~55 meV/Mg above the
  size-2 crystal), and the size-3 runs at 0.5 and 1.0 have not stopped drifting.
- **SOAP diff score ≠ structure.** It calls liquid Mg 100 % "hcp-like"; it tracks the local H content. Compare
  `group_1728Mg.mp4` with `group_1728Mg_soap.mp4`.
- No H₂ in any checked run (shortest H–H ≥ 2.3 Å in the near-pure-Mg runs).

## Open

1. Size-3 runs at H/Mg 0.5 and 1.0 need to run until the energy stops drifting (MD by Keerati / Mano).
2. A crystalline Mg reference: a short 650 K run from perfect hcp, or the size-2 end state.
3. Crystallinity of the hydride (a rutile-specific order parameter, e.g. the chain order S from 03).
4. How were the starting structures made (melt-quench)? Ask Mano.
5. MACE vs NequIP energies on a few frames, to check that both potentials see the same drops.

## Files

| file | what |
|---|---|
| `mace_energy_eval.py`, `mace_energy_eval.sh` | MACE energies on GPU (LANTA work dir `/project/lt200205-energy/mgh2-mlip-valid/13-md-size-energy/`) |
| `results/*.mace.npz` | 12 runs, energy + node energy per frame (`results_f64/` on LANTA: 2.md.128 in float64) |
| `analyse_energy.py` | → `energy_vs_time.png`, `mixing_energy.png`, `energy_summary.csv` |
| `analyse_mg_reference.py` | → `mg_reference.png`, `mg_reference_rdf.png`, `mg_reference.csv` |
| `compute_group_classes.py` | → `classes/*.cls.npz` (H count + CNA per Mg per frame) |
| `plot_group_movie.py` | → `group_512Mg.mp4` (52 MB), `group_1728Mg.mp4` (24 MB), `*_soap.mp4` (same layout, SOAP colouring) |
| `traj/` | the 12 extxyz files (≈ 1 GB, copied from LANTA) |

## Run

```bash
# LANTA
cd /project/lt200205-energy/mgh2-mlip-valid/13-md-size-energy && sbatch -A lt200205 mace_energy_eval.sh
# local, conda env PEM
python analyse_energy.py && python analyse_mg_reference.py
python compute_group_classes.py && python plot_group_movie.py 2 && python plot_group_movie.py 3 --colour soap
```
