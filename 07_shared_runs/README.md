# 07 — Phase transformation in the group's shared MC-MD / MD runs (first pass, 22 Nov 2026)

Source: `Hydrogen_Storage-/08_lanta_shared/` (mirror of `/project/lt200205-energy/`, pulled 22 Nov; **download still
running** at the time of this analysis: `FT-MCMD-test/` attempts 02–16 and most `input.py` / `mc_summary.csv` files
were not yet local). Trajectories are **thinned** (≤ 301 frames, `frame=` = original index); MC-MD frames are MC-MD
cycles/steps, not physical time.

Scripts: `survey.py` → `survey.csv` (all thinned trajectories: atoms, H first/last/max); `analyse_structure.py` →
`abs.csv`, `des.csv`, `melt.csv`. Per Mg and frame, the same labels as 06 (H within 2.6 Å; ≥ 2 H–Mg–H pairs at ≥ 160°;
CNA of the Mg sublattice at 3.9 Å). **CNA is image-aware** (neighbours keyed by index + integer image shift); the
index-only CNA used in 05/06 fails in cells narrower than ~3 × 3.9 Å (gave 0 % hcp for perfect 3×3×3 hcp Mg) but is
safe for D1 / 05 (narrowest cell side ≥ 16 Å). Checked: perfect hcp 2×2×2 … 6×6×4 → 100 % hcp, fcc → 100 % fcc,
rattled hcp (0.1 Å) → 100 %, perfect rutile frame → hyd 1.00, mean CN 5.98.

## What is there (survey)
- **All MC-MD cells are small:** absorption 54 Mg (3×3×3 hcp), desorption 64 Mg (rutile 2×4×2, 128 H). Far below the
  ≥ 512 Mg the zigzag-PH proposal asks for D2, and too small for nucleation statistics (the periodic box is the
  "nucleus"). They are useful for the **sequence** of structural events.
- pretrained mace-mh-1 absorption at 1 bar (`11/macemh1-1bar`, 100–900 K): **no uptake** (≤ 2 H in 54 Mg).

## Absorption (54 Mg, hcp start)
H/Mg at which: metal Mg (< 2 H, CNA hcp/fcc) first < 0.1 of all Mg | hydride Mg (≥ 5 H) first > 0.5 | octahedral Mg first > 0.25 (7-frame mean)

| Run | metal-cryst < 0.1 | hyd > 0.5 | oct > 0.25 | final H/Mg, hyd, oct |
|---|---|---|---|---|
| MatterSim 1 bar 100 K | 1.13 | 1.19 | 1.19 | 1.83, 1.00, 0.81 |
| MatterSim 200 K | 1.02 | 1.31 | 1.22 | 1.85, 0.95, 0.51 |
| MatterSim 300 K | 0.87 | 1.28 | 1.22 | 1.46, 0.60, 0.20 |
| MatterSim 400–900 K | – | – | – | 0.20–0.43, ≤ 0.04, 0 (H in solution only) |
| FT01 run-0-10 (180-20) | 1.81 | 1.41 | 1.41 | 2.00, 1.00, 0.97 |
| FT01 run-0-10 (stagetwo) | 1.80 | 1.50 | 1.50 | 2.00, 1.00, 0.99 |
| FT01 run-0-11 / 0-12 (180-20) | 1.65 / 1.69 | 1.11 | 1.11 | 1.94–1.96, 1.00, 0.52–0.54 |
| FT01 run-0-00 (stagetwo) | 0.00 | – | – | 1.69, 0.04, 0.00 ⚠ H taken up but no MgH₆ |

1. **Two routes.** MatterSim (100–300 K): the hcp order is lost first (metal-cryst < 0.1 at H/Mg 0.9–1.1, while
   < 50 % of Mg are hydride → a disordered MgHₓ intermediate), then hydride and octahedra appear together at
   H/Mg 1.2–1.3. Fine-tuned MACE (FT01): hydride Mg > 50 % already at H/Mg 1.1–1.5 **while crystalline metal Mg
   survives** to H/Mg 1.65–1.8 → hydride grows inside/next to crystalline hcp (coexistence), closer to nucleation and
   growth.
2. **Octahedral order ≠ hydride.** Several runs end with every Mg at ≥ 5 H but only ~50 % octahedral (run-0-11, 0-12,
   MatterSim 200 K): a dense but not rutile-ordered hydride. Only run-0-10 reaches rutile-like order (oct 0.97–0.99).
   **Correction (08, 27 Nov):** the octahedral test does not single out rutile. At 700 K the reference cells read α 0.89,
   β 0.76, γ 0.60 (`08_pressure_tests/ref700.csv`), so oct ≈ 0.5 may be a γ-like (or β-like) hydride, not a disordered
   one. Telling them apart needs a polymorph-specific test (e.g. Mg–Mg CNA of the hydride, or q4/q6) [CALC NEEDED].
3. **MatterSim ≥ 400 K stops at H/Mg 0.2–0.4 with no hydride Mg**: a supersaturated solid solution — exactly the
   metastable starting state D2 needs, if a model that also forms the hydride holds it there. [CALC NEEDED: is this
   real for the fine-tuned model?]

## Desorption (64 Mg, rutile MgH₂ start, 700 K unless noted)
| Run | H gone (H/Mg < 0.05) at frame | metal-cryst > 0.3 at frame | max cryst after | end hcp |
|---|---|---|---|---|
| gen1 (24_mh_gen1) μ −4.00 | 15 340 | 16 913 | 0.68 | 0.33 |
| gen1 μ −4.10 | 9 516 | never (to 118 950) | 0.00 | 0.00 |
| mace-mh-1 μ −4.25 | 1 967 | 4 633 | 0.63 | 0.23 |
| mace-mh-1 μ −4.30 | 1 633 | 2 467 | 0.68 | 0.61 |
| mace-mh-1 μ −4.35 | 1 067 | 1 633 | 0.62 | 0.56 |
| mace-mh-1 μ −4.40 | 767 | 933 | 0.70 | 0.14 |
| mace-mh-1 1 bar, 1000 / 1200 / 1500 K | 6 667 / 1 400 / 833 | never | ≤ 0.09 | 0 (above Mg melting) |

4. **Desorption is two-step: H leaves, then the Mg crystallises after a delay.** The Mg left behind is disordered;
   hcp appears 170–2 700 frames later at 700 K, or not at all (gen1 μ −4.10 stays disordered for > 100 k frames).
   A variable waiting time before crystallisation = the nucleation-like signature, here for **Mg** from disordered Mg,
   the same process as the 165–185 ps metal crystallisation in D1 and the 512-vs-1728 size effect in 05.
5. At ≥ 1000 K the Mg stays disordered (above the melting point), as expected.

## Caveats
- 54–64 Mg with periodic boundaries: crystallisation and hydride formation are forced to be commensurate with the box;
  waiting times are single events, no statistics.
- Frames are MC-MD steps; without `input.py` / `mc_summary.csv` (still downloading) the frame → cycle → time mapping
  and the run conditions of FT01 are not known.
- Single-frame CNA at 700 K under-counts crystalline Mg. **Measured (08):** perfect hcp / fcc Mg at 700 K reads
  0.57 ± 0.16 / 0.52 ± 0.10 crystalline, and hcp Mg is labelled mostly fcc, so divide by ~0.55 and do not trust the
  hcp/fcc split at 700 K. The 650 K reference (for D1 / 05) is still missing.

## I / R / C
| Claim | I | R | C |
|---|---|---|---|
| MC-MD cells are 54 / 64 Mg | — | 08_lanta_shared README | ✓ survey.csv |
| MatterSim absorption passes through disordered MgHₓ; FT MACE keeps hcp next to hydride | ✓ | [REF NEEDED] (exp.: Mg(0001)∥MgH₂(110) orientation relation, i.e. hydride grows in crystalline Mg) | ✓ abs.csv |
| Desorption: H loss then delayed Mg crystallisation | ✓ | [REF NEEDED] | ✓ des.csv, 6 runs at 700 K |
| Dense hydride without rutile order in several runs (may be γ-like, see correction) | ✓ | — | ✓ (oct ≈ 0.5; γ ref 0.60) |
