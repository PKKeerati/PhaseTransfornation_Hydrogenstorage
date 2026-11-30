# 09 — SOAP phase labels + MD movie (27 Nov 2026)

**What.** Each Mg in all 8 runs of 08 (a/d-h064 at 1, 100, 10⁴ bar + laamps's 1 bar copies; 0–1000 ps, every frame)
gets a phase label from its SOAP vector. Viewers: dashboard pages `/movie` (a-h064) and `/movie-d` (d-h064)
(`dashboard/build_movie.py`, `movie_page.html`; open `dashboard/site/public/movie.html` / `movie-d.html` locally).

**Classifier** (`soap_phase.py train`, report in `refs_report.txt`). dscribe SOAP on Mg centres (species H, Mg; r_cut 5 Å,
n_max 8, l_max 6, σ 0.5 Å; periodic), unit-normalised → PCA 40 → kNN (k = 15), training balanced at 2,700 environments
per class. References are thermal MD, not perfect lattices:
- crystalline Mg (hcp + fcc cells merged), α / β / γ-MgH₂: `09_manuscript_rk/22-md-only`, 700 K, last 10 ps;
- liquid Mg: `09-melting-point` mace-mh-1 at 925 K (CNA cryst 0 at the end), last third.
hcp and fcc are merged because they cannot be told apart at 700 K (separate classes: 69 % of hcp read as fcc; CNA on the
same hcp cell also reads mostly fcc). "Unassigned" = mean distance to the 15 nearest training environments above the
99th percentile of the winning class's held-out distances. Held-out accuracy 96.5 % (alternate frames of the same runs, so
optimistic); the main error is 9 % of liquid read as crystalline; α/β/γ confusion 1–3 %.

**Apply** (`soap_phase.py apply OUT.npz DUMP STRIDE TMAX`) → `a-h064-P1_{repeat,laamps}.npz` (t, cell, wrapped positions,
label, nearest class, kNN distance). Geometric labels cached in `*.geo.npy`.

## Results (fraction of Mg, mean over 400–1000 ps; `soap_summary.csv`)
| Run | crystalline Mg | liquid Mg | α-MgH₂ | β-MgH₂ | γ-MgH₂ | unassigned | box aspect |
|---|---|---|---|---|---|---|---|
| a-h064, 1 bar, RK repeat (cubic) | 0.14 | 0.01 | **0.20** | 0.00 | 0.09 | 0.57 | 1.6 |
| a-h064, 1 bar, laamps (needle) | 0.30 | 0.02 | 0.00 | 0.00 | 0.01 | 0.68 | 13.0 |
| a-h064, 100 bar | 0.25 | 0.02 | 0.00 | 0.00 | 0.01 | 0.72 | 6.8 |
| a-h064, 10⁴ bar | 0.01 | 0.00 | 0.00 | **0.06** | **0.04** | 0.89 | 1.2 |
| d-h064, 1 bar, RK repeat | 0.24 | 0.04 | 0.00 | 0.00 | 0.01 | 0.71 | 5.3 |
| d-h064, 1 bar, laamps | 0.26 | 0.02 | 0.00 | 0.00 | 0.01 | 0.71 | 6.8 |
| d-h064, 100 bar | 0.22 | 0.04 | 0.00 | 0.00 | 0.00 | 0.73 | 5.1 |
| d-h064, 10⁴ bar | 0.14 | 0.00 | 0.01 | 0.01 | **0.08** | 0.75 | 2.2 |

1. **SOAP identifies the ordered hydride in the cubic run as mostly α (rutile), plus some γ** (α : γ ≈ 2 : 1). The
   geometric octahedral test could not separate them (08: oct/hyd 0.77, between γ 0.60 and α 0.89).
2. **The needle never forms α.** Its hydride stays unassigned (no reference matches: disordered hydride). It has
   *more* crystalline metal than the cubic run (0.29 vs 0.14).
3. In the cubic run at 500 ps the cell is layered: hydride slab (α + γ) | grey interface | crystalline Mg slab | grey
   interface. In the needle, hydride and metal sit in blocks along the long axis.
4. In the needle run, 12–21 % of the Mg are labelled liquid at 200–300 ps (2 % at 100 ps), before the metal crystallises (~300 ps):
   the metal passes through a liquid-like state.
5. **At 10⁴ bar (1 GPa) the ordered hydride is β/γ-like, not α** (a: β 0.06 + γ 0.04; d: γ 0.08). That fits the
   α → γ-MgH₂ transition reported at ~0.4 GPa [REF NEEDED]. The a-h064 10⁴ bar cell also keeps its metal disordered
   (crystalline 0.01, against 0.14–0.30 in every other run).
6. **All six needle cells look alike:** crystalline Mg 0.22–0.30 in one block, hydride unassigned (disordered), no α.
   The cubic a-h064 1 bar repeat is the only run with α-MgH₂.
7. **Agreement with geometry** (`soap_vs_geometry.csv`, all frames of all 8 runs): SOAP α → 90 % geometric octahedral; SOAP liquid →
   99 % CNA-disordered; SOAP crystalline → 41 % CNA-crystalline (CNA finds only ~55 % of a perfect crystal at 700 K).

## Caveats
- No reference for a disordered hydride, the Mg/MgH₂ interface or liquid Mg at 700 K: these are "unassigned" or only
  "-like" (nearest-phase mode in the viewer). The liquid reference is hotter (925 K) and from mace-mh-1, not gen3_dis.
- Single-frame labels at 700 K are noisy; no time averaging.
- RK's unpublished runs: the page is local only; agree with RK before sharing.

## I / R / C
| Claim | I | R | C |
|---|---|---|---|
| Cubic run's ordered hydride is mostly α-MgH₂ (+ γ) | ✓ | [REF NEEDED] (α is the stable polymorph at 1 bar) | ✓ SOAP kNN, 90 % geometric-octahedral |
| Needle hydride matches no polymorph | ✓ | — | ✓ unassigned 68–73 %, 6 runs |
| 1 GPa gives β/γ-like hydride, not α | ✓ | [REF NEEDED] (α → γ at ~0.4 GPa) | ✓ 2 runs, 4–8 % of Mg ⚠ small |
| Needle metal goes through a liquid-like state before crystallising | ✓ | [REF NEEDED] | ✓ liquid 12–21 % at 200–300 ps; reference 925 K ⚠ |
| SOAP labels agree with geometry | ✓ | — | ✓ soap_vs_geometry.csv |
