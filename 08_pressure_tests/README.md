# 08 — Barostat-pressure tests at H/Mg 1.0 (27 Nov 2026)

**Data.** RK's `0-test-pressures` (LANTA `/project/lt200205-energy/kkaewkwa/hstorage/48-Hconc-nucleate/0-test-pressures/`,
copied without restarts to `Hydrogen_Storage-/08_lanta_shared/kkaewkwa/hstorage/48-Hconc-nucleate/0-test-pressures/`):
{a-h064, d-h064} × P = 1, 100, 10⁴ bar, 1 ns each. Added for comparison: laamps's a-h064 / d-h064 at 1 bar, 3 ns
(`Hydrogen_Storage-/09_manuscript_rk/48-Hconc-nucleate/results/3-attempt-laamps/`).
All runs: 512 Mg + 512 H, gen3_dis MACE (float64 ML-IAP), LAMMPS `fix npt aniso`, Nosé–Hoover, 700 K, Tdamp 0.1 ps,
Pdamp 1 ps, 1 fs, 1 frame = 1 ps. The starts are 36's GCMC frames (a: absorption at 1000 bar, d: desorption at 1e-5 bar)
tiled 2 × 2 × 2. N is fixed and P is the barostat pressure, not an H₂ chemical potential. The 1 bar test runs repeat
laamps's runs with the same start, seed and settings; they differ only through GPU non-determinism (RK's readme). 10⁶ bar
was not run. One seed per setting.

**Scripts.**
- `analyse_lammps.py OUT.csv STRIDE RUNDIR…` writes per-frame labels to `parts/<run>.csv` (every frame). It uses the
  07 labels (`07_shared_runs/analyse_structure.py`, image-aware CNA): hyd (≥ 5 H within 2.6 Å), oct (≥ 2 H–Mg–H pairs
  at ≥ 160°), metal (< 2 H), cryst (metal + CNA hcp/fcc at 3.9 Å), hcp, fcc. It adds `mixed` (Mg–Mg bonds from hydride
  to metal Mg, per Mg; an interface proxy), box a, b, c, and E_pot per atom from `md.csv`.
- `ref700.py` → `ref700.csv`: the same labels on the 700 K reference MD of `09_manuscript_rk/22-md-only` (last 10 ps,
  every 10th frame).
- Dashboard page `/pressure` (`dashboard/build_pressure.py`).

## 700 K reference values (`ref700.csv`)
| Cell | hyd | oct | cryst | hcp | fcc |
|---|---|---|---|---|---|
| hcp Mg (54) | 0 | 0 | 0.57 ± 0.16 | 0.19 | 0.38 |
| fcc Mg (108) | 0 | 0 | 0.52 ± 0.10 | 0 | 0.52 |
| bcc Mg (54) | 0 | 0 | 0.51 ± 0.17 | 0.34 | 0.16 |
| α-MgH₂ (54) | 1.00 | 0.89 ± 0.05 | 0 | 0 | 0 |
| β-MgH₂ (108) | 1.00 | 0.76 ± 0.05 | 0 | 0 | 0.30 |
| γ-MgH₂ (108) | 1.00 | 0.60 ± 0.04 | 0 | 0 | 0 |

- At 700 K single-frame CNA finds about 55 % of a perfect Mg crystal. Divide `cryst` by ~0.55. The hcp/fcc split is
  not usable (the hcp cell reads mostly fcc; the bcc cell reads close-packed, probably transformed).
- The octahedral test does not single out rutile: γ reads 0.60. This corrects 07 finding 2 (see the 07 README).

## Results (end = mean over the last 100 ps)
| Run | length | box at end (Å) | aspect | E start → end (meV/atom) | hyd | oct | oct/hyd | cryst | mixed |
|---|---|---|---|---|---|---|---|---|---|
| a-h064, 1 bar | 1 ns | 22.1 × 32.0 × 20.6 | 1.6 | −2336 → **−2434** | 0.44 | **0.33** | **0.77** | 0.14 | 0.05 |
| a-h064, 1 bar (laamps) | 3 ns | 9.9 × 12.7 × 133.3 | 13.5 | −2335 → −2386 | 0.40 | 0.06 | 0.14 | 0.19 | 0.02 |
| a-h064, 100 bar | 1 ns | 13.0 × 88.8 × 13.7 | 6.8 | −2336 → −2389 | 0.44 | 0.07 | 0.16 | 0.19 | 0.03 |
| a-h064, 10⁴ bar | 1 ns | 23.1 × 26.7 × 22.4 | 1.2 | −2337 → −2388 | 0.43 | 0.12 | 0.27 | 0.13 | 0.21 |
| d-h064, 1 bar | 1 ns | 74.8 × 14.2 × 15.1 | 5.3 | −2338 → −2383 | 0.43 | 0.07 | 0.15 | 0.12 | 0.03 |
| d-h064, 1 bar (laamps) | 3 ns | 98.8 × 12.4 × 13.0 | 8.0 | −2339 → −2390 | 0.43 | 0.07 | 0.16 | 0.21 | 0.03 |
| d-h064, 100 bar | 1 ns | 71.6 × 15.9 × 14.1 | 5.1 | −2340 → −2380 | 0.42 | 0.07 | 0.16 | 0.10 | 0.03 |
| d-h064, 10⁴ bar | 1 ns | 18.8 × 40.1 × 18.9 | 2.1 | −2351 → −2399 | 0.45 | 0.11 | 0.23 | 0.16 | 0.07 |

1. **All starts are disordered.** Frame 0: cryst 0.02–0.05, oct 0.03–0.08, hyd 0.31–0.35. As in 05 and D1, these are
   not runs from a crystalline (metastable) Mg + H start.
2. **The cell shape is set by chance.** Identical a-h064 1 bar inputs: laamps's copy is a needle by 200–400 ps
   (10 × 13 × 127 Å), the repeat stays at 22 × 32 × 21 Å. Six of eight cells become needles (aspect 5–13) within
   50–200 ps. This answers the §6 question in the main README ("is the stretch physical or a barostat effect?"): it is
   neither a fixed barostat artefact nor a fixed property. With Nosé–Hoover aniso at ≤ 100 bar a 512-Mg H/Mg 1.0 cell
   can go either way.
3. **Only the cubic 1 bar run orders its hydride.** Between frames 312 and 315 ps (within 3 ps) oct rises 0.13 → 0.33 (0.77 of the hydride Mg,
   between γ 0.60 and α 0.89), `mixed` falls 0.12 → 0.04, and E falls by ~50 meV/atom (−2385 → −2435). It ends ~45
   meV/atom below every other run at 1 bar. All needle runs keep oct 0.05–0.08 for up to 3 ns.
4. **Needles phase-separate before anything orders.** In every needle run `mixed` falls to ~0.03 per Mg during the
   stretch (50–200 ps), while oct and cryst stay ≈ 0. The stretch acts like the box reducing the interface area between
   a hydride slab and a metal slab, and then traps a disordered hydride.
5. **10⁴ bar mostly stops the stretch but does not make the hydride order.** a-h064 stays cubic (1.2), d-h064 reaches
   2.1, and oct ≤ 0.12 in both after 1 ns, with `mixed` 0.07–0.21 (less separated). A cubic box is necessary for the
   ordered path here, but not sufficient.
6. **The metal crystallises late in all runs.** cryst 0.10–0.21 from ~300–400 ps (÷ 0.55 → 20–40 % of all Mg).

## Caveats
- The ordering in the cubic run is a **3-ps collective switch** of about a third of all Mg (312 → 315 ps: oct 0.13 → 0.33,
  E −38 meV/atom, box a 21.8 → 20.6 Å). That is martensitic-like, not nucleation and growth, or a model artefact.
  Check the frames 310–320 (which Mg switch, are they one connected slab, any H moves > 1 Å) and re-score them with DFT
  for a few frames [CALC NEEDED]. Figure: `fig_two_paths.png` (`plot_two_paths.py`).
- One seed per setting. Both outcomes (cubic + ordered, needle + disordered) may occur at random; 3–5 seeds of a-h064
  at 1 bar are needed to estimate how often each happens (~25 GPU-h per 1 ns run).
- oct/hyd 0.77 lies between β (0.76) and α (0.89); the label alone cannot say which polymorph formed [CALC NEEDED:
  Mg-sublattice CNA / q4–q6 of the hydride Mg, or XRD-like g(r) against the references].
- E_pot at 10⁴ bar is not comparable with 1 bar (different PV state); compare E within one pressure only.
- Is −45 meV/atom plausible for ordering a disordered hydride? A rough check: compare with E(α-MgH₂) − E(disordered
  MgH₂) from gen3_dis [CALC NEEDED].
- RK's manuscript (Figs. 4–7) uses laamps's runs; agree the scope with RK before any of this goes into a shared text.

## I / R / C
| Claim | I | R | C |
|---|---|---|---|
| Starts are disordered | ✓ | — | ✓ frame 0 labels, 8 runs |
| Cell shape is path-dependent at fixed settings | ✓ | RK readme (identical inputs) | ✓ 1 pair (a-h064 1 bar) |
| Only the cubic run orders its hydride (oct 0.09 → 0.34, −50 meV/atom) | ✓ | — | ✓ parts/*.csv |
| Needles = phase separation that cuts interface area, then traps disorder | ✓ | [REF NEEDED] (strain/interface-driven shape change in NPT MD) | ✓ `mixed` vs aspect, 6 runs |
| 10⁴ bar suppresses the stretch | ✓ | [REF NEEDED] | ✓ 2 runs |
| CNA ~55 % at 700 K; oct does not single out rutile | ✓ | — | ✓ ref700.csv |
