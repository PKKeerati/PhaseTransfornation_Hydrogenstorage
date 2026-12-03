# 10 — Zigzag H₀ on our trajectories (3 Dec 2026)

First run of steps 4–7 of Nalinpat's proposal (`proposal (1).pdf`, §6–7) for the 4 Dec meeting.
Deck: `zigzag_first_results.pptx` (`python3 build_zigzag_pptx.py`).

**Method** (`zigzag_h0.py`). K_t = Mg with label P, Mg–Mg edges < r_P (minimum image, cell of frame t);
U_t = K_t ∪ K_t+1. H₀ intervals by incremental union-find with lineage tracking (§7.6 step 2): elder rule on merges in
U_t, dissolution at t+½, on a split the piece sharing most atoms continues. t*(ϑ), β₀^ϑ, t∞ as Def. 6.7; ϑ* = left end
of the longest run of constant β₀^ϑ > 0, which must span ≥ 10 % of T (§7.7). **Not cross-checked with Dionysus 2**
(would not build here: needs Boost).

**Scripts.** `load_d1.py` (D1 → `d1_cache.npz`), `director.py` (state map C1 directors), `synthetic_test.py`,
`run_all.py` (→ `summary.csv`, `intervals/*.csv`, `series/*.npz`), `robustness.py`, `stability_c1.py`
(→ `stability_c1.csv`), `plot_figs.py` (fig1–4).

## Results
| Case | t*(ϑ*) | plateau ϑ | β₀ | Note |
|---|---|---|---|---|
| Synthetic, onset at 100, flips p ≤ 0.10 | 99.5 | 4–6 → 199 | 1 | p = 0.15: 104. N_max ≥ 10 baseline: 111–117, then 86 and 4 |
| D1 (A) cn_H ≥ 4 | 0 | 2–671 | 1 | one lineage 0–671 ps, 264 Mg; same at r_P 3.9 / 4.3 |
| D1 (B) SOAP d_rut < 600 & hydride, per frame | 9.5 | 3–661 | 1 | 8.5 with the 5-frame average. Prediction 8–15 ps ✓ |
| D1 (B) octahedral ≥ 2 trans & hydride | 242.5 | 43–428 | 1 | ~10 earlier bars ≥ 10 frames (≤ 49 Mg, ≤ 42 ps); same for r_P 3.9–4.3, cn_H ≥ 3/4/5 |
| D1 (B) 3 trans pairs | — | — | — | 5,563 bars, none ≥ 10 % of T |
| D1 (C1) 25°, r_P 3.25 Å (proposal) | — | — | — | f_P jumps at 245–300 ps but N_max ≈ 2 % of Mg |
| D1 (C1) θ₀ ≥ 25°, r_P ≥ 3.45–3.6 Å | 242.5–253.5 | e.g. 6–419 | 1 | flat region of the 36-point map; θ₀ ≤ 20°: no onset anywhere |
| a-h064 1 bar repeat (cubic), SOAP α | 310.5 | 11–689 | 1 | ≤ 114 Mg; 08 switch at 312–315 ps; 365 earlier bars all ≤ 2 frames |
| the other 7 pressure runs, SOAP α | — | — | — | null control |
| crystalline Mg: cubic / needle / d-repeat / d-laamps | 289.5 / 249.5 / 116.5 / 162.5 | | 1 | |

Director for C1: n* = (0.34, 0.91, 0.25), S = 0.33 over the last 20 %; angle histogram peaks at 15–20°, no clean
second mode, so θ₀ is weakly defined. C1 is retrospective (uses the final n*).

## I / R / C
| Claim | I | R | C |
|---|---|---|---|
| t* recovers a planted onset up to p = 0.10 | ✓ Lemma 6.9 | proposal §6.4 | ✓ synthetic_test.py |
| (A) one lineage from t = 0 | ✓ | 02 (one H-rich domain from frame 0) | ✓ |
| (B) onset depends on label (9.5 vs 242.5 ps) | ✓ SOAP follows H count | 06 §1b | ✓ robust to r_P, cn_H |
| (C) holds only for r_P ≥ 3.45 Å, θ₀ ≥ 25° | ? thermal broadening of Mg–Mg chain bonds at 650 K | [REF NEEDED] | ✓ stability_c1.csv |
| α appears by a switch with no precursor lineages | ✓ collective | [REF NEEDED] | ✓ one seed ⚠ |
| Needle runs never start an α lineage | ✓ | 09 README | ✓ 7 runs |
| Union-find lineages = exact H₀ zigzag barcode | ✓ §7.6 | Carlsson & de Silva 2010 (cited in proposal) | [CALC NEEDED] Dionysus / fzz |

## Caveats
- Pressure runs are RK's unpublished runs (see 09): agree with RK before sharing the figures outside the meeting.
- One seed per condition; 09 labels are single-frame at 700 K.
