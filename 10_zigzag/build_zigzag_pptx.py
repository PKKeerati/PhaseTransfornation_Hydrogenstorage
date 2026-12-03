#!/usr/bin/env python3
"""Build zigzag_first_results.pptx for the meeting with Nalinpat (4 Dec 2026, 13:00).

Format: the user's deck template (Li-air-AlN slides/plan_3.1-3.7.pptx). Helpers and palette are imported from
build_plan_34_37_pptx.py; math runs are turned into OMML by omath.mathify. Numbers are quoted from summary.csv,
stability_c1.csv, robustness.py output and synthetic_test.py output in this folder.
Run:  python3 build_zigzag_pptx.py
"""
import os, re, sys
SLD = "/mnt/c/Users/Keerati/Documents/GitHub/2026-05-Li-air-AlN/slides"
sys.path.insert(0, SLD)
import build_plan_34_37_pptx as T            # noqa: E402
import omath                                 # noqa: E402
from pptx import Presentation                # noqa: E402
from pptx.enum.shapes import MSO_SHAPE       # noqa: E402
from pptx.util import Inches                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
T.FIGD = HERE
OUT = os.path.join(HERE, "zigzag_first_results.pptx")
C1, C2, C3, C6, C7, C8, INK, MUTE, HAIR = T.C1, T.C2, T.C3, T.C6, T.C7, T.C8, T.INK, T.MUTE, T.HAIR
MX, MW = T.MX, T.MW
textbox, run, para, chips, claims, flag, takeaway, chrome, picture, roundrect = (
    T.textbox, T.run, T.para, T.chips, T.claims, T.flag, T.takeaway, T.chrome, T.picture, T.roundrect)

omath.RULES = [
    (r"β_0\(ϑ\)", "β_0(ϑ)"), (r"N_max", "N_{max}"), (r"d_rut", "d_{rut}"),
    (r"K_t → U_t ← K_\{t\+1\}", "K_t → U_t ← K_{t+1}"),
    (r"θ_0|r_P|f_P|K_t|U_t|cn_H", None), (r"(?<![\w*(])ϑ(?![\w*])", "ϑ"),
]
omath.RX = re.compile("|".join("(%s)" % p for p, _ in omath.RULES))


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def s_title(prs):
    s = blank(prs)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(T.W), Inches(1.30))
    bar.fill.solid(); bar.fill.fore_color.rgb = T.rgb(C8); bar.line.fill.background(); bar.shadow.inherit = False
    tf = textbox(s, 0.70, 2.05, 8.6, 1.0)
    run(para(tf, first=True), "Zigzag H₀ on our MD", size=40, colour=C8, font=T.FONT_BOLD, bold=True)
    tf = textbox(s, 0.70, 2.95, 8.6, 0.5)
    run(para(tf, first=True), "first run of the proposal's steps 4–7", size=24, colour=C7)
    tf = textbox(s, 0.70, 3.85, 8.6, 1.1)
    run(para(tf, first=True),
        "We built the phase complex → union complex → H₀ lineage → plateau pipeline and ran it on a synthetic "
        "nucleus, on D1 with state maps A, B and C, and on a 700 K run where α-MgH₂ appears suddenly. "
        "The three D1 predictions survive only with specific choices of label and cutoff.", size=14, colour=INK)
    chips(s, 0.70, 5.15, [("synthetic t*", "99.5 / 100", C7), ("D1 (C) t*", "242–254 ps", C6),
                          ("α onset", "310.5 ps", C2)], h=0.42)
    tf = textbox(s, 0.70, 6.60, 8.6, 0.4)
    run(para(tf, first=True), "Keerati  ·  4 December 2026", size=12, colour=MUTE)


def s_overview(prs):
    s = blank(prs)
    chrome(s, "What we did since the proposal", "5 items")
    rows = [
        ("1", "Pipeline, steps 4–7", "K_t → U_t ← K_{t+1}, H₀ by union-find lineages, plateau rule ≥ 10 % of T", C8, "code"),
        ("2", "Synthetic planted nucleus", "t* = 99.5 for an onset at frame 100, up to 10 % label flips", C7, "Fig 1"),
        ("3", "D1: predictions A, B, C", "A holds; B depends on the label; C fails at r_P = 3.25 Å", C6, "Fig 2"),
        ("4", "(C) stability map", "C holds for θ_0 ≥ 25° and r_P ≥ 3.45–3.6 Å: t* = 242.5–253.5 ps", C2, "Fig 3"),
        ("5", "A D2-like case at 700 K", "α-MgH₂ lineage born at 310.5 ps; its needle twin gives no onset", C1, "Fig 4"),
    ]
    y = 0.84
    for num, title, claim, col, pill in rows:
        roundrect(s, MX, y, MW, 1.04, line=HAIR, fill="FFFFFF", line_w=1.0, adj=0.08)
        tab = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(y), Inches(0.085), Inches(1.04))
        tab.fill.solid(); tab.fill.fore_color.rgb = T.rgb(col); tab.line.fill.background(); tab.shadow.inherit = False
        tf = textbox(s, MX + 0.26, y + 0.22, 0.6, 0.56)
        run(para(tf, first=True), num, size=22, colour=col, font=T.FONT_BOLD, bold=True)
        tf = textbox(s, MX + 0.9, y + 0.16, 6.9, 0.34)
        run(para(tf, first=True), title, size=14, colour=C8, bold=True)
        tf = textbox(s, MX + 0.9, y + 0.55, 7.0, 0.36)
        run(para(tf, first=True), claim, size=11.5, colour=INK)
        b = roundrect(s, MX + MW - 1.20, y + 0.33, 1.0, 0.38, line=col, fill=col, line_w=0.75)
        run(b.text_frame.paragraphs[0], pill, size=10.5, colour="FFFFFF", bold=True)
        y += 1.14
    takeaway(s, "The method works on our data. ", "The decisions left are the labels and cutoffs, not the zigzag.", y=6.62)


def s_synth(prs):
    s = blank(prs)
    chrome(s, "Synthetic check: the planted onset is recovered", "Fig 1")
    b = picture(s, "fig1_synthetic.png", MX, 0.70, MW, 3.4)
    claims(s, MX, b + 0.12, MW, [
        ("Setup: ", "512 sites (8 × 8 × 8, a = 3.2 Å, r_P = 4.1 Å); a nucleus grows from frame 100; each site flips at random with probability p."),
        ("Zigzag: ", "t*(ϑ*) = 99.5 for p ≤ 0.10 (born between frames 99 and 100); 104 at p = 0.15. β_0(ϑ) = 1 on the plateau."),
        ("Baseline: ", "the first frame with N_max ≥ 10 is 111–117 (late) at low noise, then 86 and 4 at p = 0.10 and 0.15 (false alarm)."),
    ], size=10.5, gap=5)
    flag(s, MX, b + 1.55, MW, "flag", "H₀ by union-find lineage tracking (§7.6, step 2), not yet cross-checked with Dionysus 2 (no build here: needs Boost).", h=0.5, size=10)
    takeaway(s, "Lemma 6.9 in practice: ", "isolated flips become bars shorter than ϑ*, so the onset stays put.", y=6.62)


def s_d1(prs):
    s = blank(prs)
    chrome(s, "D1: three state maps, three barcodes", "Fig 2")
    b = picture(s, "fig2_d1.png", MX, 0.66, MW, 4.80)
    claims(s, MX, b + 0.06, MW, [
        ("(A) ", "1 lineage over 0–671 ps (264 Mg), unchanged at r_P ± 0.2 Å.   "),
        ("(B) ", "SOAP: t* = 9.5 ps, in the 8–15 ps prediction. Octahedral (≥ 2 trans, §7.4): t* = 242.5 ps after ~10 transient clusters of ≤ 49 Mg lasting ≤ 42 ps."),
        ("(C1) ", "at θ_0 = 25°, r_P = 3.25 Å: no plateau. f_P jumps at 245–300 ps but N_max stays near 2 % of Mg."),
    ], size=10, gap=3)
    takeaway(s, "Grey band = the 245–300 ps event. ", "The octahedral label, not only (C), shows a quiet period then one survivor.", y=6.76, h=0.5, size=10.5)


def s_c1(prs):
    s = blank(prs)
    chrome(s, "(C) holds once the complex cutoff is relaxed", "Fig 3")
    b = picture(s, "fig4_c1_stability.png", MX, 0.75, 5.3, 4.6)
    x = MX + 5.45; w = MW - 5.45
    claims(s, x, 0.85, w, [
        ("Prediction: ", "one lineage born at 245–270 ps that survives to T."),
        ("Flat region: ", "θ_0 ≥ 25° and r_P ≥ 3.45–3.6 Å give t* = 242.5–253.5 ps, β_0(ϑ) = 1."),
        ("Fails: ", "θ_0 ≤ 20° at any r_P, and r_P = 3.25 Å except at 35° (259.5 ps, short plateau)."),
        ("Director: ", "n* = (0.34, 0.91, 0.25), S = 0.33 in the last 20 %; the angle histogram peaks at 15–20° with no clear second mode."),
    ], size=10.5, gap=6)
    flag(s, x, 4.55, w, "flag", "C1 uses the final director n*, so a late aligned lineage is partly built in. C2 (grain clustering) avoids this.", h=0.78, size=10)
    takeaway(s, "At 650 K the 3.25 Å chain bonds break too often ", "for the complex to stay connected; 3.6–4.1 Å is stable.", y=6.62)


def s_press(prs):
    s = blank(prs)
    chrome(s, "A D2-like case: α-MgH₂ at 700 K, cubic vs needle", "Fig 4")
    b = picture(s, "fig3_pressure.png", MX, 0.66, MW, 4.80)
    claims(s, MX, b + 0.06, MW, [
        ("Cubic run: ", "α lineage born at 310.5 ps (plateau ϑ = 11–689, ≤ 114 Mg), just before the 312 → 315 ps switch of 08 (amber band)."),
        ("No precursors: ", "the 365 α bars before onset all last ≤ 2 frames. Needle twin and the other 6 runs: no α onset."),
        ("N_max ", "flickers between 0.1 and 0.2 of Mg after onset (the domain splits and rejoins); the lineage does not break."),
    ], size=10, gap=3)
    takeaway(s, "Same input, two paths: ", "zigzag separates a one-shot switch from D1's quiet period with transient clusters.", y=6.76, h=0.5, size=10.5)


def s_score(prs):
    s = blank(prs)
    chrome(s, "Scorecard: the pre-registered predictions (§7.8c)", "summary")
    items = [
        ("ok", "(A) composition: one lineage from t = 0 to T, β_0(ϑ) = 1 beyond 2 frames. As predicted, robust to r_P ± 0.2 Å."),
        ("decision", "(B) local order: SOAP label gives t* = 9.5 ps (as predicted); octahedral label gives 242.5 ps. The prediction must name its label."),
        ("decision", "(C) orientation: t* = 242.5–253.5 ps in a flat (θ_0, r_P) region — but only for r_P ≥ 3.45 Å, not the proposed 3.25 Å."),
        ("flag", "\"(C) is the only state map with a late plateau\" fails: octahedral (B) also has one, at 242.5 ps."),
        ("flag", "Full-octahedron label (3 trans pairs): 5,563 bars, none ≥ 10 % of T: too strict at 650 K."),
        ("ok", "Null control: 7 of 8 pressure runs give no α onset; the one cubic run gives one."),
    ]
    y = 0.80
    for kind, text in items:
        flag(s, MX, y, MW, kind, text, h=0.72, size=10.5)
        y += 0.82
    takeaway(s, "Read together: ", "at 245–300 ps D1 orders locally and aligns at once; the barcode cannot yet say which comes first.", y=5.82 + 0.80)


def s_concl(prs):
    s = blank(prs)
    chrome(s, "What the barcodes tell us", "conclusions")
    claims(s, MX, 0.82, MW, [
        ("Three kinds of kinetics. ", "No induction: D1 composition (0 ps) and SOAP (9.5 ps) = H demixing. Induction with transient clusters, then one survivor: D1 octahedral (242.5 ps) and C1 (≈ 251 ps). One-shot switch, no precursors: cubic α (310.5 ps; no earlier cluster above 3 Mg)."),
        ("t* comes just before the energy release. ", "D1: steepest drop at 255 ps (−34 meV/atom from 200–240 to 300–340 ps). Cubic: steepest drop at 313 ps (−46 meV/atom); t* = 310.5 ps. Needle: no α lineage and no drop."),
        ("Size does not decide survival. ", "A 55-Mg octahedral cluster dissolved before 242.5 ps; the survivor was born from 1 Mg. A CNT critical size cannot be read from these lineages."),
        ("Labels and cutoffs decide the answer, not the topology. ", "Validate each state map against geometry (octahedral test, CNA) and set r_P from g(r) at the run temperature."),
        ("Not yet: ", "β_0(ϑ) = 1 on every plateau (one nucleus per 512-Mg cell), one seed, union-find not exact zigzag, C1 retrospective."),
    ], size=11, gap=9)
    flag(s, MX, 5.55, MW, "decision", "For D2: ≥ 3 seeds of a-h064 cubic/needle at 700 K, cells above 512 Mg for nucleus counting, and committor shots from t*.", h=0.62, size=10.5)
    takeaway(s, "Interpretation: ", "a long-lived lineage born before the energy drop marks the event; what it means physically depends on the state map.", y=6.62)


def s_irc(prs):
    s = blank(prs)
    chrome(s, "I / R / C audit of today's claims", "audit")
    rows = [
        ("Claim", "I", "R", "C"),
        ("t* recovers a planted onset up to p = 0.10", "✓ Lemma 6.9", "proposal §6.4", "✓ synthetic"),
        ("(A) one lineage from t = 0", "✓", "02 (one H-rich domain)", "✓ D1"),
        ("(B) onset depends on the label: 9.5 vs 242.5 ps", "✓ SOAP tracks H count", "06 §1b", "✓ D1, robust"),
        ("(C) holds only for r_P ≥ 3.45 Å", "? thermal Mg–Mg spread", "[REF NEEDED]", "✓ 36-point map"),
        ("α forms by a switch with no precursors", "✓ collective", "[REF NEEDED]", "✓ 1 seed ⚠"),
        ("Needle runs never start an α lineage", "✓", "09 README", "✓ 7 runs"),
        ("Zigzag ≡ union-find lineages for H₀", "✓ §7.6", "Carlsson–de Silva 2010", "[CALC NEEDED] Dionysus"),
    ]
    xs, ws = [MX, MX + 4.0, MX + 5.75, MX + 7.6], [4.0, 1.75, 1.85, 1.7]
    y = 0.82
    for i, r in enumerate(rows):
        h = 0.56
        if i:
            bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(y), Inches(MW), Inches(h))
            bg.fill.solid(); bg.fill.fore_color.rgb = T.rgb("FFFFFF" if i % 2 else "F3F7F6"); bg.line.fill.background(); bg.shadow.inherit = False
        for j, (x, w) in enumerate(zip(xs, ws)):
            tf = textbox(s, x + 0.06, y + 0.06, w - 0.1, h - 0.1, anchor=T.MSO_ANCHOR.MIDDLE)
            txt = r[j]
            col = C8 if i == 0 else (C3 if ("NEEDED" in txt or "⚠" in txt or txt.startswith("?")) else INK)
            run(para(tf, first=True, space_after=0), txt, size=11 if i == 0 else 10, colour=col, bold=(i == 0 or j == 0 and False))
        y += h
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(0.82 + 0.56), Inches(MW), Inches(0.012))
    ln.fill.solid(); ln.fill.fore_color.rgb = T.rgb(C7); ln.line.fill.background()
    takeaway(s, "Two gaps to close: ", "an exact zigzag cross-check, and more than one seed for the α switch.", y=6.62)


def s_asks(prs):
    s = blank(prs)
    chrome(s, "Questions for Nalinpat", "4 decisions")
    items = [
        ("decision", "r_P for (C): 3.25 Å gives nothing at 650 K. Adopt 3.6–4.1 Å, or set it from g(r) of the hydride at the run temperature?"),
        ("decision", "(B) label: SOAP (onset 9.5 ps, follows H count) or octahedral (242.5 ps, follows local geometry)? We suggest octahedral."),
        ("decision", "Exact zigzag: can you run Dionysus 2 / fzz on our K_t sequences? We export vertex and edge lists per frame."),
        ("decision", "D2: use the a-h064 system at 700 K (cubic vs needle) with ≥ 3 seeds? The α switch is the nucleation-like event we have."),
    ]
    y = 0.82
    for kind, text in items:
        flag(s, MX, y, MW, kind, text, h=0.80, size=11)
        y += 0.90
    tf = textbox(s, MX, 4.50, MW, 0.3)
    run(para(tf, first=True), "Ready to share", size=12, colour=C8, bold=True)
    claims(s, MX, 4.84, MW, [
        ("Code and interval tables: ", "10_zigzag/ (zigzag_h0.py, intervals/*.csv, summary.csv)."),
        ("Running on LANTA: ", "a/d-h064 with MACE + D3 at 205 / 211 of 400 ps; a-h064 became a needle again."),
        ("Pressure runs are RK's, unpublished: ", "agree with RK before they leave this meeting."),
    ], size=10.5, gap=6)
    takeaway(s, "Next: ", "C2 grain labels, H₁ zigzag on the octahedral complex, and the committor test from t* = 310.5 ps.", y=6.62)


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(T.W), Inches(T.H)
    for f in (s_title, s_overview, s_synth, s_d1, s_c1, s_press, s_score, s_concl, s_irc, s_asks):
        f(prs)
    omath.mathify(prs)
    prs.save(OUT)
    print("wrote", OUT, len(prs.slides._sldIdLst), "slides")


if __name__ == "__main__":
    main()
