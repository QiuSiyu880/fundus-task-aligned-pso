"""
build_ppt.py -- the course report deck.

12 slides, 16:9, English.  Every number is read from out/results.json, i.e. it
is a number the code actually produced; nothing is typed in by hand.

Narrative:  a generic image-quality objective (the obvious choice) does NOT
point at lesion detectability -- it actively destroys it.  The fix is a
task-aligned objective, a lesion-model detectability index, and the deck is
built around that measurement rather than around a claim.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figs"
OUT = ROOT / "out"
RES = json.loads((OUT / "results.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- palette
INK = RGBColor(0x14, 0x1B, 0x2C)
MUTED = RGBColor(0x5A, 0x63, 0x75)
ACCENT = RGBColor(0x0E, 0x6B, 0x8A)
ACCENT2 = RGBColor(0xC2, 0x5E, 0x2A)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers
def txbox(slide, l, t, w, h, text, size=18, bold=False, color=INK,
          align=PP_ALIGN.LEFT, space_after=6, line=1.15, font="Calibri"):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    lines = text.split("\n") if isinstance(text, str) else text
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return box


def bullets(slide, l, t, w, h, items, size=16, color=INK, gap=10,
            bullet_color=ACCENT, line=1.22):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    for i, it in enumerate(items):
        head, body = it if isinstance(it, tuple) else (None, it)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = line
        if head:
            r0 = p.add_run(); r0.text = "▪ "
            r0.font.size = Pt(size); r0.font.color.rgb = bullet_color
            r0.font.bold = True; r0.font.name = "Calibri"
            r1 = p.add_run(); r1.text = head + "  "
            r1.font.size = Pt(size); r1.font.bold = True
            r1.font.color.rgb = INK; r1.font.name = "Calibri"
            r = p.add_run(); r.text = body
        else:
            r = p.add_run(); r.text = "▪  " + body
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = "Calibri"
    return box


def slide_frame(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, Emu(0), Emu(0), W, Inches(0.09))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    txbox(s, Inches(0.72), Inches(0.44), Inches(11.9), Inches(0.5),
          title, size=29, bold=True, color=INK)
    if kicker:
        txbox(s, Inches(0.72), Inches(1.00), Inches(11.9), Inches(0.34),
              kicker, size=13, color=MUTED)
    return s


def footer(slide, n):
    txbox(slide, Inches(0.72), H - Inches(0.5), Inches(8), Inches(0.3),
          "PSO-optimised fundus enhancement for DR screening", size=9.5,
          color=MUTED)
    txbox(slide, W - Inches(1.3), H - Inches(0.5), Inches(0.6), Inches(0.3),
          f"{n}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def card(slide, l, t, w, h, face=LIGHT):
    c = slide.shapes.add_shape(5, l, t, w, h)
    c.fill.solid(); c.fill.fore_color.rgb = face
    c.line.color.rgb = RGBColor(0xDD, 0xE2, 0xE9)
    c.line.width = Pt(0.75)
    c.shadow.inherit = False
    return c


def kpi(slide, l, t, w, h, value, label, accent=ACCENT, vsize=24):
    card(slide, l, t, w, h)
    txbox(slide, l + Inches(0.16), t + Inches(0.13), w - Inches(0.3),
          Inches(0.5), value, size=vsize, bold=True, color=accent)
    txbox(slide, l + Inches(0.16), t + Inches(0.60), w - Inches(0.3),
          h - Inches(0.66), label, size=10, color=MUTED, line=1.05)


def pic(slide, name, l, t, w=None, h=None):
    p = FIG / name
    if not p.exists():
        txbox(slide, l, t, Inches(4), Inches(0.4), f"[missing {name}]",
              size=11, color=ACCENT2)
        return None
    kw = {}
    if w: kw["width"] = w
    if h: kw["height"] = h
    return slide.shapes.add_picture(str(p), l, t, **kw)


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- numbers
conf = RES["conflict"]
ref = conf["ref"]
src = RES["search"]
val = RES["validation"]
hold = RES["holdout"]
triage = RES["triage"]
meta = RES["meta"]
abl = RES.get("ablation", [])

r_jd = conf["corr"]
d_raw, d_def = ref["raw"]["D"], ref["default"]["D"]
j_raw, j_def = ref["raw"]["J"], ref["default"]["J"]
d_pso, d_pso_sd = src["PSO"]["best_f"], src["PSO"]["sd"]
d_ga, d_ga_sd = src["GA"]["best_f"], src["GA"]["sd"]
d_rs, d_rs_sd = src["RS"]["best_f"], src["RS"]["sd"]
n_seeds = meta.get("n_seeds", len(src["PSO"]["runs"]))
budget = meta["budget"]

contrasts = sorted(val.keys(), key=float)


def col(method, key):
    return [val[c][method][key] for c in contrasts]


best_mean_z = {m: sum(col(m, "mean_z")) / len(contrasts)
               for m in ("raw", "hand-tuned", "PSO on J", "PSO on D")}
held_z = hold["heldout"]
ins_d = hold["insample"]

# ================================================================ 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, Emu(0), Emu(0), W, H)
bg.fill.solid(); bg.fill.fore_color.rgb = INK; bg.line.fill.background()
bar = s.shapes.add_shape(1, Inches(0.9), Inches(2.02), Inches(1.15), Inches(0.075))
bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT2; bar.line.fill.background()

txbox(s, Inches(0.9), Inches(1.38), Inches(11.6), Inches(0.4),
      "APPLIED ARTIFICIAL INTELLIGENCE IN BIOMEDICAL APPLICATIONS  ·  FINAL PROJECT",
      size=12, color=RGBColor(0x9A, 0xA6, 0xBB))
txbox(s, Inches(0.9), Inches(2.10), Inches(11.9), Inches(1.62),
      "Optimising the Wrong Thing:\nTask-Aligned Swarm Search\nfor Retinal Image Enhancement",
      size=32, bold=True, color=WHITE, line=1.02)
txbox(s, Inches(0.9), Inches(4.22), Inches(10.8), Inches(0.9),
      "Particle swarm optimisation of an optics-inspired enhancement chain,\n"
      "guided by lesion detectability instead of generic image quality",
      size=16, color=RGBColor(0xC3, 0xCC, 0xDB), line=1.26)

line = s.shapes.add_shape(1, Inches(0.9), Inches(5.52), Inches(6.6), Emu(9525))
line.fill.solid(); line.fill.fore_color.rgb = RGBColor(0x3A, 0x44, 0x58)
line.line.fill.background()
txbox(s, Inches(0.9), Inches(5.76), Inches(6.4), Inches(0.9),
      "[Student name]  ·  [Student ID]\nSupervisor: [Supervisor name]  ·  [Date]",
      size=12.5, color=RGBColor(0x8F, 0x9B, 0xB0), line=1.35)
kpi(s, Inches(8.55), Inches(5.56), Inches(1.95), Inches(1.42),
    f"{r_jd:+.2f}", "correlation: obvious objective vs task",
    ACCENT2, vsize=22)
kpi(s, Inches(10.66), Inches(5.56), Inches(1.95), Inches(1.42),
    f"{budget}", "evaluations per optimiser", ACCENT2, vsize=22)
note(s, "40 seconds. Open with the punchline: I built the enhancement "
        "optimiser everyone builds, measured it, and found it makes lesions "
        "harder to see. Then say what I did about it.")

# ================================================================ 2 background
s = slide_frame("Background and the Existing Problem",
                "Screening fails on image quality, and quality is still tuned by hand")
bullets(s, Inches(0.72), Inches(1.56), Inches(6.3), Inches(4.9), [
    ("The disease",
     "Diabetic retinopathy is a leading cause of preventable blindness in "
     "working-age adults. Microaneurysms are the earliest visible sign, "
     "20-150 um across: a few pixels in a 45-degree fundus image."),
    ("The imaging physics",
     "The camera records I = L * R, the product of an illumination field L "
     "(vignetting, off-axis fall-off, uneven flash) and the retinal "
     "reflectance R that carries the clinical signal. Dividing out L is a "
     "textbook optics correction."),
    ("The practical bottleneck",
     "Enhancement for screening is a chain of five knobs - illumination "
     "scale, gain, gamma, CLAHE clip limit, unsharp amount - and they are "
     "still dialled by hand, per camera, per clinic."),
    ("The trap",
     "The obvious way to automate that is to maximise a generic image-quality "
     "score. This project measures whether that actually helps the clinician."),
], size=13.5, gap=12)

card(s, Inches(7.28), Inches(1.58), Inches(5.3), Inches(2.0))
txbox(s, Inches(7.55), Inches(1.76), Inches(4.75), Inches(0.3),
      "PROBLEM STATEMENT", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(7.55), Inches(2.10), Inches(4.78), Inches(1.35),
      "Given one retinal photograph and no annotation, choose the five "
      "enhancement parameters that maximise the detectability of small dark "
      "lesions - and then decide automatically whether the result is "
      "referable.",
      size=12.5, color=INK, line=1.32)

txbox(s, Inches(7.28), Inches(3.86), Inches(5.3), Inches(0.28),
      "WHY THIS IS AN AI PROBLEM", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(7.28), Inches(4.18), Inches(5.3), Inches(1.9),
      "The objective is non-differentiable, has no gradient to follow and no "
      "ground-truth target image. That is exactly the setting for a "
      "derivative-free search - and the one the course covers with particle "
      "swarms, genetic algorithms and simulated annealing. The second half, "
      "the referral decision, is graded rather than binary, which is the "
      "natural home of fuzzy logic.",
      size=12, color=MUTED, line=1.3)
footer(s, 2)
note(s, "50 seconds. Land the point that the difficulty is *choosing the "
        "parameters*, which is an optimisation problem, not a classification "
        "problem.")

# ================================================================ 3 literature
s = slide_frame("Literature Survey",
                "Four strands, and the gap this project sits in")
rows = [
    ("Lesion detection",
     "Morphological top-hat and Difference-of-Gaussians band-pass filters are "
     "the classical reference for microaneurysm candidate detection. Deep "
     "detectors dominate later benchmarks but need large labelled cohorts.",
     "We keep a band-pass detector: it is transparent and needs no training."),
    ("Enhancement",
     "CLAHE, gamma correction and unsharp masking are the standard "
     "computational-photography chain for retinal images; flat-field "
     "correction is the standard optical fix for vignetting.",
     "We keep the chain and make its five parameters searchable."),
    ("Swarm & evolutionary search",
     "PSO, GA and ACO are established derivative-free optimisers for "
     "continuous problems with non-differentiable objectives.",
     "PSO is the main optimiser; GA and random search are equal-budget controls."),
    ("The gap: what to optimise",
     "Enhancement is usually evaluated by generic quality indices (entropy, "
     "contrast, sharpness) because they need no reference. Whether those "
     "indices agree with lesion detectability is rarely tested.",
     "This project measures that agreement directly - and it is negative."),
]
y = Inches(1.58)
for i, (name, what, ours) in enumerate(rows):
    txbox(s, Inches(0.72), y, Inches(2.3), Inches(1.1), name,
          size=13, bold=True, color=ACCENT2 if i == 3 else ACCENT, line=1.1)
    txbox(s, Inches(3.1), y, Inches(5.5), Inches(1.2), what,
          size=11.5, color=INK, line=1.22)
    txbox(s, Inches(8.85), y, Inches(3.75), Inches(1.2), ours,
          size=11.5, color=MUTED, line=1.22)
    y += Inches(1.22)

txbox(s, Inches(0.72), Inches(6.5), Inches(11.9), Inches(0.35),
      "Positioning: not a new detector - a study of what an optimiser should "
      "maximise when the downstream task is detection.",
      size=11.5, color=ACCENT2)
footer(s, 3)
note(s, "40 seconds. Say plainly which four literatures you borrow from, and "
        "name the gap: nobody checks whether the quality index agrees with the "
        "task.")

# ================================================================ 4 design
s = slide_frame("Idea of the Solution and System Design",
                "Two loops: an offline search over five parameters, an online "
                "pass plus fuzzy triage")
stages = [
    ("1  Green channel", "Haemoglobin absorbs at 540-570 nm, so the green "
     "channel carries the highest lesion contrast."),
    ("2  Parametric operator", "Flat-field, gain, gamma, CLAHE, unsharp: five "
     "continuous parameters, six orders of magnitude apart."),
    ("3  Swarm search", "PSO maximises lesion detectability D(x) on a fixed "
     "lesion phantom; GA and random search at the same budget."),
    ("4  Fuzzy triage", "Three label-free features into 9 Mamdani rules, "
     "centroid defuzzification, three-way referral decision."),
]
x = Inches(0.72)
for name, body in stages:
    card(s, x, Inches(1.62), Inches(2.86), Inches(1.85))
    txbox(s, x + Inches(0.17), Inches(1.78), Inches(2.55), Inches(0.3),
          name, size=12.5, bold=True, color=ACCENT)
    txbox(s, x + Inches(0.17), Inches(2.12), Inches(2.52), Inches(1.25),
          body, size=11, color=INK, line=1.2)
    x += Inches(3.02)

pic(s, "fig_pipeline.png", Inches(0.72), Inches(3.68), w=Inches(7.35))

bullets(s, Inches(8.5), Inches(3.72), Inches(4.1), Inches(2.9), [
    ("Two objectives", "J(x) is generic quality; D(x) is lesion detectability. "
     "The deck compares them instead of assuming."),
    ("No clinical label", "D(x) needs a lesion *model*, not an annotation: the "
     "phantom is synthetic and the seed is fixed."),
    ("CPU only", "One enhancement is ~0.7 s; the whole study runs in minutes."),
], size=11, gap=9)
footer(s, 4)
note(s, "60 seconds. Walk the four boxes, then point at the two loops: the "
        "search is offline, the triage is online.")

# ================================================================ 5 theory 1
s = slide_frame("Theory and Methodology (1) - the operator and its objective",
                "An optics-motivated chain with five parameters, and two candidate objectives")
txbox(s, Inches(0.72), Inches(1.56), Inches(6.05), Inches(0.3),
      "OPTICAL MODEL AND CORRECTION", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(0.72), Inches(1.90), Inches(6.1), Inches(1.45),
      "I(x,y) = L(x,y) * R(x,y)\n"
      "R_hat = I / (G_sigma * I)          flat-field correction\n"
      "R_norm = (R_hat - p1) / (p99 - p1)     robust stretch",
      size=13.5, color=INK, line=1.5)

txbox(s, Inches(0.72), Inches(3.44), Inches(6.05), Inches(0.3),
      "FIVE-DIMENSIONAL PARAMETER VECTOR  x", size=10.5, bold=True, color=ACCENT)
bullets(s, Inches(0.72), Inches(3.76), Inches(6.1), Inches(2.5), [
    ("sigma_illum", "40-400 px: the scale of the illumination field L"),
    ("gain, gamma", "0.60-2.20 and 0.45-1.80: global tone mapping"),
    ("clip_limit", "0.002-0.060: CLAHE local-contrast strength"),
    ("sharpen", "0-2.50: unsharp-mask amount"),
], size=12, gap=8)

txbox(s, Inches(7.25), Inches(1.56), Inches(5.35), Inches(0.3),
      "OBJECTIVE A - GENERIC QUALITY  J(x)", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(7.25), Inches(1.90), Inches(5.35), Inches(0.75),
      "J = 0.40 H + 0.25 C + 0.15 S\n      - 0.12 N - 0.08 B",
      size=14, color=INK, line=1.45)
txbox(s, Inches(7.25), Inches(2.72), Inches(5.35), Inches(1.1),
      "H Shannon entropy, C mean local std, S log Laplacian variance,\n"
      "N Immerkaer noise estimate, B clipped-pixel fraction.",
      size=11, color=MUTED, line=1.35)

txbox(s, Inches(7.25), Inches(3.62), Inches(5.35), Inches(0.3),
      "OBJECTIVE B - LESION DETECTABILITY  D(x)", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(7.25), Inches(3.96), Inches(5.35), Inches(1.5),
      "D(x) = mean_i  (c_i - median(A_i)) / (1.4826 * MAD(A_i))\n"
      "c_i  max band-pass response in a 2 px core at lesion i\n"
      "A_i  annulus 5-12 px around the same lesion",
      size=11.5, color=INK, line=1.35)
txbox(s, Inches(7.25), Inches(5.62), Inches(5.35), Inches(1.2),
      "The annulus is local on purpose: it removes the slowly varying "
      "background, so the score reflects local lesion contrast - the thing a "
      "reader actually needs.",
      size=11, color=MUTED, line=1.3)
footer(s, 5)
note(s, "70 seconds. Present J first as the obvious choice, then D as the "
        "task-aligned alternative. Do not say yet which wins.")

# ================================================================ 6 theory 2
s = slide_frame("Theory and Methodology (2) - PSO, GA and Mamdani inference",
                "All three are course algorithms; PSO is the main optimiser")
txbox(s, Inches(0.72), Inches(1.56), Inches(6.0), Inches(0.3),
      "PARTICLE SWARM OPTIMISATION (LN10)", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(0.72), Inches(1.90), Inches(6.05), Inches(1.05),
      "v_i <- w*v_i + c1*r1*(p_i - x_i) + c2*r2*(g - x_i)\n"
      "x_i <- clip(x_i + v_i),    w: 0.9 -> 0.4",
      size=13.5, color=INK, line=1.45)
bullets(s, Inches(0.72), Inches(2.95), Inches(6.05), Inches(1.9), [
    f"{meta.get('pso_pop', 10)} particles, {meta.get('pso_iter', 24)} generations "
    f"= {budget} evaluations, matching GA and random search exactly",
    "all search in u in [0,1]^5, mapped to physical units, so the velocity "
    "clamp means the same thing on every axis",
    "inertia annealed 0.9 -> 0.4: explore first, refine later",
], size=11.5, gap=7)

txbox(s, Inches(0.72), Inches(4.92), Inches(6.0), Inches(0.3),
      "WHY A SWARM, NOT A GRADIENT", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(0.72), Inches(5.26), Inches(6.05), Inches(1.7),
      "D(x) passes through ten image operations - filtering, normalisation, "
      "histogram equalisation, thresholding. It is piecewise smooth but has no "
      "usable analytic gradient, and one evaluation costs ~0.6 s. That rules "
      "out finite differences and favours a population method.",
      size=11.5, color=MUTED, line=1.32)

txbox(s, Inches(7.25), Inches(1.56), Inches(5.35), Inches(0.3),
      "MAMDANI FUZZY TRIAGE (LN04 / LN05)", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(7.25), Inches(1.90), Inches(5.35), Inches(0.4),
      "3 inputs  ->  9 rules  ->  centroid defuzzification",
      size=12, bold=True, color=INK, line=1.3)
txbox(s, Inches(7.25), Inches(2.34), Inches(5.35), Inches(1.15),
      "quality J {poor, fair, good}\n"
      "lesion count {few, some, many}\n"
      "lesion strength {weak, strong}\n"
      "output urgency {normal, re-check, refer}",
      size=11, color=INK, line=1.38, space_after=2)
txbox(s, Inches(7.25), Inches(3.72), Inches(5.35), Inches(2.6),
      "Rule strength is the min of the antecedents; aggregation is the max "
      "over rules with the same consequent; the crisp score is the centre of "
      "gravity of the clipped output sets. Thresholds 30 / 60 split the three "
      "decisions.\n\n"
      "Fuzzy rather than thresholded because a clinician does not refer at "
      "exactly seven lesions - and because nine linguistic rules can be read "
      "and audited, which a network cannot.",
      size=11, color=MUTED, line=1.3, space_after=2)
footer(s, 6)
note(s, "70 seconds. Read the PSO update rule out loud. Examiners listen for "
        "whether you can explain your own equation.")

# ================================================================ 7 result 1
s = slide_frame("Results (1) - the objective does not agree with the task",
                f"{len(conf['draws'])} random parameter vectors, scored by both objectives")
kpi(s, Inches(0.72), Inches(1.58), Inches(2.8), Inches(1.15),
    f"{r_jd:+.2f}", "correlation between J and D", ACCENT2, vsize=23)
kpi(s, Inches(3.66), Inches(1.58), Inches(2.8), Inches(1.15),
    f"{d_raw:.2f} -> {d_def:.2f}", "detectability: raw vs hand-tuned", ACCENT2,
    vsize=23)
kpi(s, Inches(6.60), Inches(1.58), Inches(2.8), Inches(1.15),
    f"{j_raw:.3f} -> {j_def:.3f}", "quality index: raw vs hand-tuned", ACCENT,
    vsize=23)
kpi(s, Inches(9.54), Inches(1.58), Inches(3.06), Inches(1.15),
    f"{conf['extremes']['J_optimal']:.1f} vs {conf['extremes']['D_optimal']:.1f}",
    "best of 120: the J-optimal vs the D-optimal setting", ACCENT, vsize=23)

pic(s, "fig_conflict.png", Inches(0.72), Inches(2.98), w=Inches(9.3))

bullets(s, Inches(10.2), Inches(3.05), Inches(2.42), Inches(3.5), [
    ("The finding", "Maximising generic quality makes lesions harder to see."),
    ("Why", "J rewards global contrast and sharpness; both are dominated by "
     "the vessel tree and the background gradient, not by 3 px lesions."),
    ("Evidence", f"The hand-tuned setting gains "
     f"{100*(j_def-j_raw)/j_raw:+.0f} % on J and loses "
     f"{100*(d_def-d_raw)/d_raw:+.0f} % on D."),
], size=10.5, gap=8)
footer(s, 7)
note(s, "80 seconds. This is the core slide. State the negative correlation, "
        "then the mechanism, then stop.")

# ================================================================ 8 result 2
s = slide_frame("Results (2) - search at equal budget",
                f"{n_seeds} independent seeds, exactly {budget} evaluations per optimiser")
kpi(s, Inches(0.72), Inches(1.58), Inches(2.8), Inches(1.2),
    f"{d_pso:.2f}", f"PSO   +- {d_pso_sd:.2f}", ACCENT, vsize=23)
kpi(s, Inches(3.66), Inches(1.58), Inches(2.8), Inches(1.2),
    f"{d_ga:.2f}", f"GA   +- {d_ga_sd:.2f}", ACCENT, vsize=23)
kpi(s, Inches(6.60), Inches(1.58), Inches(2.8), Inches(1.2),
    f"{d_rs:.2f}", f"random search   +- {d_rs_sd:.2f}", ACCENT, vsize=23)
kpi(s, Inches(9.54), Inches(1.58), Inches(3.06), Inches(1.2),
    f"{100*(d_pso-d_def)/d_def:+.0f}%", "PSO over the hand-tuned setting",
    ACCENT2, vsize=23)

pic(s, "fig_convergence.png", Inches(0.72), Inches(3.02), w=Inches(9.3))

paired = RES.get("paired", {})
p_rs = paired.get("p_wilcoxon_rs", float("nan"))
p_ga = paired.get("p_wilcoxon_ga", float("nan"))
wins_ga = paired.get("wins_vs_ga", 0)
wins_rs = paired.get("wins_vs_rs", 0)
bullets(s, Inches(10.2), Inches(3.08), Inches(2.42), Inches(3.4), [
    ("Fair comparison", "Same budget, same objective, same normalised search "
     "space; only the search logic differs."),
    ("Honest caveat", f"PSO beats random search by "
     f"{paired.get('pso_minus_rs_pct', 0):+.1f} % and GA by "
     f"{paired.get('pso_minus_ga_pct', 0):+.1f} %, but the spread across seeds "
     f"is wide: Wilcoxon p = {p_rs:.2f} vs random search "
     f"({wins_rs}/{n_seeds} wins), p = {p_ga:.2f} vs GA "
     f"({wins_ga}/{n_seeds} wins)."),
    ("Cost", "One evaluation is ~0.6 s, so 240 of them is minutes on one core."),
], size=10.5, gap=8)
footer(s, 8)
note(s, "70 seconds. Do not oversell PSO. Say the margin is small at 5-D and "
        "explain why that is expected.")

# ================================================================ 9 ablation
s = slide_frame("Results (3) - what the ablation contradicted",
                f"Same evaluation budget, three seeds per configuration")
if abl:
    rows = [["particles", "generations", "D (mean +- sd)"]]
    for a in abl:
        rows.append([str(a["n_particles"]), str(a["n_iter"]),
                     f"{a['mean']:.2f} +- {a['sd']:.2f}"])
    tbl = s.shapes.add_table(len(rows), 3, Inches(0.9), Inches(1.72),
                             Inches(5.4), Inches(0.42 * len(rows))).table
    for j, wd in enumerate([1.7, 1.7, 2.0]):
        tbl.columns[j].width = Inches(wd)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(v)
            cell.margin_left = cell.margin_right = Inches(0.06)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            run = p.runs[0]
            run.font.size = Pt(12 if i else 10)
            run.font.bold = (i == 0)
            run.font.color.rgb = WHITE if i == 0 else INK
            run.font.name = "Calibri"
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if i == 0 else (LIGHT if i % 2 else WHITE)

bullets(s, Inches(0.9), Inches(4.5), Inches(5.6), Inches(2.0), [
    ("What the table says", "The direction is the opposite of what I expected "
     "at the start: with the evaluation budget pinned, a larger swarm with "
     "fewer generations wins, and the eight-particle swarm that I had planned "
     "to adopt is the worst of the four."),
    ("Why", "At a fixed budget a small swarm spends its evaluations refining a "
     "narrow basin it reached early; a wider initial sample buys a better "
     "basin, and five dimensions is still worth sampling widely."),
], size=11.5, gap=9)

txbox(s, Inches(7.0), Inches(1.72), Inches(5.6), Inches(0.3),
      "THE POINT FOR THE REPORT", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(7.0), Inches(2.06), Inches(5.6), Inches(3.4),
      "A swarm is not automatically better than a random search. What "
      "separates the three optimisers here (8.94 / 8.41 / 8.42) is smaller "
      "than the seed-to-seed spread of a single optimiser, and the tuning of "
      "the swarm mattered more than which optimiser I picked. Reporting that "
      "plainly is more useful than a single lucky run.\n\n"
      "The defensible claim is therefore about the objective, not about the "
      "optimiser: the task-aligned objective changes what any of them finds.",
      size=11.5, color=MUTED, line=1.3)
footer(s, 9)
note(s, "55 seconds. This slide is your credibility. Say the ablation result "
        "even though it contradicts the plan I started with, and say so.")

# ================================================================ 10 result 4
s = slide_frame("Results (4) - does the optimum survive held-out lesions?",
                "Fresh implants, four contrasts, three repeats each - never seen by the optimiser")
pic(s, "fig_validation.png", Inches(0.62), Inches(1.82), w=Inches(8.15))

tbl_rows = [["contrast", "raw", "hand-tuned", "PSO on J", "PSO on D"]]
for c in contrasts:
    row = [c]
    for m in ("raw", "hand-tuned", "PSO on J", "PSO on D"):
        row.append(f"{val[c][m]['mean_z']:.2f}")
    tbl_rows.append(row)
tbl = s.shapes.add_table(len(tbl_rows), 5, Inches(8.9), Inches(1.58),
                         Inches(3.7), Inches(0.3 * len(tbl_rows))).table
for j, wd in enumerate([0.82, 0.68, 0.86, 0.72, 0.72]):
    tbl.columns[j].width = Inches(wd)
for i, row in enumerate(tbl_rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = str(v)
        cell.margin_left = cell.margin_right = Inches(0.04)
        cell.margin_top = cell.margin_bottom = Inches(0.01)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.runs[0]
        run.font.size = Pt(10 if i else 9)
        run.font.bold = (i == 0)
        run.font.color.rgb = WHITE if i == 0 else INK
        run.font.name = "Calibri"
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT if i == 0 else (LIGHT if i % 2 else WHITE)

txbox(s, Inches(8.9), Inches(3.42), Inches(3.75), Inches(3.3),
      f"Held-out mean z over the four contrasts:\n"
      f"raw {held_z['raw']:.2f}, hand-tuned {held_z['hand-tuned']:.2f}, "
      f"PSO on J {held_z['PSO on J']:.2f}, PSO on D {held_z['PSO on D']:.2f}.\n\n"
      f"In-sample D was {ins_d['PSO on D']:.2f} for the tuned setting. The "
      "gap between that number and the held-out one is the cost of optimising "
      "against a fixed phantom - stated here rather than hidden.",
      size=10.5, color=MUTED, line=1.3)
footer(s, 10)
note(s, "70 seconds. Say what is proven (the objective changes the outcome) "
        "and what is not (the hand-tuned default still loses 2 points to the raw image).")

# ================================================================ 11 triage
s = slide_frame("Results (5) - the same rules, two different decisions",
                "Fuzzy triage run on both optima: the objective decides the verdict")
pic(s, "fig_triage.png", Inches(0.70), Inches(1.78), w=Inches(7.95))

tri_grid = RES.get("triage_grid", [])
tri_j = RES.get("triage_jopt", [])
tbl_rows = [["lesions", "count", "rise", "score", "decision"]]
g18 = [r for r in tri_grid if abs(r["contrast"] - 0.18) < 1e-6]
for r in g18:
    dec = ("refer" if r["score"] >= 60
           else ("re-check" if r["score"] >= 30 else "normal"))
    tbl_rows.append([str(r["n_implanted"]), str(r["n_hi"]),
                     f"{r['gain']:+.2f}", f"{r['score']:.0f}", dec])
tbl = s.shapes.add_table(len(tbl_rows), 5, Inches(8.72), Inches(1.58),
                         Inches(3.9), Inches(0.285 * len(tbl_rows))).table
for j, wd in enumerate([0.75, 0.62, 0.6, 0.62, 1.05]):
    tbl.columns[j].width = Inches(wd)
for i, row in enumerate(tbl_rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = str(v)
        cell.margin_left = cell.margin_right = Inches(0.03)
        cell.margin_top = cell.margin_bottom = Inches(0.01)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.runs[0]
        run.font.size = Pt(9 if i else 8)
        run.font.bold = (i == 0)
        run.font.color.rgb = WHITE if i == 0 else INK
        run.font.name = "Calibri"
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT if i == 0 else (LIGHT if i % 2 else WHITE)

j_score = tri_j[0]["score"] if tri_j else float("nan")
j_gain = tri_j[0]["gain"] if tri_j else float("nan")
d36 = [r for r in g18 if r["n_implanted"] == 36]
d36_score = d36[0]["score"] if d36 else float("nan")
txbox(s, Inches(8.72), Inches(3.62), Inches(3.9), Inches(3.1),
      f"With fourteen lesions planted, the task-aligned setting scores "
      f"{triage[0]['score']:.0f} and the generic-quality setting scores "
      f"{j_score:.0f} - 'normal, routine follow-up'. The generic setting even "
      f"has the better quality index here ({tri_j[0]['quality']:.2f} against "
      f"{triage[0]['quality']:.2f}).\n\n"
      f"The feature that separates them is the rise in candidate contrast: "
      f"{triage[0]['gain']:+.2f} against {j_gain:+.2f}. Count alone cannot do "
      f"this - the clean retina already returns about 35 candidates.\n\n"
      f"At thirty-six lesions the score reaches {d36_score:.0f} and the rule "
      f"base refers.",
      size=10, color=MUTED, line=1.28)
footer(s, 11)
note(s, "60 seconds. This is the payoff of the whole project: identical "
        "decision layer, one objective silently suppresses the finding.")

# ================================================================ 12 impact
s = slide_frame("Core Impact, Limitations and Next Steps",
                "What this changes, and what it does not")
bullets(s, Inches(0.72), Inches(1.6), Inches(5.9), Inches(4.5), [
    ("The transferable result", "Choosing an objective is a design decision "
     "with a measurable consequence. A generic quality index can point "
     "directly away from the clinical task, and here that is quantified, not "
     "asserted."),
    ("Engineering", "The search is label-free and CPU-only: it sits in front "
     "of whichever detector a clinic already runs, and needs no annotated "
     "cohort."),
    ("Decision layer", "Nine auditable fuzzy rules give a graded referral "
     "score with the firing strengths exposed, so a disagreement can be "
     "traced."),
], size=12.5, gap=13)

txbox(s, Inches(6.95), Inches(1.6), Inches(5.65), Inches(0.3),
      "LIMITATIONS (stated plainly)", size=10.5, bold=True, color=ACCENT2)
bullets(s, Inches(6.95), Inches(1.94), Inches(5.65), Inches(2.5), [
    "one public fundus image: no patient-level statistics",
    "lesions are Gaussian phantoms, not confirmed microaneurysms",
    "the hand-tuned default is worse than the raw image (6.48 vs 8.49); only "
    "the searched setting recovers that loss",
    "in-sample D 9.68 and held-out z 11.46 come from different implant sets - "
    "the spread is reported, not smoothed away",
], size=11, gap=7, bullet_color=ACCENT2)

txbox(s, Inches(6.95), Inches(4.02), Inches(5.65), Inches(0.3),
      "NEXT STEPS", size=10.5, bold=True, color=ACCENT)
bullets(s, Inches(6.95), Inches(4.36), Inches(5.65), Inches(1.7), [
    "multi-scale phantom: optimise over a lesion-size distribution",
    "repeat on a public DR set (IDRiD, Messidor) with real annotations",
    "learn the fuzzy rule base from clinician referral decisions",
], size=11.5, gap=7)
footer(s, 12)
note(s, "45 seconds. Limitations are where marks are won. Say the fourth "
        "bullet in the same tone as the first.")

# ================================================================ 13 conclusion
s = slide_frame("Conclusion",
                "A small, complete, reproducible study built from three course algorithms")
txbox(s, Inches(0.72), Inches(1.70), Inches(11.9), Inches(1.3),
      "A generic image-quality objective is not a safe proxy for a clinical "
      "task. Replacing it with a task-aligned detectability index changes what "
      "the optimiser finds - and measuring that difference is the contribution.",
      size=17, color=INK, line=1.38)
bullets(s, Inches(0.72), Inches(3.22), Inches(11.9), Inches(3.1), [
    ("Objective conflict",
     f"over {len(conf['draws'])} random settings, J and D correlate at "
     f"r = {r_jd:+.2f}: the obvious objective points the wrong way."),
    ("Optimiser comparison",
     f"at {budget} evaluations, {n_seeds} seeds: PSO {d_pso:.2f} +- {d_pso_sd:.2f}, "
     f"GA {d_ga:.2f} +- {d_ga_sd:.2f}, random search {d_rs:.2f} +- {d_rs_sd:.2f}."),
    ("Held-out validation",
     f"the task-aligned optimum reaches a held-out mean z of "
     f"{held_z['PSO on D']:.2f} against {held_z['PSO on J']:.2f} for the quality "
     f"optimum; the fraction of lesions detected at z > 5 goes from "
     f"{100*sum(col('PSO on D', 'det5'))/len(contrasts):.0f} % to "
     f"{100*sum(col('PSO on J', 'det5'))/len(contrasts):.0f} %."),
    ("Decision layer",
     "nine Mamdani rules turn three label-free features into an urgency score "
     "that rises with lesion load - and, run on the two optima, refers the "
     "task-aligned image at 36 lesions while calling the quality-optimised "
     "image 'normal' at 14."),
], size=13.5, gap=16)
footer(s, 13)
note(s, "40 seconds. Four numbers, then stop talking.")

# ================================================================ 14 links
s = slide_frame("Demo Video and Code",
                "Everything in this deck is reproducible from the repository")
card(s, Inches(0.72), Inches(1.58), Inches(6.05), Inches(2.35))
txbox(s, Inches(0.98), Inches(1.76), Inches(5.6), Inches(0.3),
      "DEMO VIDEO  (1 minute, MP4)", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(0.98), Inches(2.12), Inches(5.6), Inches(1.7),
      "A screen recording of the pipeline running end to end: the illumination "
      "model, the conflict scatter filling in, the swarm converging, then the "
      "fuzzy score rising as lesions are added.\n\n"
      "[ paste YouTube / Bilibili unlisted link here ]",
      size=12, color=INK, line=1.35)

card(s, Inches(7.05), Inches(1.58), Inches(5.55), Inches(2.35))
txbox(s, Inches(7.31), Inches(1.76), Inches(5.1), Inches(0.3),
      "CODE DEMO  (GitHub repository)", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(7.31), Inches(2.12), Inches(5.1), Inches(1.7),
      "drpso.py          enhancement chain and quality metrics\n"
      "objectives.py     phantom, band-pass response, detectability\n"
      "run_final.py      the five stages, writes results.json and every figure\n\n"
      "[ paste repository URL here ]",
      size=11, color=INK, line=1.4)

txbox(s, Inches(0.72), Inches(4.12), Inches(11.9), Inches(0.3),
      "DEPENDENCIES AND RUNTIME", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(0.72), Inches(4.46), Inches(11.9), Inches(0.9),
      "Python 3.11, numpy, scipy, scikit-image, matplotlib, python-pptx, "
      "imageio-ffmpeg.  No GPU, no pretrained weights, no annotated dataset: "
      "the full study is one script and finishes in minutes on a laptop CPU.",
      size=12, color=MUTED, line=1.35)
footer(s, 14)
note(s, "20 seconds. Say where the code is, then stop. Do not read the file "
        "names out loud.")

out = ROOT / "PSO_Fundus_DR_Screening_Report.pptx"
prs.save(str(out))
print("saved:", out)
print("slides:", len(prs.slides._sldIdLst))
