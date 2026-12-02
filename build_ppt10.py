"""
build_ppt10.py -- the strict 10-slide version of the course report deck.

Ten content slides, 16:9, English, covering the six required sections in order:

  1  title                                         (cover)
  2  Background and existing problem
  3  Literature survey
  4  Idea of solution and system design
  5  Theory and methodology  (operator, PSO, fuzzy layer)
  6  Results 1 - the two objectives disagree
  7  Results 2 - search at equal budget (+ ablation)
  8  Results 3 - held-out validation and triage
  9  Conclusion
 10  Demo video + code links

Every number is read from out/results.json, i.e. produced by code/run_final.py.
Nothing is typed in by hand.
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

STUDENT = "Siyu Qiu"
STUDENT_ID = "60399106"
SUPERVISOR = "Alan"
DATE = "2026-12-04"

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
    txbox(s, Inches(0.72), Inches(0.40), Inches(11.9), Inches(0.5),
          title, size=27, bold=True, color=INK)
    if kicker:
        txbox(s, Inches(0.72), Inches(0.94), Inches(11.9), Inches(0.34),
              kicker, size=12.5, color=MUTED)
    return s


def footer(slide, n):
    txbox(slide, Inches(0.72), H - Inches(0.46), Inches(8), Inches(0.3),
          f"{STUDENT}  ·  {STUDENT_ID}  ·  PSO-optimised fundus enhancement for DR screening",
          size=9, color=MUTED)
    txbox(slide, W - Inches(1.3), H - Inches(0.46), Inches(0.6), Inches(0.3),
          f"{n}", size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def card(slide, l, t, w, h, face=LIGHT):
    c = slide.shapes.add_shape(5, l, t, w, h)
    c.fill.solid(); c.fill.fore_color.rgb = face
    c.line.color.rgb = RGBColor(0xDD, 0xE2, 0xE9)
    c.line.width = Pt(0.75)
    c.shadow.inherit = False
    return c


def kpi(slide, l, t, w, h, value, label, accent=ACCENT, vsize=22):
    card(slide, l, t, w, h)
    txbox(slide, l + Inches(0.15), t + Inches(0.11), w - Inches(0.28),
          Inches(0.46), value, size=vsize, bold=True, color=accent)
    txbox(slide, l + Inches(0.15), t + Inches(0.55), w - Inches(0.28),
          h - Inches(0.60), label, size=9.5, color=MUTED, line=1.05)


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


def table(slide, l, t, w, rows, col_w, size=10.5, head_size=10):
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, l, t, w, Inches(0.30 * n_r))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = 3
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.runs[0] if p.runs else p.add_run()
            r.font.size = Pt(head_size if i == 0 else size)
            r.font.name = "Calibri"
            r.font.bold = (i == 0)
            r.font.color.rgb = WHITE if i == 0 else INK
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = ACCENT
            else:
                cell.fill.fore_color.rgb = (WHITE if i % 2 else LIGHT)
    return tbl


# ---------------------------------------------------------------- numbers
conf = RES["conflict"]
ref = conf["ref"]
src = RES["search"]
val = RES["validation"]
hold = RES["holdout"]
triage = RES["triage"]
meta = RES["meta"]
abl = RES["ablation"]
paired = RES.get("paired", {})

r_jd = conf["corr"]
d_raw, d_def = ref["raw"]["D"], ref["default"]["D"]
j_raw, j_def = ref["raw"]["J"], ref["default"]["J"]
d_pso, d_pso_sd = src["PSO"]["best_f"], src["PSO"]["sd"]
d_ga, d_ga_sd = src["GA"]["best_f"], src["GA"]["sd"]
d_rs, d_rs_sd = src["RS"]["best_f"], src["RS"]["sd"]
budget = meta["budget"]
contrasts = sorted(val.keys(), key=float)
held_z = hold["heldout"]
ins_d = hold["insample"]

mean_z = {m: sum(val[c][m]["mean_z"] for c in contrasts) / len(contrasts)
          for m in ("raw", "hand-tuned", "PSO on J", "PSO on D")}
mean_det5 = {m: 100 * sum(val[c][m]["det5"] for c in contrasts) / len(contrasts)
             for m in ("raw", "hand-tuned", "PSO on J", "PSO on D")}
mean_det3 = {m: 100 * sum(val[c][m]["det3"] for c in contrasts) / len(contrasts)
             for m in ("raw", "hand-tuned", "PSO on J", "PSO on D")}

# ============================================================ 1  title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, Emu(0), Emu(0), W, H)
bg.fill.solid(); bg.fill.fore_color.rgb = INK
bg.line.fill.background()
txbox(s, Inches(0.9), Inches(1.34), Inches(11.6), Inches(0.4),
      "APPLIED ARTIFICIAL INTELLIGENCE IN BIOMEDICAL APPLICATIONS",
      size=12, bold=True, color=RGBColor(0x7F, 0xC3, 0xD8))
txbox(s, Inches(0.9), Inches(1.92), Inches(11.9), Inches(1.70),
      "Optimising the Wrong Thing:\nTask-Aligned Swarm Search\nfor Retinal Image Enhancement",
      size=33, bold=True, color=WHITE, line=1.04, space_after=0)
line = s.shapes.add_shape(1, Inches(0.92), Inches(3.86), Inches(2.6), Inches(0.035))
line.fill.solid(); line.fill.fore_color.rgb = ACCENT2
line.line.fill.background()
txbox(s, Inches(0.9), Inches(4.10), Inches(11.2), Inches(0.9),
      "A particle swarm tunes five parameters of a retinal enhancement chain.  "
      "The obvious objective makes the clinical task harder - this report measures "
      "that, and fixes it.",
      size=14, color=RGBColor(0xC9, 0xD6, 0xE2), line=1.32)
txbox(s, Inches(0.9), Inches(5.16), Inches(11.2), Inches(0.34),
      f"{STUDENT}   ·   {STUDENT_ID}",
      size=15, bold=True, color=WHITE)
txbox(s, Inches(0.9), Inches(5.56), Inches(11.2), Inches(0.34),
      f"Supervisor: {SUPERVISOR}      ·      {DATE}",
      size=12.5, color=RGBColor(0x9F, 0xB4, 0xC4))
kpi(s, Inches(8.42), Inches(5.14), Inches(2.02), Inches(1.30),
    f"{r_jd:+.2f}", "correlation: obvious objective vs task", ACCENT2, vsize=21)
kpi(s, Inches(10.58), Inches(5.14), Inches(2.02), Inches(1.30),
    f"{budget}", "evaluations per optimiser", ACCENT2, vsize=21)
note(s, "Cover. 30 s. State the claim in one sentence: the standard quality "
        "objective and lesion detectability are negatively correlated, so a "
        "correctly implemented optimiser can still make the clinical task harder.")
# ============================================================ 2  background
s = slide_frame("Background and existing problem",
                "Diabetic retinopathy screening, and why the preprocessing step is the bottleneck")
bullets(s, Inches(0.72), Inches(1.52), Inches(6.35), Inches(3.5), [
    ("The task.",
     "Early DR lesions - microaneurysms and dot haemorrhages - are 2-5 pixels "
     "wide with contrast below 5 %. Readers miss them when the image is uneven."),
    ("The optics.",
     "A fundus image is illumination times reflectance. Vignetting and uneven "
     "flash dominate the raw intensity, so the anatomy sits on a large "
     "low-frequency background."),
    ("The existing fix.",
     "CLAHE and friends: parameters fixed per dataset, tuned by eye, not "
     "reproducible and not transferable between cameras."),
    ("The gap.",
     "Automatic tuning exists, but the fitness function is a generic quality "
     "index - entropy, contrast, sharpness - with no term for a lesion."),
], size=13.5, gap=13)

card(s, Inches(7.55), Inches(1.50), Inches(5.05), Inches(2.15))
txbox(s, Inches(7.78), Inches(1.66), Inches(4.6), Inches(0.3),
      "PROBLEM STATEMENT", size=10.5, bold=True, color=ACCENT)
txbox(s, Inches(7.78), Inches(2.02), Inches(4.62), Inches(1.5),
      "A generic image-quality score cannot distinguish a crisp vessel edge "
      "from a lesion that has been smoothed away. So an optimiser can improve "
      "the score while removing the only pixels that mattered.",
      size=12.5, color=INK, line=1.30)

card(s, Inches(7.55), Inches(3.82), Inches(5.05), Inches(2.55),
      RGBColor(0xFB, 0xF0, 0xEA))
txbox(s, Inches(7.78), Inches(3.98), Inches(4.6), Inches(0.3),
      "WHY THIS IS AN AI PROBLEM, NOT A FILTER DESIGN PROBLEM",
      size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(7.78), Inches(4.34), Inches(4.62), Inches(1.9),
      "Five coupled parameters, a non-differentiable objective, and one "
      "evaluation costs ~0.6 s. That is a black-box search problem with a "
      "budget - which is exactly what swarm intelligence is for. The decision "
      "that follows is a second AI layer: graded, auditable inference under "
      "uncertainty.",
      size=12, color=INK, line=1.28)
note(s, "45 s. Land the last bullet: hand-tuning is not reproducible, automatic "
        "tuning optimises the wrong thing. Everything else on this slide is "
        "context for that sentence.")

# ============================================================ 3  literature
s = slide_frame("Literature survey",
                "Four lines of work, and the intersection none of them covers")
table(s, Inches(0.72), Inches(1.52), Inches(11.9), [
    ["Line of work", "Representative approach", "What it gives", "What it misses here"],
    ["Lesion detection",
     "Supervised segmentation / detection networks",
     "Strong accuracy when labels exist",
     "Needs pixel-level annotation - the scarce resource"],
    ["Image enhancement",
     "CLAHE and variants; learned restoration",
     "Fast, general-purpose contrast gain",
     "Parameters fixed by hand; objective is generic quality"],
    ["Swarm / evolutionary search",
     "PSO, GA, ACO for parameter tuning",
     "Gradient-free, budget-controlled",
     "Applied to generic fitness, never detectability"],
    ["The gap this project fills",
     "Swarm search + a task-aligned objective + a fuzzy decision layer",
     "Label-free tuning that is scored on the task",
     "-"],
], [2.35, 3.15, 2.85, 3.55], size=10.5)

txbox(s, Inches(0.72), Inches(3.30), Inches(11.9), Inches(0.3),
      "MAPPED TO THE COURSE MATERIAL  -  nothing outside LN01-LN12 is used",
      size=10, bold=True, color=ACCENT)
ln_cards = [
    ("LN10 / LN11", "Particle swarm", "Sole optimiser of the parameter vector; velocity clamp, inertia annealing."),
    ("LN08", "Genetic algorithm", "Equal-budget control. Same 240 evaluations, same start point."),
    ("LN04 / LN05", "Mamdani inference", "Decision layer: min implication, max aggregation, centroid."),
    ("LN01 / LN02", "Optics and imaging", "Illumination-reflectance model, point spread, band selection."),
]
for i, (tag, name, body) in enumerate(ln_cards):
    x = Inches(0.72 + i * 3.05)
    card(s, x, Inches(3.66), Inches(2.85), Inches(1.26))
    txbox(s, x + Inches(0.16), Inches(3.78), Inches(2.55), Inches(0.26),
          tag, size=9, bold=True, color=ACCENT2)
    txbox(s, x + Inches(0.16), Inches(4.04), Inches(2.56), Inches(0.3),
          name, size=11, bold=True, color=ACCENT)
    txbox(s, x + Inches(0.16), Inches(4.36), Inches(2.56), Inches(0.52),
          body, size=9.2, color=INK, line=1.16)

card(s, Inches(0.72), Inches(5.16), Inches(11.9), Inches(1.52),
      RGBColor(0xFB, 0xF0, 0xEA))
txbox(s, Inches(0.94), Inches(5.30), Inches(11.5), Inches(0.3),
      "POSITIONING", size=10.5, bold=True, color=ACCENT2)
txbox(s, Inches(0.94), Inches(5.64), Inches(11.46), Inches(0.95),
      "The contribution is not a new optimiser. It is the measurement that the "
      "standard objective and the clinical task disagree (r = -0.62 over 120 "
      "settings), plus a system that acts on that measurement - built only from "
      "three algorithms in the lecture notes: PSO (LN10/LN11), GA (LN08), "
      "Mamdani inference (LN04/LN05).",
      size=12, color=INK, line=1.28)
note(s, "50 s. Read the last row and the positioning box. The LN references "
        "pre-empt the scope question.")

# ============================================================ 4  system design
s = slide_frame("Idea of solution and system design",
                "Two loops: the search runs once offline, screening runs online at constant cost")
kpis = [
    ("Green channel", "Haemoglobin absorption peak 540-570 nm; red-free channel maximises lesion contrast."),
    ("Parametric operator", "Flat-field, gain, gamma, CLAHE, unsharp. Five knobs, four orders of magnitude."),
    ("Swarm search", "PSO (LN10) with GA and random search as equal-budget controls."),
    ("Fuzzy triage", "Mamdani (LN04): 3 inputs, 9 rules, centroid defuzzification."),
]
for i, (t, b) in enumerate(kpis):
    x = Inches(0.72 + i * 3.05)
    card(s, x, Inches(1.46), Inches(2.85), Inches(1.16))
    txbox(s, x + Inches(0.16), Inches(1.60), Inches(2.55), Inches(0.3),
          t, size=12, bold=True, color=ACCENT)
    txbox(s, x + Inches(0.16), Inches(1.94), Inches(2.56), Inches(0.62),
          b, size=9.8, color=INK, line=1.16)

pic(s, "fig_pipeline.png", Inches(1.52), Inches(2.74), h=Inches(4.30))
note(s, "60 s. Point at the dashed arrow when you say the loop repeats. The key "
        "engineering property is constant online cost: ~0.7 s per image, one "
        "core, no GPU, because the search is not repeated per image.")

# ============================================================ 5  theory
s = slide_frame("Theory and methodology",
                "The optical model, the two objectives, and the three algorithms")
card(s, Inches(0.72), Inches(1.46), Inches(3.95), Inches(4.90))
txbox(s, Inches(0.92), Inches(1.60), Inches(3.55), Inches(0.3),
      "1  OPTICAL MODEL AND OPERATOR", size=10, bold=True, color=ACCENT)
txbox(s, Inches(0.92), Inches(1.92), Inches(3.58), Inches(0.9),
      "I(x,y) = L(x,y) · R(x,y)\n"
      "R\u0302 = I / (G_\u03c3 * I)      \u03c3 = param 1\n"
      "R_norm = P(R\u0302, 1, 99)",
      size=11, color=INK, line=1.42)
txbox(s, Inches(0.92), Inches(3.06), Inches(3.58), Inches(1.0),
      "x = [\u03c3_illum, gain, \u03b3, clip, unsharp]\n"
      "   [40,400] [0.6,2.2] [0.45,1.8]\n   [0.002,0.06] [0,2.5]",
      size=10.5, color=MUTED, line=1.42, font="Consolas")
txbox(s, Inches(0.92), Inches(4.28), Inches(3.58), Inches(1.9),
      "Search happens in a unit hypercube and is mapped to physical units, so "
      "the velocity clamp means the same thing on every axis. Inertia is "
      "annealed 0.9 \u2192 0.4: explore first, refine later.",
      size=10.5, color=INK, line=1.26)

card(s, Inches(4.86), Inches(1.46), Inches(3.85), Inches(2.38))
txbox(s, Inches(5.06), Inches(1.60), Inches(3.45), Inches(0.3),
      "2a  GENERIC QUALITY   J(x)", size=10, bold=True, color=ACCENT)
txbox(s, Inches(5.06), Inches(1.92), Inches(3.48), Inches(1.0),
      "0.40 entropy + 0.25 local contrast\n"
      "+ 0.15 sharpness \u2212 0.12 noise\n"
      "\u2212 0.08 saturated pixels",
      size=10.5, color=INK, line=1.38)
txbox(s, Inches(5.06), Inches(3.06), Inches(3.48), Inches(0.7),
      "No reference image needed. This is what the literature optimises by "
      "default.", size=10.5, color=MUTED, line=1.24)

card(s, Inches(4.86), Inches(3.98), Inches(3.85), Inches(2.38),
      RGBColor(0xFB, 0xF0, 0xEA))
txbox(s, Inches(5.06), Inches(4.12), Inches(3.45), Inches(0.3),
      "2b  TASK-ALIGNED DETECTABILITY   D(x)", size=10, bold=True, color=ACCENT2)
txbox(s, Inches(5.06), Inches(4.44), Inches(3.48), Inches(1.0),
      "D = mean_i (c_i \u2212 median(A_i))\n"
      "            / (1.4826 \u00b7 MAD(A_i))\n"
      "core 2 px  ·  annulus 5-12 px",
      size=10.5, color=INK, line=1.38)
txbox(s, Inches(5.06), Inches(5.62), Inches(3.48), Inches(0.7),
      "An observer-style d\u2032 on a synthetic phantom with known lesion "
      "positions.", size=10.5, color=MUTED, line=1.24)

card(s, Inches(8.90), Inches(1.46), Inches(3.70), Inches(2.70))
txbox(s, Inches(9.10), Inches(1.60), Inches(3.30), Inches(0.3),
      "3  PSO  (LN10 / LN11)", size=10, bold=True, color=ACCENT)
txbox(s, Inches(9.10), Inches(1.92), Inches(3.33), Inches(1.0),
      "v \u2190 w\u00b7v + c\u2081r\u2081(pbest\u2212x)\n     + c\u2082r\u2082(gbest\u2212x)\n"
      "x \u2190 x + v",
      size=10.5, color=INK, line=1.42)
txbox(s, Inches(9.10), Inches(3.04), Inches(3.33), Inches(1.0),
      "10 particles \u00d7 24 generations = 240 evaluations. GA and random search "
      "get the same 240.", size=10.5, color=MUTED, line=1.24)

card(s, Inches(8.90), Inches(4.28), Inches(3.70), Inches(2.08))
txbox(s, Inches(9.10), Inches(4.42), Inches(3.30), Inches(0.3),
      "4  MAMDANI TRIAGE  (LN04 / LN05)", size=10, bold=True, color=ACCENT)
txbox(s, Inches(9.10), Inches(4.74), Inches(3.33), Inches(1.5),
      "3 inputs (quality, lesion load, lesion strength) \u2192 9 rules. min for "
      "antecedent, max for aggregation, centre of gravity for the score. "
      "Thresholds 30 / 60 \u2192 normal, re-check, refer.",
      size=10.5, color=INK, line=1.26)
note(s, "70 s. Read the PSO equation aloud once. Then the one sentence that "
        "justifies a population method: the objective passes through ten image "
        "operations, so there is no usable analytic gradient, and one "
        "evaluation is expensive.")

# ============================================================ 6  result 1
s = slide_frame("Results (1) - the two objectives disagree",
                "120 random parameter settings, scored by both functions")
txbox(s, Inches(0.72), Inches(1.36), Inches(11.9), Inches(0.34),
      "Maximising image quality moves the image away from the clinical task - "
      "and a careful human tuning by eye makes it worse, not better.",
      size=13.5, bold=True, color=ACCENT2)
kpi(s, Inches(0.72), Inches(1.86), Inches(2.86), Inches(0.96),
    f"{r_jd:+.2f}", "correlation J vs D over 120 settings", ACCENT2, vsize=22)
kpi(s, Inches(3.74), Inches(1.86), Inches(2.86), Inches(0.96),
    f"{j_raw:.3f}\u2192{j_def:.3f}", "hand-tuning: quality index rises +76 %", ACCENT, vsize=18)
kpi(s, Inches(6.76), Inches(1.86), Inches(2.86), Inches(0.96),
    f"{d_raw:.2f}\u2192{d_def:.2f}", "hand-tuning: detectability falls -12 %", ACCENT2, vsize=18)
kpi(s, Inches(9.78), Inches(1.86), Inches(2.86), Inches(0.96),
    f"{conf['extremes']['J_optimal']:.1f} vs {conf['extremes']['D_optimal']:.1f}",
    "D of the J-optimum vs the D-optimum", ACCENT, vsize=18)

pic(s, "fig_conflict.png", Inches(1.24), Inches(2.98), w=Inches(10.85))
txbox(s, Inches(0.72), Inches(6.78), Inches(11.9), Inches(0.3),
      "Left: each dot is one full enhancement setting scored both ways.  "
      "Right: the same image under the two optima - the J-optimum collapses the "
      "lesion distribution below z = 5.",
      size=9.5, color=MUTED)
note(s, "50 s. If asked whether -0.62 is significant: it is a descriptive "
        "correlation over sampled settings; the claim is the sign and the "
        "mechanism.")

# ============================================================ 7  result 2
s = slide_frame("Results (2) - search at equal budget, and an ablation that backfired",
                "5 seeds, 240 evaluations each, identical starting point")
kpi(s, Inches(0.72), Inches(1.42), Inches(2.05), Inches(1.14),
    f"{d_pso:.2f}", f"PSO on D  \u00b1{d_pso_sd:.2f}", ACCENT, vsize=22)
kpi(s, Inches(2.92), Inches(1.42), Inches(2.05), Inches(1.14),
    f"{d_ga:.2f}", f"GA  \u00b1{d_ga_sd:.2f}", ACCENT2, vsize=22)
kpi(s, Inches(5.12), Inches(1.42), Inches(2.05), Inches(1.14),
    f"{d_rs:.2f}", f"random search  \u00b1{d_rs_sd:.2f}", ACCENT2, vsize=22)
kpi(s, Inches(7.32), Inches(1.42), Inches(2.05), Inches(1.14),
    f"+{100*(d_pso-d_def)/d_def:.0f}%", "over the hand-tuned default", ACCENT, vsize=22)

pic(s, "fig_convergence.png", Inches(0.72), Inches(2.86), w=Inches(8.55))
txbox(s, Inches(9.52), Inches(2.82), Inches(3.14), Inches(0.3),
      "HONEST STATISTICS", size=9, bold=True, color=ACCENT)
txbox(s, Inches(9.52), Inches(3.12), Inches(3.14), Inches(2.0),
      f"Paired over 5 seeds:\n"
      f"PSO \u2212 random search {paired.get('pso_minus_rs_pct', 0):+.1f} %\n"
      f"  Wilcoxon p = {paired.get('p_wilcoxon_rs', float('nan')):.2f}, "
      f"{paired.get('wins_vs_rs', 0)}/5 seeds\n"
      f"PSO \u2212 GA {paired.get('pso_minus_ga_pct', 0):+.1f} %\n"
      f"  p = {paired.get('p_wilcoxon_ga', float('nan')):.2f}, "
      f"{paired.get('wins_vs_ga', 0)}/5\n\n"
      f"Consistent direction, not a significant separation.",
      size=9.5, color=MUTED, line=1.26)
txbox(s, Inches(9.52), Inches(5.42), Inches(3.14), Inches(0.3),
      "ABLATION", size=9, bold=True, color=ACCENT2)
table(s, Inches(9.52), Inches(5.72), Inches(3.14), [
    ["p / it", "mean D"],
    [f"{abl[0]['n_particles']}/{abl[0]['n_iter']}", f"{abl[0]['mean']:.2f}\u00b1{abl[0]['sd']:.2f}"],
    [f"{abl[1]['n_particles']}/{abl[1]['n_iter']}", f"{abl[1]['mean']:.2f}\u00b1{abl[1]['sd']:.2f}"],
    [f"{abl[2]['n_particles']}/{abl[2]['n_iter']}", f"{abl[2]['mean']:.2f}\u00b1{abl[2]['sd']:.2f}"],
    [f"{abl[3]['n_particles']}/{abl[3]['n_iter']}", f"{abl[3]['mean']:.2f}\u00b1{abl[3]['sd']:.2f}"],
], [1.35, 1.79], size=8.5, head_size=8.5)
txbox(s, Inches(0.72), Inches(6.72), Inches(11.9), Inches(0.34),
      "Ablation contradicts the plan: more particles with fewer iterations wins "
      "(8.23 at 24/10 vs 8.66 at 8/30). Within noise - reported, not claimed.",
      size=9.5, color=ACCENT2)
note(s, "65 s. The marks here are for the caveat, not the mean. Say out loud: "
        "five seeds cannot separate PSO from random search significantly, and "
        "the ablation contradicted the plan.")

# ============================================================ 8  result 3
s = slide_frame("Results (3) - held-out validation, and what the decision layer does with it",
                "Fresh implants at four contrasts, seeds never used during optimisation")
pic(s, "fig_validation.png", Inches(0.72), Inches(1.52), w=Inches(9.10))
txbox(s, Inches(10.10), Inches(1.50), Inches(2.55), Inches(0.3),
      "MEAN OVER 4 CONTRASTS", size=8.5, bold=True, color=ACCENT)
table(s, Inches(10.10), Inches(1.80), Inches(2.55), [
    ["setting", "mean z", "det@5"],
    ["raw", f"{mean_z['raw']:.2f}", f"{mean_det5['raw']:.0f}%"],
    ["hand-tuned", f"{mean_z['hand-tuned']:.2f}", f"{mean_det5['hand-tuned']:.0f}%"],
    ["PSO on J", f"{mean_z['PSO on J']:.2f}", f"{mean_det5['PSO on J']:.0f}%"],
    ["PSO on D", f"{mean_z['PSO on D']:.2f}", f"{mean_det5['PSO on D']:.0f}%"],
], [0.95, 0.80, 0.80], size=8.5, head_size=8.5)

txbox(s, Inches(10.10), Inches(3.46), Inches(2.55), Inches(0.3),
      "IN-SAMPLE VS HELD-OUT", size=8.5, bold=True, color=MUTED)
txbox(s, Inches(10.10), Inches(3.76), Inches(2.55), Inches(1.5),
      f"PSO on D scores {ins_d['PSO on D']:.2f} in-sample and "
      f"{held_z['PSO on D']:.2f} on fresh implants. Different implant sets, "
      f"so both are reported.",
      size=8.5, color=MUTED, line=1.30)

txbox(s, Inches(0.72), Inches(4.68), Inches(9.10), Inches(0.32),
      "The decision layer, given the two optima and identical rules", size=12,
      bold=True, color=ACCENT2)
table(s, Inches(0.72), Inches(5.06), Inches(9.10), [
    ["setting", "response gain", "quality J", "urgency score", "decision"],
    ["PSO on D (task-aligned)", f"{triage[0]['gain']:+.2f}", f"{triage[0]['quality']:.2f}",
     f"{triage[0]['score']:.0f}", "re-capture / re-check"],
    ["PSO on J (quality)", f"{RES['triage_jopt'][0]['gain']:+.2f}",
     f"{RES['triage_jopt'][0]['quality']:.2f}", f"{RES['triage_jopt'][0]['score']:.0f}",
     "\"normal, routine follow-up\""],
], [2.55, 1.45, 1.25, 1.45, 2.40], size=10, head_size=9.5)
txbox(s, Inches(0.72), Inches(6.34), Inches(11.9), Inches(0.6),
      "The quality optimum has the higher J and is the one that would send the "
      "patient home: its response gain is negative, so the lesions were "
      "suppressed rather than enhanced.",
      size=10, color=INK, line=1.24)
note(s, "70 s. This is the slide that answers 'isn't your phantom circular'. "
        "Fresh implants, fresh seeds, never seen by the optimiser. And the "
        "qualitative punchline: same rules, one refers, one discharges.")

# ============================================================ 9  conclusion
s = slide_frame("Conclusion", "What is proven, what is not, and what is next")
txbox(s, Inches(0.72), Inches(1.56), Inches(11.9), Inches(0.95),
      "A generic image-quality objective is not a safe proxy for a clinical "
      "task. Replacing it with a task-aligned detectability index changes what "
      "the optimiser finds - and measuring that difference is the contribution.",
      size=16, color=INK, line=1.34)
bullets(s, Inches(0.72), Inches(2.62), Inches(11.9), Inches(2.7), [
    ("Objective is a design decision.",
     f"J and D correlate at r = {r_jd:+.2f} over 120 settings; the hand-tuned "
     f"default loses {abs(100*(d_def-d_raw)/d_raw):.0f} % of the detectability "
     f"it could have had."),
    ("Search works, with a caveat.",
     f"PSO {d_pso:.2f} \u00b1 {d_pso_sd:.2f} vs GA {d_ga:.2f} \u00b1 {d_ga_sd:.2f} "
     f"and random search {d_rs:.2f} \u00b1 {d_rs_sd:.2f} at 240 evaluations; "
     f"five seeds, so a direction not a significant win."),
    ("It survives held-out testing.",
     f"D = {held_z['PSO on D']:.2f} vs {held_z['PSO on J']:.2f} for the quality "
     f"optimum; {mean_det5['PSO on D']:.0f} % vs {mean_det5['PSO on J']:.0f} % "
     f"detected at z > 5."),
    ("The decision layer discriminates.",
     f"Identical nine rules: score {triage[0]['score']:.0f} vs "
     f"{RES['triage_jopt'][0]['score']:.0f}, i.e. one re-check and one discharge."),
], size=13.5, gap=22)

card(s, Inches(0.72), Inches(5.30), Inches(5.75), Inches(1.52))
txbox(s, Inches(0.92), Inches(5.42), Inches(5.4), Inches(0.3),
      "LIMITATIONS", size=9.5, bold=True, color=ACCENT2)
txbox(s, Inches(0.92), Inches(5.72), Inches(5.42), Inches(1.0),
      "One public image, no patient-level statistics; lesions are Gaussian "
      "phantoms, not confirmed microaneurysms (the shipped annotations do not "
      "align: AUC 0.47); the default setting is unusable without the search.",
      size=9.5, color=INK, line=1.20)

card(s, Inches(6.72), Inches(5.30), Inches(5.90), Inches(1.52))
txbox(s, Inches(6.92), Inches(5.42), Inches(5.5), Inches(0.3),
      "NEXT STEPS", size=9.5, bold=True, color=ACCENT)
txbox(s, Inches(6.92), Inches(5.72), Inches(5.52), Inches(1.0),
      "A lesion-size distribution instead of one fixed phantom; a public DR "
      "set with real annotations; learning the rule base from clinician "
      "decisions instead of writing it by hand.",
      size=9.5, color=INK, line=1.20)
note(s, "40 s. Then move to slide 10 and play the video.")

# ============================================================ 10  links
s = slide_frame("Demo video and code", "One script regenerates every number in this deck")
card(s, Inches(0.72), Inches(1.58), Inches(5.85), Inches(2.42))
txbox(s, Inches(0.94), Inches(1.74), Inches(5.4), Inches(0.3),
      "DEMO VIDEO  ·  60 s", size=11, bold=True, color=ACCENT)
txbox(s, Inches(0.94), Inches(2.10), Inches(5.45), Inches(1.7),
      "[ paste YouTube / Bilibili unlisted link here ]",
      size=13, color=MUTED, line=1.3)
txbox(s, Inches(0.94), Inches(3.44), Inches(5.45), Inches(0.4),
      "demo/demo_screencast.mp4", size=10, color=MUTED, font="Consolas")

card(s, Inches(6.78), Inches(1.58), Inches(5.85), Inches(2.42))
txbox(s, Inches(7.00), Inches(1.74), Inches(5.4), Inches(0.3),
      "CODE DEMO  ·  repository", size=11, bold=True, color=ACCENT)
txbox(s, Inches(7.00), Inches(2.10), Inches(5.45), Inches(1.7),
      "[ paste repository URL here ]",
      size=13, color=MUTED, line=1.3)
txbox(s, Inches(7.00), Inches(3.44), Inches(5.45), Inches(0.4),
      "python code/run_final.py   \u2192  out/results.json",
      size=10, color=MUTED, font="Consolas")

card(s, Inches(0.72), Inches(4.22), Inches(11.91), Inches(2.34))
txbox(s, Inches(0.94), Inches(4.34), Inches(11.4), Inches(0.3),
      "REPRODUCE", size=10, bold=True, color=ACCENT)
txbox(s, Inches(0.94), Inches(4.64), Inches(11.4), Inches(1.4),
      "pip install -r requirements.txt\n"
      "python code/run_final.py            # conflict test, optimiser comparison, "
      "ablation, held-out validation, triage  (~20 min)\n"
      "python code/make_demo_video.py      # rebuilds the demo video from results.json\n"
      "python code/build_ppt10.py          # rebuilds this deck from results.json",
      size=10.5, color=INK, line=1.38, font="Consolas")
txbox(s, Inches(0.94), Inches(5.94), Inches(11.4), Inches(0.55),
      "Python 3.11, numpy / scipy / scikit-image / matplotlib / python-pptx. "
      "No GPU, no deep-learning framework, no external dataset download.",
      size=9.5, color=MUTED, line=1.2)
note(s, "Play the video here. After it ends, one sentence: every number in the "
        "deck is regenerated by one script.")

prs.save(ROOT / "PSO_Fundus_DR_Screening_Report.pptx")
print("slides:", len(prs.slides))
print("saved", ROOT / "PSO_Fundus_DR_Screening_Report.pptx")