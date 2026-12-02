"""Make figs/fig_pipeline.png -- the system / data-flow diagram for the deck."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figs"
FIG.mkdir(exist_ok=True)

INK = "#141B2C"
ACCENT = "#0E6B8A"
ACCENT2 = "#C25E2A"
GREY = "#8A93A6"
LIGHT = "#EAF1F5"
LIGHT2 = "#FBF0EA"

fig, ax = plt.subplots(figsize=(13.2, 6.0), dpi=200)
ax.set_xlim(0, 13.2)
ax.set_ylim(0.72, 6.0)
ax.axis("off")


def box(x, y, w, h, title, body, edge=ACCENT, face=LIGHT, tsize=10.5, bsize=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                linewidth=1.6, edgecolor=edge, facecolor=face,
                                zorder=3))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=tsize, fontweight="bold", color=INK, zorder=4)
    ax.text(x + w / 2, y + h / 2 - 0.20, body, ha="center", va="center",
            fontsize=bsize, color=INK, linespacing=1.45, zorder=4)


def arrow(p, q, color=ACCENT, style="-|>", lw=1.6, cs="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=15,
                                 linewidth=lw, color=color,
                                 connectionstyle=cs, zorder=2))


# ---- online (per-image) lane -------------------------------------------------
ax.text(0.22, 5.72, "ONLINE  —  per-image screening path", fontsize=9.6,
        color=ACCENT2, fontweight="bold")

box(0.20, 3.85, 2.45, 1.40, "1  Input & preprocessing",
    "green channel (Hb absorption\n540-570 nm), circular FOV mask")
box(3.00, 3.85, 2.90, 1.40, "2  Parameterised enhancement",
    "flat-field (Gaussian illum.) x gain\nx gamma -> CLAHE -> unsharp")
box(6.25, 3.85, 2.75, 1.40, "3  Lesion response map",
    "vessel suppression (Frangi mask)\n+ DoG band-pass, peak picking")

arrow((2.68, 4.55), (2.97, 4.55))
arrow((5.93, 4.55), (6.22, 4.55))

# ---- offline optimisation loop ----------------------------------------------
box(9.45, 3.85, 3.55, 1.40, "4  Objective  D(x)  [offline]",
    "observer-style d' on implanted phantoms\ncore-vs-annulus robust z   (J(x) = control)",
    edge=ACCENT2, face=LIGHT2, bsize=7.9)

arrow((9.02, 4.55), (9.42, 4.55), color=ACCENT2)
# feedback loop back to stage 2 (dashed, dips below the ONLINE row)
ax.add_patch(FancyArrowPatch((9.60, 3.85), (4.45, 3.85),
                             arrowstyle="-|>", mutation_scale=15, linewidth=1.6,
                             color=ACCENT2, linestyle=(0, (5, 2)),
                             connectionstyle="arc3,rad=0.22", zorder=2))
ax.text(6.90, 3.42, "PSO / GA / random search  ->  x*    (240 evaluations per optimiser)",
        fontsize=8.4, color=ACCENT2, ha="center", va="center", style="italic",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none"), zorder=5)

# ---- lane 2: decision --------------------------------------------------------
ax.text(0.22, 3.00, "DECISION  —  referral triage", fontsize=9.6,
        color=ACCENT2, fontweight="bold")

box(6.25, 0.95, 2.75, 1.45, "5  Lesion statistics",
    "count, mean response, image quality J\n-> fuzzy inputs")
box(3.00, 0.95, 2.90, 1.45, "6  Mamdani fuzzy inference",
    "9 IF-THEN rules, min / max, centroid\n-> urgency score 0-100")
box(0.20, 0.95, 2.45, 1.45, "7  Decision",
    "normal  <  30\nre-check  30-60\nrefer  >  60", bsize=8.6)

arrow((7.62, 3.83), (7.62, 2.42))
arrow((6.22, 1.67), (5.95, 1.67))
arrow((2.97, 1.67), (2.68, 1.67))

# ---- legend ------------------------------------------------------------------
ax.text(9.45, 3.10, "Two loops", fontsize=9.4, fontweight="bold", color=INK,
        va="center")
ax.text(9.45, 2.66, "offline: x is searched once on a\n"
                    "representative image of the protocol,\n"
                    "then frozen.",
        fontsize=8.2, color=INK, linespacing=1.5, va="top")
ax.text(9.45, 1.72, "online: the frozen x* is applied to\n"
                    "every new image, so inference cost\n"
                    "stays constant (no per-image search).",
        fontsize=8.2, color=INK, linespacing=1.5, va="top")

fig.tight_layout()
fig.savefig(FIG / "fig_pipeline.png", bbox_inches="tight", facecolor="white")
print("saved", FIG / "fig_pipeline.png")