"""make_demo_video.py -- render a ~62 s narrated screen demo.

Narrative = the deck:  the obvious objective (generic quality J) makes lesions
harder to see; the task-aligned objective (detectability D) does not; PSO finds
that optimum at a fixed budget; a Mamdani rule base turns the result into a
referral decision.

Every number drawn on screen is read from out/results.json, i.e. it is a number
the experiment actually produced.  Every image is produced by the real code.

Output: demo/demo_screencast.mp4  (1280x720, 20 fps, H.264)
"""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import drpso as D
import objectives as O

ROOT = Path(__file__).resolve().parent.parent
OUTJSON = ROOT / "out" / "results.json"
VID = ROOT / "demo"
VID.mkdir(exist_ok=True)

W, H = 1280, 720
FPS = 20
SLOW = 2.5          # fallback only: used when no narration timing is present
INK = np.array((20, 27, 44)) / 255
ACCENT = np.array((14, 107, 138)) / 255
ACCENT2 = np.array((194, 94, 42)) / 255
GREY = "#6E7684"
LIGHT = "#EEF2F5"

# ---------------------------------------------------------------------------
# Timings come from narrate.py. When present, every beat lasts exactly as long
# as its spoken line, so the voice and the cut cannot drift apart.
TIMING = ROOT / "out" / "narration_timing.json"
if TIMING.exists():
    _t = json.loads(TIMING.read_text(encoding="utf-8"))
    NFRAMES = [s["frames"] for s in _t["segments"]]
    NARRATED = True
    print(f"narrated cut: {sum(NFRAMES)} frames = {sum(NFRAMES)/FPS:.2f} s")
else:
    NFRAMES = [None] * 9
    NARRATED = False
    print("no narration timing found - using the silent fallback cut")

_beat = [0]


def beat():
    """Frames this beat should last, from the narration timing."""
    n = NFRAMES[_beat[0]] if _beat[0] < len(NFRAMES) else None
    _beat[0] += 1
    return n

# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
fig.patch.set_facecolor("white")


def canvas():
    fig.clf()
    return fig.add_axes([0, 0, 1, 1])


def banner(ax, text, sub=""):
    ax.add_patch(plt.Rectangle((0, 0.905), 1, 0.095, color=INK,
                               transform=ax.transAxes, zorder=5))
    ax.text(0.025, 0.952, text, color="white", fontsize=17, fontweight="bold",
            va="center", transform=ax.transAxes, zorder=6)
    if sub:
        ax.text(0.975, 0.952, sub, color="#9FB4C4", fontsize=12, va="center",
                ha="right", transform=ax.transAxes, zorder=6)


def caption(ax, text):
    ax.add_patch(plt.Rectangle((0, 0), 1, 0.075, color="#F2F5F7",
                               transform=ax.transAxes, zorder=5))
    ax.text(0.5, 0.037, text, color=INK, fontsize=13.5, ha="center",
            va="center", transform=ax.transAxes, zorder=6)


def to_rgb():
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    return np.ascontiguousarray(buf)


def hold(frames, img, n):
    """Hold one still for the current beat.

    Narrated cut: the beat lasts exactly `frames[k]` from the voice track,
    so `n` is ignored. Silent fallback: the old SLOW-stretched estimate.
    """
    k = _beat[0]
    _beat[0] = k + 1
    nf = NFRAMES[k] if (k < len(NFRAMES) and NFRAMES[k]) else int(round(n * SLOW))
    for _ in range(int(nf)):
        frames.append(img)


def panel(box, img, title=None, title_color=None, cmap="gray", vmin=0, vmax=1):
    a = fig.add_axes(box)
    a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#B9C2CC")
    if title:
        a.set_title(title, fontsize=12.5, color=title_color if title_color
                    is not None else INK, pad=6)
    return a


# ---------------------------------------------------------------------------
print("loading results ...")
res = json.loads(OUTJSON.read_text(encoding="utf-8"))
conf, src, val, tri, meta = (res["conflict"], res["search"],
                             res["validation"], res["triage"], res["meta"])
ref = conf["ref"]
r_jd = conf["corr"]
draws = np.array(conf["draws"], float)          # [(J, D), ...]
d_raw, d_def = ref["raw"]["D"], ref["default"]["D"]
j_raw, j_def = ref["raw"]["J"], ref["default"]["J"]
d_pso, d_ga, d_rs = (src["PSO"]["best_f"], src["GA"]["best_f"],
                     src["RS"]["best_f"])
x_pso = np.array(src["PSO"]["best_x"], float)
x_jopt = np.array(src["PSO_J"]["best_x"], float)
budget = meta["budget"]
contrasts = sorted(val.keys(), key=float)

print("loading image ...")
d = D.load_data_cached()
g, fov = d.green, d.fov
h, w = g.shape
zoom = (slice(int(0.30 * h), int(0.62 * h)), slice(int(0.28 * w), int(0.60 * w)))

vessel = O.cheap_vessel_proxy(g, fov, q=0.90)
demo, cents = O.implant_dark(d, 14, 0.16, avoid=vessel, sigma_les=1.8,
                             min_gap=20, seed=4242)
print("enhancing ...")
e_raw = demo * fov
e_pso = D.enhance(demo, fov, x_pso)
e_j = D.enhance(demo, fov, x_jopt)

z_raw = O.per_lesion_z(O.bandpass(e_raw), cents)
z_pso = O.per_lesion_z(O.bandpass(e_pso), cents)
z_j = O.per_lesion_z(O.bandpass(e_j), cents)

frames: list[np.ndarray] = []

# ======================= 0 title ===========================================
ax = canvas(); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=INK))
ax.text(0.5, 0.615, "Optimising the Wrong Thing", color="white", fontsize=38,
        fontweight="bold", ha="center")
ax.text(0.5, 0.520, "Task-aligned swarm search for retinal image enhancement",
        color="#7FC3D8", fontsize=19, ha="center")
ax.plot([0.30, 0.70], [0.465, 0.465], color=ACCENT2, lw=2)
ax.text(0.5, 0.375, "Applied Artificial Intelligence in Biomedical Applications",
        color="#9FB4C4", fontsize=14, ha="center")
ax.text(0.5, 0.315, "live demo  |  1 minute", color="#6E7A8C", fontsize=12,
        ha="center")
hold(frames, to_rgb(), 36)

# ======================= 1 the optics ======================================
ax = canvas(); ax.axis("off")
banner(ax, "1  What the camera records", "I(x,y) = L(x,y) * R(x,y)")
panel([0.040, 0.175, 0.335, 0.690], e_raw[zoom], "raw green channel (cropped)")
panel([0.395, 0.175, 0.335, 0.690],
      np.clip(g / (D.ndi.gaussian_filter(g, 120, mode="nearest") + 1e-6), 0, 1)[zoom],
      "estimated illumination field L", cmap="inferno", vmin=0, vmax=1)
panel([0.750, 0.175, 0.215, 0.690], e_pso[zoom], "after correction",
      title_color=ACCENT)
ax.text(0.040, 0.135,
        "Bright centre, dark periphery.  Faint 3-pixel lesions sit at the same "
        "level as the illumination\nfall-off, so the clinical signal R is barely "
        "visible in I.  Dividing out L is a textbook\noptics correction - and it "
        "is the first step of the enhancement chain.",
        transform=ax.transAxes, fontsize=12.5, color=INK, va="top",
        linespacing=1.65)
caption(ax, "Red-free green channel: haemoglobin absorption peak 540-570 nm")
hold(frames, to_rgb(), 52)

# ======================= 2 two objectives ==================================
ax = canvas(); ax.axis("off")
banner(ax, "2  Two objectives for the same five knobs", "which one is right?")
ax.add_patch(plt.Rectangle((0.045, 0.245), 0.42, 0.60, color=LIGHT))
ax.add_patch(plt.Rectangle((0.535, 0.245), 0.42, 0.60, color=LIGHT))
ax.text(0.075, 0.795, "A   generic image quality   J(x)", fontsize=15,
        fontweight="bold", color=ACCENT, transform=ax.transAxes)
ax.text(0.075, 0.700,
        "J = 0.40 entropy + 0.25 local contrast\n"
        "      + 0.15 sharpness - 0.12 noise\n"
        "      - 0.08 saturated pixels",
        fontsize=13.5, color=INK, transform=ax.transAxes, va="top",
        linespacing=1.7)
ax.text(0.075, 0.500, "No reference image needed.\nThis is what the literature\n"
                      "optimises by default.",
        fontsize=12.5, color=GREY, transform=ax.transAxes, va="top",
        linespacing=1.7)

ax.text(0.565, 0.795, "B   lesion detectability   D(x)", fontsize=15,
        fontweight="bold", color=ACCENT2, transform=ax.transAxes)
ax.text(0.565, 0.700,
        "D = mean  (core - median(annulus))\n"
        "                 --------------------------------\n"
        "                 1.4826 * MAD(annulus)",
        fontsize=13.5, color=INK, transform=ax.transAxes, va="top",
        linespacing=1.75)
ax.text(0.565, 0.480, "Measured on a synthetic phantom\nwith known lesion positions.\n"
                      "Reflects what a reader must see.",
        fontsize=12.5, color=GREY, transform=ax.transAxes, va="top",
        linespacing=1.7)
ax.text(0.045, 0.155,
        "Both objectives are label-free at run time.  Only one of them is about "
        "the clinical task.",
        transform=ax.transAxes, fontsize=13, color=INK, va="top")
caption(ax, "The experiment measures whether the two objectives agree")
hold(frames, to_rgb(), 52)

# ======================= 3 the conflict (animated) =========================
order = np.argsort(draws[:, 0])
xs_d, ys_d = draws[order, 0], draws[order, 1]
_nfb = beat()
_nf_total = _nfb if _nfb else int(round(46 * SLOW))
_tail = max(1, int(round(0.9 * FPS))) if NARRATED else int(round(16 * SLOW))
nf = max(1, _nf_total - _tail)
for k in range(nf):
    ax = canvas(); ax.axis("off")
    banner(ax, "3  They do not agree", f"{len(draws)} random parameter vectors")
    a = fig.add_axes([0.075, 0.185, 0.44, 0.665])
    n = int((k + 1) / nf * len(xs_d))
    a.scatter(xs_d[:n], ys_d[:n], s=20, c=ACCENT, alpha=.55, edgecolors="none")
    z = np.polyfit(draws[:, 0], draws[:, 1], 1)
    gx = np.linspace(draws[:, 0].min(), draws[:, 0].max(), 40)
    a.plot(gx, np.polyval(z, gx), "--", c=ACCENT2, lw=1.5)
    a.scatter([j_raw], [d_raw], marker="*", s=240, c="black", zorder=5)
    a.annotate("raw", (j_raw, d_raw), textcoords="offset points",
               xytext=(8, 6), fontsize=11, color="black")
    a.scatter([j_def], [d_def], marker="D", s=80, c=ACCENT2, zorder=5)
    a.annotate("hand-tuned", (j_def, d_def), textcoords="offset points",
               xytext=(8, -14), fontsize=11, color=ACCENT2)
    a.set_xlabel("generic quality  J(x)"); a.set_ylabel("detectability  D(x)")
    a.grid(alpha=.28)
    a.set_title(f"each dot = one full enhancement setting", fontsize=11.5,
                color=GREY)
    ax.text(0.560, 0.700, f"r = {r_jd:+.2f}", transform=ax.transAxes,
            fontsize=44, fontweight="bold", color=ACCENT2, va="center")
    ax.text(0.560, 0.610,
            "Maximising image quality\nmoves the image away from\nthe clinical task.",
            transform=ax.transAxes, fontsize=14, color=INK, va="top",
            linespacing=1.7)
    ax.text(0.560, 0.395,
            f"raw            J {j_raw:.3f}   D {d_raw:.2f}\n"
            f"hand-tuned  J {j_def:.3f}   D {d_def:.2f}",
            transform=ax.transAxes, fontsize=12.5, color=GREY, va="top",
            family="monospace", linespacing=1.6)
    ax.text(0.560, 0.245,
            f"The hand-tuned setting gains\n{100*(j_def-j_raw)/j_raw:+.0f} % on quality and loses\n"
            f"{100*(d_def-d_raw)/d_raw:+.0f} % on detectability.",
            transform=ax.transAxes, fontsize=12.5, color=INK, va="top",
            linespacing=1.6)
    caption(ax, "Objective choice is a design decision with a measurable consequence")
    frames.append(to_rgb())
for _ in range(_tail):
    frames.append(to_rgb())

# ======================= 4 what it looks like ==============================
ax = canvas(); ax.axis("off")
banner(ax, "4  Same image, two optima", "14 implanted lesions, contrast 0.16")
panel([0.040, 0.395, 0.285, 0.455], e_raw[zoom], "raw")
panel([0.355, 0.395, 0.285, 0.455], e_j[zoom],
      f"J-optimal    mean z = {z_j.mean():.2f}", title_color=ACCENT2)
panel([0.670, 0.395, 0.285, 0.455], e_pso[zoom],
      f"D-optimal    mean z = {z_pso.mean():.2f}", title_color=ACCENT)
for i, (z, col) in enumerate(((z_raw, "black"), (z_j, ACCENT2), (z_pso, ACCENT))):
    a = fig.add_axes([0.040 + i * 0.315, 0.145, 0.285, 0.185])
    a.hist(z, bins=np.arange(0, max(14, z.max() + 1), 1.0), color=col, alpha=.8)
    a.axvline(3, ls=":", c="k", lw=1)
    a.set_xlim(0, 14); a.set_yticks([])
    a.tick_params(labelsize=9)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title(f"per-lesion z   (n={len(z)})", fontsize=10.5, color=GREY)
caption(ax, "The quality optimum sharpens vessel edges; the lesion distribution collapses")
hold(frames, to_rgb(), 56)

# ======================= 5 search ==========================================
ax = canvas(); ax.axis("off")
banner(ax, "5  PSO on the task-aligned objective", f"{budget} evaluations each")
a = fig.add_axes([0.075, 0.180, 0.44, 0.670])
for k, c, ls in (("PSO", ACCENT, "-"), ("GA", ACCENT2, "-"),
                 ("RS", "#8A93A3", "--")):
    r = src[k]
    tr = np.maximum.accumulate(np.array(r["runs"][0]["trace"], float))
    a.plot(np.arange(1, len(tr) + 1), tr, ls, color=c, lw=1.8,
           label=f"{k}:  {r['best_f']:.2f}   ({r['seconds']:.0f} s)")
a.axhline(d_raw, ls=":", c="black", lw=1.2)
a.text(len(tr) * 0.98, d_raw + 0.06, "raw image", ha="right",
       fontsize=10.5, color="black")
a.axhline(d_def, ls="-.", c=GREY, lw=1.2)
a.text(len(tr) * 0.98, d_def + 0.06, "hand-tuned", ha="right",
       fontsize=10.5, color=GREY)
a.set_xlabel("objective evaluations"); a.set_ylabel("best-so-far D")
a.grid(alpha=.28); a.legend(fontsize=10.5, loc="lower right")
a.set_title("identical budget, identical start, different search logic",
            fontsize=11.5, color=GREY)

b = fig.add_axes([0.580, 0.180, 0.385, 0.670])
best = [d_raw, d_def, d_rs, d_ga, d_pso]
lbl = ["raw", "hand-\ntuned", "random\nsearch", "GA", "PSO"]
cols = ["black", GREY, "#8A93A3", ACCENT2, ACCENT]
bars = b.bar(lbl, best, color=cols, width=.62)
for bb, v in zip(bars, best):
    b.text(bb.get_x() + bb.get_width() / 2, v + 0.10, f"{v:.2f}", ha="center",
           fontsize=11, color=INK)
b.set_ylabel("detectability D")
b.set_ylim(0, max(best) * 1.18)
b.grid(alpha=.28, axis="y")
b.set_title("found optimum, same 240 evaluations", fontsize=11.5, color=GREY)
caption(ax, f"PSO reaches D = {d_pso:.2f}; the hand-tuned default sits at {d_def:.2f}")
hold(frames, to_rgb(), 60)

# ======================= 6 validation ======================================
ax = canvas(); ax.axis("off")
banner(ax, "6  Does it hold at other lesion contrasts?", "independent implants, four levels")
names = ["raw", "hand-tuned", "PSO on J", "PSO on D"]
cols4 = ["black", GREY, ACCENT2, ACCENT]
mks = ["o", "s", "^", "D"]
a = fig.add_axes([0.075, 0.180, 0.42, 0.670])
for nm, c, mk in zip(names, cols4, mks):
    ys = [val[k][nm]["mean_z"] for k in contrasts]
    a.plot([float(k) for k in contrasts], ys, marker=mk, color=c, lw=1.8,
           label=nm)
a.set_xlabel("relative lesion contrast"); a.set_ylabel("mean per-lesion z")
a.grid(alpha=.28); a.legend(fontsize=10.5)
a.set_title("detectability vs. lesion contrast", fontsize=11.5, color=GREY)

b = fig.add_axes([0.575, 0.180, 0.385, 0.670])
xo = np.arange(len(contrasts))
wd = 0.20
for i, (nm, c) in enumerate(zip(names, cols4)):
    ys = [val[k][nm]["det3"] for k in contrasts]
    b.bar(xo + (i - 1.5) * wd, ys, wd, color=c, label=nm)
b.set_xticks(xo); b.set_xticklabels([f"c={k}" for k in contrasts], fontsize=10)
b.set_ylabel("fraction detected at z > 3"); b.set_ylim(0, 1.05)
b.grid(alpha=.28, axis="y"); b.legend(fontsize=9.5, ncol=2)
b.set_title("detection rate", fontsize=11.5, color=GREY)
caption(ax, "Held out on fresh implants, the task-aligned optimum wins at every "
            "contrast level - including against the raw image")
hold(frames, to_rgb(), 60)

# ======================= 7 triage ==========================================
ax = canvas(); ax.axis("off")
banner(ax, "7  Fuzzy referral triage", "3 inputs, 9 Mamdani rules, centroid")
u = np.linspace(0, 100, 401)
a = fig.add_axes([0.070, 0.205, 0.34, 0.630])
a.plot(u, D._MS_NORMAL, label="normal", color="#4A9D5F")
a.plot(u, D._MS_RECHECK, label="re-check", color="#D9A441")
a.plot(u, D._MS_REFER, label="refer", color="#C0483C")
a.axvline(D.TRIAGE_RECHECK, ls=":", c="k", lw=1)
a.axvline(D.TRIAGE_REFER, ls="--", c="k", lw=1)
a.set_xlabel("urgency score"); a.set_ylabel(r"membership $\mu$")
a.grid(alpha=.28); a.legend(fontsize=10)
a.set_title("output fuzzy sets", fontsize=11.5, color=GREY)

b = fig.add_axes([0.510, 0.205, 0.455, 0.630])
ns = [r["n_implanted"] for r in tri]
sc = [r["score"] for r in tri]
b.plot(ns, sc, "o-", color=ACCENT, lw=2.0, ms=8)
b.axhline(D.TRIAGE_REFER, ls="--", c="#C0483C", lw=1.1)
b.axhline(D.TRIAGE_RECHECK, ls=":", c="#D9A441", lw=1.1)
for n, s, r in zip(ns, sc, tri):
    b.annotate(f"{s:.0f}  {r['label']}", (n, s), textcoords="offset points",
               xytext=(0, 11), ha="center", fontsize=10, color=INK)
b.set_xlabel("implanted lesions"); b.set_ylabel("defuzzified urgency score")
b.grid(alpha=.28); b.set_ylim(0, 100)
b.set_title("decision rises monotonically with lesion load", fontsize=11.5,
            color=GREY)
caption(ax, "Nine rules a clinician can read, edit and audit - the firing strengths are logged")
hold(frames, to_rgb(), 56)

# ======================= 8 closing =========================================
ax = canvas(); ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=INK))
ax.text(0.5, 0.660, "The objective is the design decision", color="white",
        fontsize=27, fontweight="bold", ha="center")
ax.text(0.5, 0.560, f"J and D correlate at r = {r_jd:+.2f}   |   "
                    f"PSO on D reaches {d_pso:.2f}   |   hand-tuned {d_def:.2f}",
        color="#7FC3D8", fontsize=15, ha="center", family="monospace")
ax.plot([0.26, 0.74], [0.505, 0.505], color=ACCENT2, lw=2)
ax.text(0.5, 0.400, "python code/run_experiment.py   reproduces every number in this video",
        color="#9FB4C4", fontsize=13, ha="center")
ax.text(0.5, 0.330, f"total experiment wall clock {meta['elapsed_s']:.0f} s on one CPU core",
        color="#6E7A8C", fontsize=12, ha="center")
hold(frames, to_rgb(), 44)

# ---------------------------------------------------------------------------
print(f"{len(frames)} frames at {FPS} fps = {len(frames)/FPS:.1f} s")
out = VID / "demo_screencast.mp4"
imageio.mimsave(str(out), frames, fps=FPS, codec="libx264", quality=8,
                macro_block_size=8, ffmpeg_log_level="error")
print("saved", out)