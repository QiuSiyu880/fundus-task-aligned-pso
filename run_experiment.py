"""
run_experiment.py -- the complete experiment.

Stages
    1. Objective-conflict study: does the generic no-reference quality index J
       actually predict lesion detectability D?  120 random parameter draws.
    2. Search at equal budget: PSO / GA / random search on the task-aligned
       objective D(x), and PSO on the generic objective J(x).
    3. Validation: per-lesion detectability of raw / hand-tuned / J-optimum /
       D-optimum on implanted lesions at four contrast levels.
    4. Fuzzy triage: Mamdani referral score vs. lesion load.
    5. Figures + one JSON file holding every number used in the deck.

Everything is deterministic: fixed seeds, no data download (scikit-image
built-in fundus photograph).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage import color, data, feature

import drpso as D
import objectives as O

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figs"
OUT = ROOT / "out"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

INE = "#0E6B8A"
ORG = "#C25E2A"
GRY = "#8A93A6"
INK = "#141B2C"

# equal budget for every optimiser
N_POP = 24
N_GEN = 9                 # 24 + 24*9 = 240 evaluations
BUDGET = N_POP + N_POP * N_GEN

RES: dict = {}
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Stage 1 -- does the generic quality index agree with the task?
# ----------------------------------------------------------------------------

def stage_conflict(d: D.FundusData, phantom, cents) -> dict:
    log("Stage 1: objective-conflict study")
    rng = np.random.default_rng(2024)
    fov = d.fov
    rows = []
    for _ in range(120):
        x = D.LOWER + rng.random(5) * (D.UPPER - D.LOWER)
        e = D.enhance(phantom, fov, x)
        j = D.fitness_from_metrics(D.quality_metrics(e, fov))
        dd = O.dprime(e, cents)
        rows.append((float(j), float(dd), x.tolist()))

    js = np.array([r[0] for r in rows])
    ds = np.array([r[1] for r in rows])
    r = float(np.corrcoef(js, ds)[0, 1])

    # reference points
    e_raw = phantom * fov
    e_def = D.enhance(phantom, fov, D.DEFAULT_X)
    ref = {
        "raw": dict(J=D.fitness_from_metrics(D.quality_metrics(e_raw, fov)),
                    D=O.dprime(e_raw, cents)),
        "default": dict(J=D.fitness_from_metrics(D.quality_metrics(e_def, fov)),
                        D=O.dprime(e_def, cents)),
    }
    log(f"  corr(J, D) = {r:+.3f}   over {len(rows)} random parameter vectors")
    log(f"  raw     J={ref['raw']['J']:.4f}  D={ref['raw']['D']:.2f}")
    log(f"  default J={ref['default']['J']:.4f}  D={ref['default']['D']:.2f}")

    RES["conflict"] = dict(corr=r, draws=[[r[0], r[1]] for r in rows],
                           best_params=rows, ref=ref)

    # figure ---------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].scatter(js, ds, s=22, c=INE, alpha=.65, edgecolors="none")
    z = np.polyfit(js, ds, 1)
    xs = np.linspace(js.min(), js.max(), 50)
    ax[0].plot(xs, np.polyval(z, xs), "--", c=ORG, lw=1.6,
               label=f"linear fit  r = {r:+.2f}")
    ax[0].scatter([ref["raw"]["J"]], [ref["raw"]["D"]], marker="*", s=260,
                  c="black", zorder=5, label="raw image")
    ax[0].scatter([ref["default"]["J"]], [ref["default"]["D"]], marker="D",
                  s=90, c=ORG, zorder=5, label="hand-tuned")
    ax[0].set_xlabel("generic quality index  J(x)")
    ax[0].set_ylabel("lesion detectability  D(x)")
    ax[0].set_title("(a) The obvious objective points the wrong way")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)

    idx = int(np.argmax(ds))
    x_best = np.array(rows[idx][2])
    e_best = D.enhance(phantom, fov, x_best)
    xs_all = np.array([r[0] for r in rows])
    idx_j = int(np.argmax(xs_all))
    e_worst = D.enhance(phantom, fov, np.array(rows[idx_j][2]))

    ax[1].hist(O.per_lesion_z(O.bandpass(e_best), cents), bins=14, alpha=.7,
               color=INE, label=f"D-optimal  mean {O.dprime(e_best, cents):.1f}")
    ax[1].hist(O.per_lesion_z(O.bandpass(e_worst), cents), bins=14, alpha=.7,
               color=ORG, label=f"J-optimal  mean {O.dprime(e_worst, cents):.1f}")
    ax[1].axvline(3, ls=":", c="k", lw=1)
    ax[1].set_xlabel("per-lesion detectability z")
    ax[1].set_ylabel("lesion count")
    ax[1].set_title("(b) Same image, two optima")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_conflict.png", dpi=185)
    plt.close(fig)
    return dict(r=r, best_x=x_best)


# ----------------------------------------------------------------------------
# Stage 2 -- search at equal budget
# ----------------------------------------------------------------------------

def stage_search(d: D.FundusData, phantom, cents) -> dict:
    log(f"Stage 2: search, budget {BUDGET} evaluations each")
    fov = d.fov
    obj_d = O.make_dprime_objective(phantom, cents, fov)
    obj_j = O.make_quality_objective(d)

    runs = {}
    runs["PSO_D"] = D.run_pso(obj_d, N_POP, N_GEN, seed=0)
    runs["GA_D"] = D.run_ga(obj_d, N_POP, N_GEN, seed=1)
    runs["RS_D"] = D.run_random_search(obj_d, BUDGET, seed=2)
    runs["PSO_J"] = D.run_pso(obj_j, N_POP, N_GEN, seed=0)

    for k, r in runs.items():
        log(f"  {k:6s} f*={r.best_f:.4f}  {r.n_eval} evals  {r.seconds:5.1f}s  "
            f"x*={np.round(r.best_x, 3)}")

    RES["search"] = {k: dict(best_f=r.best_f, best_x=r.best_x.tolist(),
                             history=r.history, trace=r.trace,
                             n_eval=r.n_eval, seconds=r.seconds)
                     for k, r in runs.items()}

    # figure: convergence on the two objectives ---------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.2))
    for k, c, ls in (("PSO_D", INE, "-"), ("GA_D", ORG, "-"), ("RS_D", GRY, "--")):
        r = runs[k]
        ax[0].plot(np.arange(1, len(r.trace) + 1), r.trace, ls, color=c, lw=1.6,
                   label=f"{k.replace('_', '-')}: D*={r.best_f:.2f}, {r.seconds:.0f}s")
    ax[0].axhline(RES["conflict"]["ref"]["raw"]["D"], ls=":", c="k", lw=1,
                  label=f"raw: D={RES['conflict']['ref']['raw']['D']:.2f}")
    ax[0].axhline(RES["conflict"]["ref"]["default"]["D"], ls="-.", c=GRY, lw=1,
                  label=f"hand-tuned: D={RES['conflict']['ref']['default']['D']:.2f}")
    ax[0].set_xlabel("objective evaluations")
    ax[0].set_ylabel("best-so-far D")
    ax[0].set_title("(a) Three optimisers, task-aligned objective")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    for k, c, ls in (("PSO_D", INE, "-"), ("PSO_J", ORG, "-")):
        r = runs[k]
        ax[1].plot(r.history, ls, marker="o", ms=3, color=c,
                   label=f"{k.replace('_', '-')}: {r.best_f:.3f}")
    ax[1].axhline(RES["conflict"]["ref"]["default"]["J"], ls="-.", c=GRY, lw=1,
                  label="hand-tuned J")
    ax[1].axhline(RES["conflict"]["ref"]["raw"]["J"], ls=":", c="k", lw=1,
                  label="raw J")
    ax[1].set_xlabel("generation")
    ax[1].set_ylabel("best-so-far objective value")
    ax[1].set_title("(b) PSO on D vs PSO on J (values not comparable)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_convergence.png", dpi=185)
    plt.close(fig)

    return {k: r.best_x for k, r in runs.items()}


# ----------------------------------------------------------------------------
# Stage 3 -- validation on implanted lesions (working resolution)
# ----------------------------------------------------------------------------

def lesion_z_at(img: np.ndarray, cents: np.ndarray) -> np.ndarray:
    resp = O.bandpass(img)
    return O.per_lesion_z(resp, cents)


def stage_validation(d: D.FundusData, xmap: dict) -> dict:
    log("Stage 3: validation on implanted lesions")
    g, fov = d.green, d.fov
    vessel = O.cheap_vessel_proxy(g, fov, q=0.90)
    methods = {"raw": None, "hand-tuned": D.DEFAULT_X,
               "PSO on J": xmap["PSO_J"], "PSO on D": xmap["PSO_D"]}
    contrasts = [0.12, 0.18, 0.26, 0.36]

    table = {}
    for c in contrasts:
        img, cents = O.implant_dark(d, 14, c, avoid=vessel,
                                        sigma_les=1.8, min_gap=20,
                                        seed=int(c * 1000))
        row = {}
        for name, x in methods.items():
            e = img * fov if x is None else D.enhance(img, fov, x)
            z = lesion_z_at(e, cents)
            row[name] = dict(mean_z=float(z.mean()),
                             det3=float((z > 3).mean()),
                             det5=float((z > 5).mean()),
                             n=len(cents))
        table[f"{c:.2f}"] = row
        line = "  ".join(f"{k}: z={v['mean_z']:.2f}" for k, v in row.items())
        log(f"  c={c:.2f}  {line}")

    RES["validation"] = table

    # figure -------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.2))
    cs = contrasts
    for name, c, mk in (("raw", "black", "o"), ("hand-tuned", GRY, "s"),
                        ("PSO on J", ORG, "^"), ("PSO on D", INE, "D")):
        ax[0].plot(cs, [table[f"{x:.2f}"][name]["mean_z"] for x in cs],
                   marker=mk, color=c, lw=1.7, label=name)
        ax[1].plot(cs, [table[f"{x:.2f}"][name]["det3"] for x in cs],
                   marker=mk, color=c, lw=1.7, label=name)
    ax[0].set_xlabel("relative lesion contrast")
    ax[0].set_ylabel("mean per-lesion z")
    ax[0].set_title("(a) Lesion detectability after enhancement")
    ax[1].set_xlabel("relative lesion contrast")
    ax[1].set_ylabel("detection rate at z > 3")
    ax[1].set_title("(b) Fraction of lesions still detectable")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_validation.png", dpi=185)
    plt.close(fig)
    return table


# ----------------------------------------------------------------------------
# Stage 4 -- fuzzy triage
# ----------------------------------------------------------------------------

def triage_features(img: np.ndarray, fov: np.ndarray,
                    vessel: np.ndarray) -> dict:
    """Label-free features for the fuzzy stage.

    n_hi    : number of candidate peaks whose local z exceeds 7 (a lesion-like
              outlier count, saturating at 20)
    p999    : 99.9th percentile of the local z distribution (how strong the
              strongest lesions are)
    """
    resp = O.bandpass(img)
    valid = fov & ~vessel
    pk = feature.peak_local_max(resp, min_distance=7, exclude_border=False,
                                num_peaks=800)
    pk = pk[valid[pk[:, 0], pk[:, 1]]]
    h, w = img.shape
    z = []
    for (yi, xi) in pk:
        if yi < 13 or yi + 14 > h or xi < 13 or xi + 14 > w:
            continue
        pat = resp[yi - 13:yi + 14, xi - 13:xi + 14]
        ann = pat[O._ANN]
        med = float(np.median(ann))
        mad = float(np.median(np.abs(ann - med))) * 1.4826
        z.append((float(pat[O._CORE].max()) - med) / (mad + 1e-9))
    z = np.array(z, float)
    if z.size == 0:
        return dict(n_hi=0, p999=0.0, count=0)
    return dict(n_hi=int((z > 7).sum()), p999=float(np.percentile(z, 99.9)),
                count=int(z.size))


def stage_triage(d: D.FundusData, x_pso: np.ndarray) -> dict:
    log("Stage 4: fuzzy triage")
    g, fov = d.green, d.fov
    vessel = O.cheap_vessel_proxy(g, fov, q=0.90)
    rows = []

    for n_les in (0, 8, 18, 36, 54):
        if n_les == 0:
            img, cents = g.copy(), np.zeros((0, 2))
        else:
            img, cents = O.implant_dark(d, n_les, 0.12, avoid=vessel,
                                            sigma_les=1.8, min_gap=20,
                                            seed=300 + n_les)
        e = D.enhance(img, fov, x_pso)
        f = triage_features(e, fov, vessel)
        q = D.fitness_from_metrics(D.quality_metrics(e, fov))
        load = min(f["n_hi"] / 20.0, 1.0)
        strength = float(np.clip((f["p999"] - 6.0) / 14.0, 0.0, 1.0))
        tri = D.fuzzy_triage(q, f["n_hi"], strength)
        rows.append(dict(n_implanted=n_les, n_hi=f["n_hi"], p999=f["p999"],
                         n_cand=f["count"], quality=q, load=load,
                         strength=strength, score=tri["score"],
                         label=tri["label"], firing=tri["firing"]))
        log(f"  implanted={n_les:2d}  n_hi={f['n_hi']:2d}  p99.9={f['p999']:5.2f}"
            f"  J={q:.3f}  -> score={tri['score']:5.1f}  {tri['label']}")

    RES["triage"] = rows

    # figure -------------------------------------------------------------------
    u = np.linspace(0, 100, 401)
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.1))
    ax[0].plot(u, D._MS_NORMAL, label="normal")
    ax[0].plot(u, D._MS_RECHECK, label="re-check")
    ax[0].plot(u, D._MS_REFER, label="refer")
    ax[0].axvline(D.TRIAGE_RECHECK, ls=":", c="k", lw=1)
    ax[0].axvline(D.TRIAGE_REFER, ls="--", c="k", lw=1)
    ax[0].set_xlabel("referral urgency")
    ax[0].set_ylabel(r"membership $\mu$")
    ax[0].set_title("(a) Output fuzzy sets")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)

    xs = [r["n_implanted"] for r in rows]
    sc = [r["score"] for r in rows]
    ax[1].plot(xs, sc, "o-", color=INE, lw=1.8, ms=7)
    ax[1].axhline(D.TRIAGE_REFER, ls="--", c="k", lw=1, label="refer threshold")
    ax[1].axhline(D.TRIAGE_RECHECK, ls=":", c="k", lw=1, label="re-check threshold")
    for r in rows:
        ax[1].annotate(f"{r['score']:.0f}", (r["n_implanted"], r["score"]),
                       textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=9)
    ax[1].set_xlabel("implanted lesions")
    ax[1].set_ylabel("defuzzified urgency score")
    ax[1].set_title("(b) Triage decision vs. lesion load")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_triage.png", dpi=185)
    plt.close(fig)
    return rows


# ----------------------------------------------------------------------------

def main():
    d = D.load_data_cached()
    log(f"working image {d.green.shape}  fov {100*d.fov.mean():.1f}%")

    phantom, cents = O.build_phantom(d)
    log(f"phantom: {len(cents)} lesions implanted (sigma 1.8 px, c 0.10-0.22)")

    stage_conflict(d, phantom, cents)
    xmap = stage_search(d, phantom, cents)
    stage_validation(d, xmap)
    stage_triage(d, xmap["PSO_D"])

    RES["meta"] = dict(elapsed_s=time.perf_counter() - T0,
                       work_size=int(d.green.shape[0]),
                       budget=BUDGET, n_phantom=int(len(cents)))
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, indent=2)
    log(f"done, results -> {OUT / 'results.json'}")


if __name__ == "__main__":
    main()