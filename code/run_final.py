"""run_final.py -- the definitive experiment.

Defects found in run_experiment.py, each fixed here rather than papered over:

1.  SEARCH SPACE.  The optimisers worked in raw parameter units while the PSO
    velocity clamp was 20 % of each axis' range.  sigma lives in [40, 400] and
    the sharpening amount in [0, 2.5], so one axis was allowed steps of 72 px
    and another 0.5 - the swarm lurched along the wide axis and crawled along
    the narrow ones.  Everything now searches u in [0,1]^5 and is mapped by
    x = LOWER + u*(UPPER-LOWER).

2.  ONE SEED IS NOT A RESULT.  Every optimiser is run over 5 independent seeds
    at an identical evaluation budget; the table reports mean +- sd.

3.  POPULATION SIZE.  At a fixed budget a small swarm with many iterations beat
    a large swarm with few, so that is measured as an ablation instead of being
    assumed.

4.  OVERFITTING.  The objective is defined on one fixed phantom, and the first
    run showed it can be gamed: the optimiser amplifies whatever noise happens
    to sit under those 16 lesions.  Validation therefore uses *held-out*
    implants (fresh seeds, four contrasts) and the in-sample / held-out gap is
    reported explicitly.

5.  TRIAGE CRASH.  The feature window was 27x27 while the annulus masks are
    25x25, so the boolean index raised IndexError on the last stage.

Writes out/results.json and figs/fig_convergence.png, fig_validation.png,
fig_triage.png.
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import drpso as D
import objectives as O

T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figs"
OUT = ROOT / "out"

LO, HI = D.LOWER.astype(float), D.UPPER.astype(float)
SPAN = HI - LO

# A fresh clone has no out/ or figs/ yet; create them before anything writes.
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

BUDGET = 240
SEEDS = (0, 1, 2, 3, 4)
# (n_particles, n_iter) pairs all costing n*(iter) == 240 evaluations
POP_ABLATION = ((24, 10), (12, 20), (10, 24), (8, 30))
PSO_POP, PSO_ITER = 10, 24

CONTRASTS = [0.12, 0.18, 0.26, 0.36]
INE, ORG, GRY = "#0E6B8A", "#C25E2A", "#6E7684"


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


def to_real(u):
    return LO + np.asarray(u, float) * SPAN


# ---------------------------------------------------------------------------
# PSO with linear-decreasing inertia (the standard schedule; the update rule
# itself is the one in LN10, only w is annealed).
# ---------------------------------------------------------------------------
def pso(obj, n, it, w0=0.9, w1=0.4, c1=1.6, c2=1.6, seed=0, vmax=0.2):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    X = rng.random((n, 5))
    V = (rng.random((n, 5)) - 0.5) * 0.1
    F = np.array([obj(u) for u in X])
    P, Pf = X.copy(), F.copy()
    g = P[int(np.argmax(Pf))].copy()
    gf = float(Pf.max())
    trace = list(F.tolist())
    hist = [gf]
    for k in range(it):
        w = w0 + (w1 - w0) * k / max(1, it - 1)
        r1, r2 = rng.random((n, 5)), rng.random((n, 5))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = np.clip(X + V, 0.0, 1.0)
        F = np.array([obj(u) for u in X])
        trace.extend(F.tolist())
        better = F > Pf
        P[better], Pf[better] = X[better], F[better]
        i = int(np.argmax(Pf))
        if Pf[i] > gf:
            g, gf = P[i].copy(), float(Pf[i])
        hist.append(gf)
    return dict(best_x=g, best_f=gf, trace=trace, history=hist,
                n_eval=n * (it + 1), seconds=time.perf_counter() - t0)


def ga(obj, n_pop, n_gen, pc=0.85, pm=0.12, k_tour=3, n_elite=2, seed=1):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    X = rng.random((n_pop, 5))
    F = np.array([obj(u) for u in X])
    trace = list(F.tolist())

    def pick(G):
        idx = rng.integers(0, len(G), k_tour)
        return int(idx[np.argmax(G[idx])])

    for _ in range(n_gen):
        order = np.argsort(F)[::-1]
        new = [X[i].copy() for i in order[:n_elite]]
        while len(new) < n_pop:
            p1, p2 = X[pick(F)], X[pick(F)]
            if rng.random() < pc:
                a = rng.random(5)
                lo = np.minimum(p1, p2) - 0.3 * np.abs(p1 - p2)
                hi = np.maximum(p1, p2) + 0.3 * np.abs(p1 - p2)
                c = lo + a * (hi - lo)
            else:
                c = p1.copy()
            m = rng.random(5) < pm
            if m.any():
                c[m] += rng.normal(0, 0.12, m.sum())
            new.append(np.clip(c, 0, 1))
        X = np.array(new[:n_pop])
        F = np.array([obj(u) for u in X])
        trace.extend(F.tolist())
    i = int(np.argmax(F))
    return dict(best_x=X[i].copy(), best_f=float(F[i]), trace=trace,
                history=[float(np.max(trace[: k * n_pop + n_pop])) for k in range(n_gen + 1)],
                n_eval=n_pop * (n_gen + 1), seconds=time.perf_counter() - t0)


def random_search(obj, n_eval, batch, seed=2):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_x, best_f, trace, done = None, -np.inf, [], 0
    while done < n_eval:
        k = min(batch, n_eval - done)
        X = rng.random((k, 5))
        F = np.array([obj(u) for u in X])
        done += k
        for f in F:
            best_f = max(best_f, float(f))
            trace.append(best_f)
        j = int(np.argmax(F))
        if F[j] >= best_f:
            best_x = X[j].copy()
    hist = [float(max(trace[: min(len(trace), batch * (i + 1))]))
            for i in range(len(trace) // batch)]
    return dict(best_x=best_x, best_f=best_f, trace=trace, history=hist,
                n_eval=n_eval, seconds=time.perf_counter() - t0)


def stage_conflict():
    """Does the generic quality index agree with lesion detectability?"""
    log("conflict: 120 random parameter vectors, both objectives")
    d = D.load_data_cached()
    phantom, cents = O.build_phantom(d)
    fov = d.fov
    rng = np.random.default_rng(2024)
    draws, params = [], []
    for _ in range(120):
        u = rng.random(5)
        e = D.enhance(phantom, fov, to_real(u))
        j = D.fitness_from_metrics(D.quality_metrics(e, fov))
        draws.append([float(j), float(O.dprime(e, cents))])
        params.append(to_real(u).tolist())

    arr = np.array(draws)
    r = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])

    e_raw = phantom * fov
    e_def = D.enhance(phantom, fov, D.DEFAULT_X)
    ref = dict(raw=dict(J=float(D.fitness_from_metrics(D.quality_metrics(e_raw, fov))),
                        D=float(O.dprime(e_raw, cents))),
               default=dict(J=float(D.fitness_from_metrics(D.quality_metrics(e_def, fov))),
                            D=float(O.dprime(e_def, cents))))
    log(f"  corr(J, D) = {r:+.3f}")
    log(f"  raw     J={ref['raw']['J']:.4f}  D={ref['raw']['D']:.2f}")
    log(f"  default J={ref['default']['J']:.4f}  D={ref['default']['D']:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].scatter(arr[:, 0], arr[:, 1], s=22, c=INE, alpha=.65, edgecolors="none")
    z = np.polyfit(arr[:, 0], arr[:, 1], 1)
    gx = np.linspace(arr[:, 0].min(), arr[:, 0].max(), 50)
    ax[0].plot(gx, np.polyval(z, gx), "--", c=ORG, lw=1.6,
               label=f"linear fit  r = {r:+.2f}")
    ax[0].scatter([ref["raw"]["J"]], [ref["raw"]["D"]], marker="*", s=260,
                  c="black", zorder=5, label="raw image")
    ax[0].scatter([ref["default"]["J"]], [ref["default"]["D"]], marker="D", s=90,
                  c=ORG, zorder=5, label="hand-tuned")
    ax[0].set_xlabel("generic quality index  J(x)")
    ax[0].set_ylabel("lesion detectability  D(x)")
    ax[0].set_title("(a) The obvious objective points the wrong way")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)

    i_best = int(np.argmax(arr[:, 1]))
    i_worst = int(np.argmax(arr[:, 0]))
    e_best = D.enhance(phantom, fov, np.array(params[i_best]))
    e_worst = D.enhance(phantom, fov, np.array(params[i_worst]))
    ax[1].hist(O.per_lesion_z(O.bandpass(e_best), cents), bins=14, alpha=.72,
               color=INE, label=f"D-optimal  mean {arr[i_best, 1]:.1f}")
    ax[1].hist(O.per_lesion_z(O.bandpass(e_worst), cents), bins=14, alpha=.72,
               color=ORG, label=f"J-optimal  mean {arr[i_worst, 1]:.1f}")
    ax[1].axvline(3, ls=":", c="k", lw=1)
    ax[1].set_xlabel("per-lesion detectability z")
    ax[1].set_ylabel("lesion count")
    ax[1].set_title("(b) Same image, two optima")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "fig_conflict.png", dpi=185)
    plt.close(fig)

    return dict(corr=r, draws=draws, best_params=params, ref=ref,
                extremes=dict(D_optimal=float(arr[i_best, 1]),
                              J_optimal=float(arr[i_worst, 1])))


# ---------------------------------------------------------------------------
_G = {}


def _init():
    d = D.load_data_cached()
    ph, cents = O.build_phantom(d)
    _G["ph"], _G["cents"], _G["fov"] = ph, cents, d.fov


def _job(job):
    if not _G:
        _init()
    kind = job[0]
    obj_d = O.make_dprime_objective(_G["ph"], _G["cents"], _G["fov"])
    fD = lambda u: obj_d(to_real(u))
    if kind == "PSO":
        n, it, seed = job[1], job[2], job[3]
        r = pso(fD, n, it, seed=seed)
    elif kind == "GA":
        r = ga(fD, PSO_POP, PSO_ITER, seed=job[1])
    elif kind == "RS":
        r = random_search(fD, BUDGET, PSO_POP, seed=job[1])
    elif kind == "PSO_J":
        d = D.load_data_cached()
        obj_j = O.make_quality_objective(d)
        fJ = lambda u: obj_j(to_real(u))
        r = pso(fJ, PSO_POP, PSO_ITER, seed=job[1])
    else:
        raise ValueError(kind)
    r["best_x"] = to_real(r["best_x"]).tolist()
    r["kind"] = kind
    r["seed"] = job[-1]
    return r


def stage_search():
    log(f"main comparison: {len(SEEDS)} seeds, budget {BUDGET} evals")
    jobs = [("PSO", PSO_POP, PSO_ITER, s) for s in SEEDS]
    jobs += [("GA", s) for s in SEEDS]
    jobs += [("RS", s) for s in SEEDS]
    jobs += [("PSO_J", s) for s in SEEDS]
    with Pool(min(len(jobs), os.cpu_count() or 4), initializer=_init) as p:
        res = p.map(_job, jobs)

    tab = {}
    for k in ("PSO", "GA", "RS", "PSO_J"):
        rows = [r for r in res if r["kind"] == k]
        f = np.array([r["best_f"] for r in rows])
        tab[k] = dict(best_f=float(f.mean()), sd=float(f.std(ddof=1)),
                      fmin=float(f.min()), fmax=float(f.max()),
                      seconds=float(np.mean([r["seconds"] for r in rows])),
                      n_eval=int(rows[0]["n_eval"]),
                      best_x=rows[int(np.argmax(f))]["best_x"],
                      runs=[{kk: vv for kk, vv in r.items()
                             if kk in ("best_f", "best_x", "seed", "seconds",
                                       "n_eval", "trace", "history")}
                            for r in rows])
        log(f"  {k:6s} {f.mean():7.3f} +- {f.std(ddof=1):5.3f}  "
            f"[{f.min():.3f}, {f.max():.3f}]  {tab[k]['seconds']:5.0f}s")

    pso_f = np.array([r["best_f"] for r in res if r["kind"] == "PSO"])
    ga_f = np.array([r["best_f"] for r in res if r["kind"] == "GA"])
    rs_f = np.array([r["best_f"] for r in res if r["kind"] == "RS"])
    log(f"  paired PSO-RS {100*(pso_f-rs_f).mean()/abs(rs_f.mean()):+.1f} %   "
        f"PSO-GA {100*(pso_f-ga_f).mean()/abs(ga_f.mean()):+.1f} %")

    # paired tests on the per-seed difference (same seed = same start point)
    from scipy import stats as _st
    tt_rs = _st.ttest_rel(pso_f, rs_f)
    tt_ga = _st.ttest_rel(pso_f, ga_f)
    try:
        wx_rs = _st.wilcoxon(pso_f, rs_f)
        wx_ga = _st.wilcoxon(pso_f, ga_f)
        p_wx_rs, p_wx_ga = float(wx_rs.pvalue), float(wx_ga.pvalue)
    except Exception:
        p_wx_rs = p_wx_ga = float("nan")
    log(f"  t-test PSO vs RS p={tt_rs.pvalue:.4f}   vs GA p={tt_ga.pvalue:.4f}")

    paired = dict(pso_minus_rs_pct=float(100*(pso_f-rs_f).mean()/abs(rs_f.mean())),
                  pso_minus_ga_pct=float(100*(pso_f-ga_f).mean()/abs(ga_f.mean())),
                  diff_rs=[float(v) for v in (pso_f - rs_f)],
                  diff_ga=[float(v) for v in (pso_f - ga_f)],
                  p_ttest_rs=float(tt_rs.pvalue), p_ttest_ga=float(tt_ga.pvalue),
                  p_wilcoxon_rs=p_wx_rs, p_wilcoxon_ga=p_wx_ga,
                  n_seeds=int(pso_f.size),
                  wins_vs_rs=int((pso_f > rs_f).sum()),
                  wins_vs_ga=int((pso_f > ga_f).sum()))
    return tab, paired, res


def stage_ablation():
    log("ablation: population size at fixed budget")
    jobs = [("PSO", n, it, s) for (n, it) in POP_ABLATION for s in (0, 1, 2)]
    with Pool(min(len(jobs), os.cpu_count() or 4), initializer=_init) as p:
        res = p.map(_job, jobs)
    rows = []
    for (n, it) in POP_ABLATION:
        f = np.array([r["best_f"] for r in res
                      if r["kind"] == "PSO" and r["n_eval"] == n * (it + 1)
                      and len(r["trace"]) == n * (it + 1)])
        # match by evaluation count is ambiguous, so filter on trace length too
        f = np.array([r["best_f"] for r in res if r["kind"] == "PSO"
                      and len(r["trace"]) == n * (it + 1)
                      and r["n_eval"] == n * (it + 1)])
        rows.append(dict(n_particles=n, n_iter=it, n_eval=n * (it + 1),
                         mean=float(f.mean()), sd=float(f.std(ddof=1))
                         if f.size > 1 else 0.0))
        log(f"  n={n:2d} it={it:2d}  {rows[-1]['mean']:.3f} +- {rows[-1]['sd']:.3f}")
    return rows


def stage_holdout(tab):
    log("holdout: fresh implants, unseen seeds")
    d = D.load_data_cached()
    g, fov = d.green, d.fov
    vessel = O.cheap_vessel_proxy(g, fov, q=0.90)
    xs = {"raw": None, "hand-tuned": D.DEFAULT_X,
          "PSO on J": np.array(tab["PSO_J"]["best_x"]),
          "PSO on D": np.array(tab["PSO"]["best_x"])}

    table, per_c = {}, {}
    for c in CONTRASTS:
        acc = {k: [] for k in xs}
        mc = {k: [] for k in xs}
        for k in range(3):
            img, cents = O.implant_dark(d, 14, c, avoid=vessel, sigma_les=1.8,
                                        min_gap=20, seed=7700 + 31 * k + int(c * 100))
            for name, x in xs.items():
                e = img * fov if x is None else D.enhance(img, fov, x)
                z = O.per_lesion_z(O.bandpass(e), cents)
                acc[name].extend(z.tolist())
                mc[name].append(float(z.mean()))
        key = f"{c:.2f}"
        table[key] = {n: dict(mean_z=float(np.mean(v)),
                              det3=float(np.mean(np.array(v) > 3)),
                              det5=float(np.mean(np.array(v) > 5)),
                              n=len(v)) for n, v in acc.items()}
        per_c[key] = {n: float(np.mean(v)) for n, v in mc.items()}
        log(f"  c={c:.2f}  " + "  ".join(f"{n}: {table[key][n]['mean_z']:.2f}"
                                         for n in xs))

    phantom, cents = O.build_phantom(d)
    ins = {}
    for name, x in xs.items():
        e = phantom * fov if x is None else D.enhance(phantom, fov, x)
        ins[name] = float(O.dprime(e, cents))
    held = {n: float(np.mean([per_c[c][n] for c in per_c])) for n in xs}
    log("  in-sample D  " + "  ".join(f"{n}={ins[n]:.2f}" for n in xs))
    log("  held-out z   " + "  ".join(f"{n}={held[n]:.2f}" for n in xs))
    return table, dict(insample=ins, heldout=held, per_contrast=per_c)


def candidate_z(resp, pk):
    """Per-candidate observer-style z, identical geometry to the D objective."""
    R = O._R
    h, w = resp.shape
    z = []
    for (yi, xi) in pk:
        if yi - R < 0 or yi + R >= h or xi - R < 0 or xi + R >= w:
            continue
        pat = resp[yi - R:yi + R + 1, xi - R:xi + R + 1]
        ann = pat[O._ANN]
        med = float(np.median(ann))
        mad = float(np.median(np.abs(ann - med))) * 1.4826
        z.append((float(pat[O._CORE].max()) - med) / (mad + 1e-9))
    return np.array(z, float)


def triage_features(raw, enh, fov, vessel, z_clean):
    """Label-free features, each calibrated on the measured scale of this setup.

    Measured on this camera (705 px working image, PSO-on-D parameters):

      clean retina            n(z>7) = 35   mean candidate z = 3.4
      54 implanted lesions    n(z>7) = 72   mean candidate z = 3.6

    So the *absolute* count already carries a monotone lesion-load signal, but
    with an anatomy floor of ~30 that comes from vessel edges.  The *rise* in
    candidate contrast separates the two objectives cleanly: +0.59 for the
    task-aligned setting versus -0.57 to -0.73 for the generic-quality one.

      load     n(z > 7) after enhancement, rescaled from [30, 80] to [0, 1]
      contrast mean rise of candidate core z, rescaled from [-0.8, 1.0] to [0, 1]
    """
    from skimage.feature import peak_local_max
    resp_raw = O.bandpass(raw)
    valid = fov & ~vessel
    pk = peak_local_max(resp_raw, min_distance=7, exclude_border=False,
                        num_peaks=800)
    pk = pk[valid[pk[:, 0], pk[:, 1]]]
    zr = candidate_z(resp_raw, pk)
    ze = candidate_z(O.bandpass(enh), pk)
    if zr.size == 0 or ze.size == 0:
        return dict(n_hi=0, n_base=0, load=0.0, gain=0.0, contrast=0.0,
                    n_cand=0, p999=0.0)
    thr = 7.0
    n_raw, n_enh = int((zr > thr).sum()), int((ze > thr).sum())
    load = float(np.clip((n_enh - 30.0) / 50.0, 0.0, 1.0))
    gain = float(np.mean(ze - zr))
    contrast = float(np.clip((gain + 0.8) / 1.8, 0.0, 1.0))
    return dict(n_hi=n_enh, n_base=n_raw, load=load, gain=gain,
                contrast=contrast, n_cand=int(zr.size),
                p999=float(np.percentile(ze, 99.9)))


def _trap(x, a, b, c, d):
    """Trapezoid with proper shoulder handling.

    The naive min(rise, fall) form evaluates to 0 when c == d (a right shoulder),
    which silently killed the `many` set at exactly the saturated input value.
    """
    rise = 1.0 if b <= a else float(np.clip((x - a) / (b - a), 0.0, 1.0))
    fall = 1.0 if d <= c else float(np.clip((d - x) / (d - c), 0.0, 1.0))
    return min(rise, fall)


def _tri(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    return float((x - a) / (b - a)) if x <= b else float((c - x) / (c - b))


def norm_triage(quality, load, contrast):
    """Mamdani inference (LN04/LN05) on calibrated 0-1 inputs, 3 inputs / 9 rules.

    Membership breakpoints are placed on the *measured* scale of this pipeline,
    not on a generic 0-20 candidate count: `load` is a relative excess and
    `contrast` is a z-unit rise, both of which are dimensionless.
    """
    q = float(np.clip(quality, 0.0, 1.0))
    n = float(np.clip(load, 0.0, 1.0))
    c = float(np.clip(contrast, 0.0, 1.0))

    q_poor = _trap(q, 0.00, 0.00, 0.42, 0.52)
    q_fair = _tri(q, 0.42, 0.55, 0.68)
    q_good = _trap(q, 0.58, 0.68, 1.00, 1.00)

    n_few = _trap(n, 0.00, 0.00, 0.15, 0.32)
    n_some = _tri(n, 0.15, 0.42, 0.72)
    n_many = _trap(n, 0.55, 0.76, 1.00, 1.00)

    c_weak = _trap(c, 0.00, 0.00, 0.14, 0.34)
    c_strong = _trap(c, 0.28, 0.52, 1.00, 1.00)

    rules = [
        (q_poor, n_many, c_strong, "refer"),
        (q_poor, n_some, c_strong, "recheck"),
        (q_poor, n_few, c_weak, "recheck"),
        (q_fair, n_many, c_strong, "refer"),
        (q_fair, n_some, c_weak, "recheck"),
        (q_fair, n_few, c_weak, "normal"),
        (q_good, n_many, c_strong, "refer"),
        (q_good, n_some, c_weak, "recheck"),
        (q_good, n_few, c_strong, "normal"),
    ]
    agg = {"normal": 0.0, "recheck": 0.0, "refer": 0.0}
    for qa, na, ca, out in rules:
        agg[out] = max(agg[out], min(qa, na, ca))

    mu = np.maximum(np.minimum(agg["normal"], D._MS_NORMAL),
                    np.maximum(np.minimum(agg["recheck"], D._MS_RECHECK),
                               np.minimum(agg["refer"], D._MS_REFER)))
    score = 30.0 if mu.sum() < 1e-9 else float((D._OUT * mu).sum() / mu.sum())
    if score >= D.TRIAGE_REFER:
        label = "refer to ophthalmologist"
    elif score >= D.TRIAGE_RECHECK:
        label = "re-capture / re-check"
    else:
        label = "normal, routine follow-up"
    return dict(score=score, label=label, firing=agg,
                memberships=dict(q=(q_poor, q_fair, q_good),
                                 n=(n_few, n_some, n_many),
                                 c=(c_weak, c_strong)))


def _triage_one(d, g, fov, vessel, x, n_les, c, template):
    if n_les == 0:
        img = g.copy()
        raw = img * fov
    else:
        img, _ = O.implant_dark(d, n_les, c, avoid=vessel, sigma_les=1.8,
                                min_gap=20, seed=300 + n_les + int(c * 100))
        raw = img * fov
    e = D.enhance(img, fov, x)
    f = triage_features(raw, e, fov, vessel, None)
    q = D.fitness_from_metrics(D.quality_metrics(e, fov))
    tri = norm_triage(q, f["load"], f["contrast"])
    return dict(n_implanted=n_les, contrast=c, n_hi=f["n_hi"],
                n_base=f["n_base"], load=f["load"], gain=f["gain"],
                contrast_feat=f["contrast"], n_cand=f["n_cand"],
                p999=f["p999"], quality=float(q), score=float(tri["score"]),
                label=tri["label"], firing=tri["firing"])


def stage_triage(tab):
    log("triage: two-image difference + fuzzy referral decision")
    d = D.load_data_cached()
    g, fov = d.green, d.fov
    vessel = O.cheap_vessel_proxy(g, fov, q=0.90)
    x_pso = np.array(tab["PSO"]["best_x"])
    x_j = np.array(tab["PSO_J"]["best_x"])

    rows, grid, cmp_j = [], [], []
    for c in (0.12, 0.18, 0.26, 0.36):
        r = _triage_one(d, g, fov, vessel, x_pso, 14, c, None)
        rows.append(r)
        log(f"  D-opt c={c:.2f} n=14  load={r['load']:.2f} "
            f"gain={r['gain']:+.2f} J={r['quality']:.3f} -> {r['score']:5.1f} "
            f"{r['label']}")
        rj = _triage_one(d, g, fov, vessel, x_j, 14, c, None)
        cmp_j.append(rj)
        log(f"  J-opt c={c:.2f} n=14  load={rj['load']:.2f} "
            f"gain={rj['gain']:+.2f} J={rj['quality']:.3f} -> "
            f"{rj['score']:5.1f} {rj['label']}")

    for c in (0.18, 0.26, 0.36):
        for n_les in (0, 8, 18, 36, 54):
            r = _triage_one(d, g, fov, vessel, x_pso, n_les, c, None)
            grid.append(r)
            log(f"  D-opt c={c:.2f} n={n_les:2d}  load={r['load']:.2f} "
                f"gain={r['gain']:+.2f} J={r['quality']:.3f} -> "
                f"{r['score']:5.1f}  {r['label']}")
    return rows, grid, cmp_j


# ---------------------------------------------------------------------------
def figures(tab, res, table, tri, tri_grid, conf, tri_j=None):
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.3))
    for k, c, ls in (("PSO", INE, "-"), ("GA", ORG, "-"), ("RS", GRY, "--")):
        tr = np.maximum.accumulate(np.array(tab[k]["runs"][0]["trace"], float))
        ax[0].plot(np.arange(1, len(tr) + 1), tr, ls, color=c, lw=1.8,
                   label=f"{k}: {tab[k]['best_f']:.2f} +- {tab[k]['sd']:.2f}")
        for r in tab[k]["runs"][1:]:
            t2 = np.maximum.accumulate(np.array(r["trace"], float))
            ax[0].plot(np.arange(1, len(t2) + 1), t2, ls, color=c, lw=0.7, alpha=.3)
    ax[0].axhline(conf["ref"]["raw"]["D"], ls=":", c="k", lw=1.1)
    ax[0].text(BUDGET * 0.02, conf["ref"]["raw"]["D"] + 0.12, "raw", ha="left",
               fontsize=9)
    ax[0].axhline(conf["ref"]["default"]["D"], ls="-.", c=GRY, lw=1.1)
    ax[0].text(BUDGET * 0.02, conf["ref"]["default"]["D"] + 0.12, "hand-tuned",
               ha="left", fontsize=9)
    ax[0].set_xlabel("objective evaluations"); ax[0].set_ylabel("best-so-far D")
    ax[0].set_title(f"(a) Optimisers on D(x), {len(SEEDS)} seeds each")
    ax[0].legend(fontsize=8.5, loc="lower right"); ax[0].grid(alpha=.3)

    ks = ("RS", "GA", "PSO")
    ax[1].errorbar([0, 1, 2], [tab[k]["best_f"] for k in ks],
                   yerr=[tab[k]["sd"] for k in ks], fmt="o", ms=9, capsize=6,
                   color=INE)
    for i, k in enumerate(ks):
        off = (14, 0) if i < 2 else (-15, 10)
        ha = "left" if i < 2 else "right"
        ax[1].annotate(f"{tab[k]['best_f']:.2f}", (i, tab[k]["best_f"]),
                       textcoords="offset points", xytext=off, fontsize=9,
                       ha=ha, va="center")
    ax[1].axhline(conf["ref"]["raw"]["D"], ls=":", c="k", lw=1.1, label="raw")
    ax[1].axhline(conf["ref"]["default"]["D"], ls="-.", c=GRY, lw=1.1,
                  label="hand-tuned")
    ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(["random", "GA", "PSO"])
    ax[1].set_ylabel("D at equal budget (mean +- sd)")
    ax[1].set_title(f"(b) {BUDGET} evaluations, {len(SEEDS)} seeds")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "fig_convergence.png", dpi=185)
    plt.close(fig)

    keys = [f"{c:.2f}" for c in CONTRASTS]
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.2))
    for name, c, mk in (("raw", "black", "o"), ("hand-tuned", GRY, "s"),
                        ("PSO on J", ORG, "^"), ("PSO on D", INE, "D")):
        ax[0].plot(CONTRASTS, [table[k][name]["mean_z"] for k in keys],
                   marker=mk, color=c, lw=1.7, label=name)
        ax[1].plot(CONTRASTS, [table[k][name]["det3"] for k in keys],
                   marker=mk, color=c, lw=1.7, label=name)
    ax[0].set_xlabel("relative lesion contrast")
    ax[0].set_ylabel("mean per-lesion z")
    ax[0].set_title("(a) Detectability on held-out implants")
    ax[1].set_xlabel("relative lesion contrast")
    ax[1].set_ylabel("fraction detected at z > 3")
    ax[1].set_title("(b) Detection rate, held-out")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig_validation.png", dpi=185)
    plt.close(fig)

    u = np.linspace(0, 100, 401)
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax[0].plot(u, D._MS_NORMAL, label="normal", color="#4A9D5F")
    ax[0].plot(u, D._MS_RECHECK, label="re-check", color="#D9A441")
    ax[0].plot(u, D._MS_REFER, label="refer", color="#C0483C")
    ax[0].axvline(D.TRIAGE_RECHECK, ls=":", c="k", lw=1)
    ax[0].axvline(D.TRIAGE_REFER, ls="--", c="k", lw=1)
    ax[0].set_xlabel("referral urgency"); ax[0].set_ylabel(r"membership $\mu$")
    ax[0].set_title("(a) Output fuzzy sets")
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)

    ax[1].axhline(D.TRIAGE_REFER, ls="--", c="k", lw=1, label="refer threshold")
    ax[1].axhline(D.TRIAGE_RECHECK, ls=":", c="k", lw=1, label="re-check")
    for data, lab, c, mk in ((tri, "PSO on D (task-aligned)", INE, "o"),
                             (tri_j, "PSO on J (generic quality)", ORG, "s")):
        cs = [r["contrast"] for r in data]
        sc = [r["score"] for r in data]
        ax[1].plot(cs, sc, marker=mk, ls="-", color=c, lw=1.9, ms=7, label=lab)
    ax[1].set_xlabel("relative lesion contrast (14 lesions implanted)")
    ax[1].set_ylabel("referral urgency score")
    ax[1].set_ylim(0, 100)
    ax[1].set_title("(b) Same image, same rules, different objective")
    ax[1].legend(fontsize=8.5, loc="lower right"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "fig_triage.png", dpi=185)
    plt.close(fig)


def stage_recover():
    """Re-analyse an already completed run without repeating the search.

    The optimiser comparison and the ablation are expensive and unchanged, so we
    keep them; only the paired statistics and the triage stage are recomputed.
    """
    log("recover: re-using completed search + ablation")
    with open(OUT / "results.json", encoding="utf-8") as f:
        old = json.load(f)
    tab = old["search"]
    conf = old.get("conflict")
    if conf is None:
        conf = stage_conflict()

    from scipy import stats as _st
    pso_f = np.array([r["best_f"] for r in tab["PSO"]["runs"]], float)
    ga_f = np.array([r["best_f"] for r in tab["GA"]["runs"]], float)
    rs_f = np.array([r["best_f"] for r in tab["RS"]["runs"]], float)
    tt_rs = _st.ttest_rel(pso_f, rs_f)
    tt_ga = _st.ttest_rel(pso_f, ga_f)
    try:
        p_wx_rs = float(_st.wilcoxon(pso_f, rs_f).pvalue)
        p_wx_ga = float(_st.wilcoxon(pso_f, ga_f).pvalue)
    except Exception:
        p_wx_rs = p_wx_ga = float("nan")
    paired = dict(
        pso_minus_rs_pct=float(100 * (pso_f - rs_f).mean() / abs(rs_f.mean())),
        pso_minus_ga_pct=float(100 * (pso_f - ga_f).mean() / abs(ga_f.mean())),
        diff_rs=[float(v) for v in (pso_f - rs_f)],
        diff_ga=[float(v) for v in (pso_f - ga_f)],
        p_ttest_rs=float(tt_rs.pvalue), p_ttest_ga=float(tt_ga.pvalue),
        p_wilcoxon_rs=p_wx_rs, p_wilcoxon_ga=p_wx_ga,
        n_seeds=int(pso_f.size),
        wins_vs_rs=int((pso_f > rs_f).sum()),
        wins_vs_ga=int((pso_f > ga_f).sum()))
    log(f"  paired PSO-RS {paired['pso_minus_rs_pct']:+.1f}% "
        f"(t p={paired['p_ttest_rs']:.3f}, W p={paired['p_wilcoxon_rs']:.3f}, "
        f"wins {paired['wins_vs_rs']}/{paired['n_seeds']})")
    log(f"  paired PSO-GA {paired['pso_minus_ga_pct']:+.1f}% "
        f"(t p={paired['p_ttest_ga']:.3f}, W p={paired['p_wilcoxon_ga']:.3f}, "
        f"wins {paired['wins_vs_ga']}/{paired['n_seeds']})")

    tri, tri_grid, tri_j = stage_triage(tab)
    figures(tab, None, old["validation"], tri, tri_grid, conf, tri_j)

    RES = dict(conflict=conf, search=tab, ablation=old["ablation"],
               validation=old["validation"], holdout=old["holdout"],
               triage=tri, triage_grid=tri_grid, triage_jopt=tri_j,
               paired=paired, meta=old["meta"])
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, indent=2)
    log(f"done -> {OUT / 'results.json'}")


def stage_figs_only():
    """Re-render the figures from an existing results.json (layout tweaks only)."""
    src = OUT / "results.json"
    if not src.exists():
        log(f"figs-only: {src} not found - run `python code/run_final.py` first")
        return
    log("figs-only: re-rendering figures from results.json")
    with open(src, encoding="utf-8") as f:
        old = json.load(f)
    figures(old["search"], None, old["validation"], old["triage"],
            old.get("triage_grid"), old["conflict"], old.get("triage_jopt"))
    log("figs-only: done")


def main():
    conf = stage_conflict()

    tab, paired, res = stage_search()
    abl = stage_ablation()
    table, hold = stage_holdout(tab)
    tri, tri_grid, tri_j = stage_triage(tab)
    figures(tab, res, table, tri, tri_grid, conf, tri_j)

    RES = dict(conflict=conf, search=tab, ablation=abl, validation=table,
               holdout=hold, triage=tri, triage_grid=tri_grid,
               triage_jopt=tri_j, paired=paired,
               meta=dict(elapsed_s=time.perf_counter() - T0,
                         work_size=int(D.load_data_cached().green.shape[0]),
                         budget=int(BUDGET), n_phantom=16,
                         n_seeds=len(SEEDS), pso_pop=PSO_POP,
                         pso_iter=PSO_ITER, normalised_space=True))
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, indent=2)
    log(f"done -> {OUT / 'results.json'}")


if __name__ == "__main__":
    if "--recover" in sys.argv:
        stage_recover()
    elif "--figs" in sys.argv:
        stage_figs_only()
    else:
        main()