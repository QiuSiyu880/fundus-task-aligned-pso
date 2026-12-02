"""
drpso.py -- PSO-optimised fundus image enhancement + fuzzy quality triage
for automated diabetic retinopathy screening.

Course: Applied Artificial Intelligence in Biomedical Applications
Algorithms (all covered by LN02 / LN04 / LN08 / LN10 / LN11 / LN12):
    * Swarm Intelligence -> Particle Swarm Optimisation (PSO)   [main]
    * Genetic Algorithm  -> same-budget baseline                [LN08]
    * Fuzzy Logic        -> Mamdani referral triage             [LN04/LN05]

Image model
-----------
A fundus camera records I(x,y) = L(x,y) * R(x,y), where L is a smooth
illumination field (vignetting, uneven flash, optical fall-off towards the
periphery) and R is the retinal reflectance that carries the clinical signal.
Dividing out an estimate of L ("flat-field correction") is the classical
optical remedy.  Because the haemoglobin absorption peak sits at 540-570 nm,
the green channel carries by far the highest lesion contrast, so all
processing is done on that channel.

Data: scikit-image built-in fundus photograph (1411x1411 RGB) plus its
companion microaneurysm annotation (102x102 binary).  No download required.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage as ndi
from skimage import color, data, exposure, measure, morphology, restoration, transform

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------

PARAM_NAMES = ["sigma_illum", "gain", "gamma", "clip_limit", "sharpen"]

# Search bounds of the 5-D parameter vector.
LOWER = np.array([40.0, 0.60, 0.45, 0.002, 0.00])
UPPER = np.array([400.0, 2.20, 1.80, 0.060, 2.50])

# Hand-tuned engineering baseline ("what an expert would dial in").
DEFAULT_X = np.array([200.0, 1.00, 1.00, 0.010, 0.50])

# Objective weights:  J = wH*H + wC*C + wS*S - wN*N - wB*B
W_ENTROPY = 0.40
W_CONTRAST = 0.25
W_SHARPNESS = 0.15
W_NOISE = 0.12
W_SATURATION = 0.08

WORK_SIZE = 705          # 1411 = 2 x 705, so this is an exact half-scale
NOISE_REF = 0.0020       # sensor noise sigma of the raw green channel
LAP_REF = 0.0018         # Laplacian variance of the raw green channel
CONTRAST_REF = 0.045     # local std reached by a good enhancement

TRIAGE_REFER = 60.0
TRIAGE_RECHECK = 30.0


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------

@dataclass
class FundusData:
    rgb: np.ndarray
    green: np.ndarray
    fov: np.ndarray
    truth: np.ndarray        # (K, 2) x, y of annotated microaneurysms
    truth_r: float           # acceptance radius (pixels)


def _circle_mask(shape, margin: float = 0.02) -> np.ndarray:
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = (min(h, w) / 2.0) * (1.0 - margin)
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def load_data(work_size: int = WORK_SIZE) -> FundusData:
    rgb_full = data.retina()
    mask_small = data.microaneurysms()

    rgb = transform.resize(rgb_full, (work_size, work_size), order=1,
                           preserve_range=True, anti_aliasing=True).astype(np.uint8)

    # The shipped annotation is a coarse mask: threshold, close the holes that
    # integer resize introduced, then take one centroid per lesion.
    m = transform.resize(mask_small.astype(float), (work_size, work_size),
                         order=0, preserve_range=True, anti_aliasing=False) > 100.0
    m = morphology.binary_closing(m, morphology.disk(2))
    m = morphology.remove_small_objects(m, min_size=25)
    lab, n = ndi.label(m)
    if n:
        cents = np.array(ndi.center_of_mass(m, lab, range(1, n + 1)))
        truth = np.stack([cents[:, 1], cents[:, 0]], axis=1)
    else:
        truth = np.zeros((0, 2))

    green = np.clip(color.rgb2gray(rgb), 0.0, 1.0)
    fov = _circle_mask((work_size, work_size))
    return FundusData(rgb=rgb, green=green, fov=fov, truth=truth,
                      truth_r=work_size * 0.020)   # 14 px at 705


# ----------------------------------------------------------------------------
# 2. Parametric enhancement operator
# ----------------------------------------------------------------------------

def enhance(green: np.ndarray, fov: np.ndarray, x: np.ndarray) -> np.ndarray:
    """5-parameter enhancement chain: flat-field -> gain -> gamma -> CLAHE ->
    unsharp mask.  Returns a float image in [0,1], zero outside the pupil."""
    sigma, gain, gamma, clip, sharpen = [float(v) for v in x]
    img = green

    # (a) flat-field correction: divide by a smoothed illumination estimate
    illum = ndi.gaussian_filter(img, sigma=sigma, mode="nearest")
    r_hat = img / (illum + 1e-6)
    lo, hi = np.percentile(r_hat[fov], [1.0, 99.0])
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    r_hat = np.clip((r_hat - lo) / (hi - lo), 0.0, 1.0)

    # (b) global gain and (c) display gamma
    out = np.clip(r_hat * gain, 0.0, 1.0) ** gamma

    # (d) local contrast: CLAHE
    out = exposure.equalize_adapthist(
        out, kernel_size=max(8, out.shape[0] // 16), clip_limit=clip, nbins=256)

    # (e) unsharp masking
    if sharpen > 1e-3:
        out = out + sharpen * (out - ndi.gaussian_filter(out, 1.4, mode="nearest"))

    return np.clip(out, 0.0, 1.0) * fov


# ----------------------------------------------------------------------------
# 3. No-reference quality metrics + fitness
# ----------------------------------------------------------------------------

def quality_metrics(img: np.ndarray, fov: np.ndarray) -> dict:
    """Five normalised descriptors plus their raw values.

    entropy        : Shannon entropy, 0-8 bits          -> /8
    contrast       : mean local std (3x3)               -> tanh(lc/0.045)
    sharpness      : variance of Laplacian (focus)      -> log-scale vs raw
    noise          : Immerkaer sigma estimate           -> log-scale vs raw
    saturation     : fraction of clipped pixels         -> /0.05
    """
    hist, _ = np.histogram(img[fov], bins=256, range=(0.0, 1.0))
    p = hist.astype(float)
    p /= max(p.sum(), 1.0)
    p = p[p > 0]
    ent = float(-(p * np.log2(p)).sum())

    mu = ndi.uniform_filter(img, 3, mode="nearest")
    mu2 = ndi.uniform_filter(img * img, 3, mode="nearest")
    lstd = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    lc = float(lstd[fov].mean())

    lapvar = float(ndi.laplace(img)[fov].var())
    noise = float(restoration.estimate_sigma(img, channel_axis=None,
                                            average_sigmas=True))

    sat = float(np.mean((img[fov] <= 1e-4) | (img[fov] >= 1 - 1e-4)))

    return {
        "entropy_bits": ent,
        "entropy_n": ent / 8.0,
        "contrast_raw": lc,
        "contrast_n": float(np.tanh(lc / CONTRAST_REF)),
        "sharp_raw": lapvar,
        "sharp_n": float(np.clip(np.log(max(lapvar, 1e-9) / LAP_REF) /
                                 np.log(12.0), 0.0, 1.0)),
        "noise_raw": noise,
        "noise_n": float(np.clip(np.log(max(noise, 1e-9) / NOISE_REF) /
                                 np.log(12.0), 0.0, 1.0)),
        "sat_raw": sat,
        "sat_n": float(np.clip(sat / 0.05, 0.0, 1.0)),
        "mean": float(img[fov].mean()),
    }


def fitness_from_metrics(m: dict) -> float:
    return (W_ENTROPY * m["entropy_n"] + W_CONTRAST * m["contrast_n"]
            + W_SHARPNESS * m["sharp_n"] - W_NOISE * m["noise_n"]
            - W_SATURATION * m["sat_n"])


# ----------------------------------------------------------------------------
# 4. Metaheuristics
# ----------------------------------------------------------------------------

@dataclass
class OptimResult:
    name: str
    best_x: np.ndarray
    best_f: float
    history: list = field(default_factory=list)
    n_eval: int = 0
    seconds: float = 0.0
    trace: list = field(default_factory=list)     # best-so-far over every eval


def _clip(x):
    return np.minimum(np.maximum(x, LOWER), UPPER)


def run_pso(obj, n_particles=30, n_iter=15, w=0.6, c1=1.6, c2=1.6,
            seed=0, name="PSO") -> OptimResult:
    """Global-best PSO (LN10):
         v <- w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x);  x <- x + v
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_eval, trace = 0, []
    best_f = -np.inf

    def record(f):
        nonlocal best_f, trace
        best_f = max(best_f, float(f))
        trace.append(best_f)

    X = LOWER + rng.random((n_particles, 5)) * (UPPER - LOWER)
    V = (rng.random((n_particles, 5)) - 0.5) * 0.1 * (UPPER - LOWER)
    F = np.array([obj(x) for x in X]); n_eval += n_particles
    for f in F:
        record(f)

    P, Pf = X.copy(), F.copy()
    g = P[int(np.argmax(Pf))].copy()
    gf = float(Pf.max())
    history = [gf]

    vmax = 0.2 * (UPPER - LOWER)
    for _ in range(n_iter):
        r1, r2 = rng.random((n_particles, 5)), rng.random((n_particles, 5))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        V = np.clip(V, -vmax, vmax)
        X = _clip(X + V)
        F = np.array([obj(x) for x in X]); n_eval += n_particles
        for f in F:
            record(f)
        better = F > Pf
        P[better], Pf[better] = X[better], F[better]
        i = int(np.argmax(Pf))
        if Pf[i] > gf:
            g, gf = P[i].copy(), float(Pf[i])
        history.append(gf)

    return OptimResult(name, g, gf, history, n_eval,
                       time.perf_counter() - t0, trace)


def run_ga(obj, n_pop=30, n_gen=15, pc=0.85, pm=0.12, k_tour=3, n_elite=2,
           seed=1, name="GA") -> OptimResult:
    """Real-coded GA: tournament selection, BLX-alpha crossover, Gaussian
    mutation, elitism (LN08)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_eval, trace, best_f = 0, [], -np.inf

    def record(f):
        nonlocal best_f, trace
        best_f = max(best_f, float(f))
        trace.append(best_f)

    X = LOWER + rng.random((n_pop, 5)) * (UPPER - LOWER)
    F = np.array([obj(x) for x in X]); n_eval += n_pop
    for f in F:
        record(f)
    history = [float(F.max())]

    def pick(F):
        idx = rng.integers(0, len(F), k_tour)
        return int(idx[np.argmax(F[idx])])

    for _ in range(n_gen):
        order = np.argsort(F)[::-1]
        newX = [X[i].copy() for i in order[:n_elite]]
        while len(newX) < n_pop:
            p1, p2 = X[pick(F)], X[pick(F)]
            if rng.random() < pc:
                a = rng.random(5)
                lo = np.minimum(p1, p2) - 0.3 * np.abs(p1 - p2)
                hi = np.maximum(p1, p2) + 0.3 * np.abs(p1 - p2)
                c = lo + a * (hi - lo)
            else:
                c = p1.copy()
            mask = rng.random(5) < pm
            if mask.any():
                c[mask] += rng.normal(0, 0.12, mask.sum()) * (UPPER - LOWER)[mask]
            newX.append(_clip(c))
        X = np.array(newX[:n_pop])
        F = np.array([obj(x) for x in X]); n_eval += n_pop
        for f in F:
            record(f)
        history.append(float(F.max()))

    i = int(np.argmax(F))
    return OptimResult(name, X[i].copy(), float(F[i]), history, n_eval,
                       time.perf_counter() - t0, trace)


def run_random_search(obj, n_eval=480, batch=30, seed=2,
                      name="Random search") -> OptimResult:
    """Uniform sampling with exactly the same evaluation budget."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_x, best_f = None, -np.inf
    history, trace = [], []
    done = 0
    while done < n_eval:
        k = min(batch, n_eval - done)
        X = LOWER + rng.random((k, 5)) * (UPPER - LOWER)
        F = np.array([obj(x) for x in X])
        done += k
        for f in F:
            best_f = max(best_f, float(f))
            trace.append(best_f)
        j = int(np.argmax(F))
        if F[j] >= best_f:
            best_x = X[j].copy()
        history.append(best_f)
    return OptimResult(name, best_x, best_f, history, n_eval,
                       time.perf_counter() - t0, trace)


# ----------------------------------------------------------------------------
# 5. Lesion candidate detection
# ----------------------------------------------------------------------------

@dataclass
class Detection:
    points: np.ndarray       # (M, 2) x, y
    feats: np.ndarray        # (M, 2) area, circularity
    response: np.ndarray     # (M,)   top-hat peak value


def detect_lesions(img: np.ndarray, fov: np.ndarray, k_sigma: float = 2.6,
                   min_area: int = 4, max_area: int = 260,
                   se_radius: int = 9) -> Detection:
    """Dark, small, round blobs -> microaneurysm candidates.

    Black top-hat with a structuring element larger than the lesion removes the
    vessel tree and the residual background gradient; an adaptive threshold
    (mean + k * sd of the top-hat response) keeps only outlier blobs.
    """
    se = morphology.disk(se_radius)
    bth = ndi.gaussian_filter(morphology.black_tophat(img, se), 0.8)

    v = bth[fov]
    th = float(v.mean() + k_sigma * v.std())
    cand = morphology.remove_small_objects((bth > th) & fov, min_size=min_area)
    lab, n = ndi.label(cand)

    pts, feats, resp = [], [], []
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        props = measure.regionprops(m.astype(np.uint8))[0]
        cy, cx = props.centroid
        per = props.perimeter
        circ = 4.0 * np.pi * area / (per ** 2) if per > 0 else 0.0
        pts.append((cx, cy))
        feats.append((area, min(circ, 1.0)))
        resp.append(float(bth[m].max()))

    if pts:
        return Detection(np.array(pts, float), np.array(feats, float),
                         np.array(resp, float))
    return Detection(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,)))


def evaluate_detection(det: Detection, truth: np.ndarray, radius: float) -> dict:
    """Greedy one-to-one matching within `radius`; P/R/F1 + localisation error."""
    nd, nt = len(det.points), len(truth)
    if nt == 0:
        return dict(tp=0, fp=nd, fn=0, precision=0.0, recall=0.0, f1=0.0,
                    loc_err=float("nan"), n_det=nd)
    if nd == 0:
        return dict(tp=0, fp=0, fn=nt, precision=0.0, recall=0.0, f1=0.0,
                    loc_err=float("nan"), n_det=0)

    d = np.linalg.norm(truth[:, None, :] - det.points[None, :, :], axis=2)
    used_t, used_d, errs = set(), set(), []
    for dist, i, j in sorted(((d[i, j], i, j) for i in range(d.shape[0])
                              for j in range(d.shape[1])), key=lambda t: t[0]):
        if dist > radius:
            break
        if i in used_t or j in used_d:
            continue
        used_t.add(i); used_d.add(j); errs.append(dist)

    tp = len(used_t)
    fp, fn = nd - tp, nt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r,
                f1=(2 * p * r / (p + r) if p + r else 0.0),
                loc_err=float(np.mean(errs)) if errs else float("nan"),
                n_det=nd)


# ----------------------------------------------------------------------------
# 6. Mamdani fuzzy triage (LN04 / LN05)
# ----------------------------------------------------------------------------

def _tri(x, a, b, c):
    y = np.zeros_like(x, float)
    if b > a:
        m = (x >= a) & (x <= b)
        y[m] = (x[m] - a) / (b - a)
    if c > b:
        m = (x > b) & (x <= c)
        y[m] = (c - x[m]) / (c - b)
    return np.clip(y, 0, 1)


def _trap(x, a, b, c, d):
    y = np.zeros_like(x, float)
    if b > a:
        m = (x >= a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        m = (x > c) & (x <= d)
        y[m] = (d - x[m]) / (d - c)
    return np.clip(y, 0, 1)


_OUT = np.linspace(0.0, 100.0, 401)
_MS_NORMAL = _tri(_OUT, 0.0, 0.0, 42.0)
_MS_RECHECK = _tri(_OUT, 25.0, 50.0, 78.0)
_MS_REFER = _tri(_OUT, 58.0, 100.0, 100.0)


def fuzzy_triage(quality: float, n_lesion: float, lesion_contrast: float) -> dict:
    """Mamdani inference, 3 inputs / 9 rules / centroid defuzzification.

    quality         : no-reference enhancement score J in [0, 1]
    n_lesion        : number of detected microaneurysm candidates (0-20)
    lesion_contrast : mean top-hat peak at those candidates (0-1)
    """
    q = float(np.clip(quality, 0, 1))
    n = float(np.clip(n_lesion, 0, 20))
    c = float(np.clip(lesion_contrast, 0, 1))

    q_poor = float(_trap(np.array([q]), 0.00, 0.00, 0.42, 0.52)[0])
    q_fair = float(_tri(np.array([q]), 0.42, 0.55, 0.68)[0])
    q_good = float(_trap(np.array([q]), 0.58, 0.68, 1.00, 1.00)[0])

    n_few = float(_trap(np.array([n]), 0.0, 0.0, 2.0, 5.0)[0])
    n_some = float(_tri(np.array([n]), 2.5, 7.0, 12.0)[0])
    n_many = float(_trap(np.array([n]), 8.0, 12.0, 20.0, 20.0)[0])

    c_weak = float(_trap(np.array([c]), 0.0, 0.0, 0.18, 0.32)[0])
    c_strong = float(_trap(np.array([c]), 0.25, 0.40, 1.0, 1.0)[0])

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

    mu = np.maximum(np.minimum(agg["normal"], _MS_NORMAL),
                    np.maximum(np.minimum(agg["recheck"], _MS_RECHECK),
                               np.minimum(agg["refer"], _MS_REFER)))
    score = 30.0 if mu.sum() < 1e-9 else float((_OUT * mu).sum() / mu.sum())

    if score >= TRIAGE_REFER:
        label = "refer to ophthalmologist"
    elif score >= TRIAGE_RECHECK:
        label = "re-capture / re-check"
    else:
        label = "normal, routine follow-up"

    return dict(score=score, label=label, firing=agg,
                memberships=dict(q=(q_poor, q_fair, q_good),
                                 n=(n_few, n_some, n_many),
                                 c=(c_weak, c_strong)))


# ----------------------------------------------------------------------------
# 7. Lesion implantation (controlled test set for the triage stage)
# ----------------------------------------------------------------------------

def implant_lesions(green: np.ndarray, fov: np.ndarray, n_lesions: int,
                    patch_r: int = 6, seed: int = 7):
    """Copy real microaneurysm patches onto vessel-free background.

    This is lesion implantation: the texture is real, only the position and the
    count are chosen by us, which gives a controlled set for the triage stage.
    """
    rng = np.random.default_rng(seed)
    src = load_data_cached().truth
    patches = []
    for (cx, cy) in src:
        x0, y0 = int(round(cx)) - patch_r, int(round(cy)) - patch_r
        x1, y1 = x0 + 2 * patch_r + 1, y0 + 2 * patch_r + 1
        if x0 < 0 or y0 < 0 or x1 > green.shape[1] or y1 > green.shape[0]:
            continue
        patches.append(green[y0:y1, x0:x1].copy())
    if not patches:
        return green.copy(), np.zeros((0, 2))

    out = green.copy()
    margin = int(0.16 * green.shape[0])
    centres, tries = [], 0
    while len(centres) < n_lesions and tries < 8000:
        tries += 1
        x = int(rng.integers(margin, green.shape[1] - margin))
        y = int(rng.integers(margin, green.shape[0] - margin))
        if not fov[y, x] or green[y, x] > 0.42:
            continue                       # outside pupil or on the optic disc
        if centres and np.linalg.norm(np.array(centres) - [x, y], axis=1).min() < 3 * patch_r:
            continue
        if len(src) and np.linalg.norm(src - [x, y], axis=1).min() < 3 * patch_r:
            continue
        p = patches[int(rng.integers(0, len(patches)))]
        out[y - patch_r:y - patch_r + p.shape[0],
            x - patch_r:x - patch_r + p.shape[1]] = p
        centres.append((x, y))
    return out, np.array(centres, float)


_DATA_CACHE: FundusData | None = None


def load_data_cached() -> FundusData:
    global _DATA_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = load_data()
    return _DATA_CACHE


if __name__ == "__main__":
    d = load_data_cached()
    print(f"image {d.rgb.shape}  annotated lesions {len(d.truth)}  "
          f"accept radius {d.truth_r:.1f} px")
    for tag, img in (("raw     ", d.green * d.fov),
                     ("default ", enhance(d.green, d.fov, DEFAULT_X))):
        m = quality_metrics(img, d.fov)
        det = detect_lesions(img, d.fov)
        ev = evaluate_detection(det, d.truth, d.truth_r)
        print(f"{tag} J={fitness_from_metrics(m):.4f} "
              f"H={m['entropy_n']:.2f} C={m['contrast_n']:.2f} "
              f"S={m['sharp_n']:.2f} N={m['noise_n']:.2f} B={m['sat_n']:.2f} | "
              f"det={ev['n_det']} TP={ev['tp']} F1={ev['f1']:.3f}")