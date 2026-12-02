"""
evaltools.py -- full-resolution evaluation tools for the DR screening pipeline.

Contains
    * vessel_mask        : Frangi-based retinal vessel segmentation (exclusion
                           mask for the lesion detector)
    * implant_lesions    : controlled lesion implantation with known contrast
    * lesion_response    : band-pass (DoG) lesion response map
    * detect_peaks       : peak picking on the response map
    * cnr                : contrast-to-noise ratio of implanted lesions
    * score_detection    : TP / FP / precision / recall / F1 against the
                           implanted ground truth
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology

import drpso as D


# ----------------------------------------------------------------------------
# Flat-field helper (duplicated on purpose: evaluation must be able to work on
# images that were NOT produced by the optimiser)
# ----------------------------------------------------------------------------

def flat_field(img: np.ndarray, fov: np.ndarray, sigma: float = 300.0) -> np.ndarray:
    illum = ndi.gaussian_filter(img, sigma, mode="nearest")
    r = img / (illum + 1e-6)
    lo, hi = np.percentile(r[fov], [1.0, 99.0])
    return np.clip((r - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def vessel_mask(green: np.ndarray, fov: np.ndarray, thr: float = 0.08,
                dilate: int = 3) -> np.ndarray:
    """Retinal vessels are elongated dark ridges.  Frangi's vesselness filter on
    the inverted flat-fielded image isolates them; a small dilation makes the
    mask conservative so that lesion candidates on vessel walls are discarded."""
    f = flat_field(green, fov)
    ves = filters.frangi(1.0 - f, sigmas=np.arange(1.5, 4.5, 0.5),
                         black_ridges=False)
    ves = ves / (ves.max() + 1e-12)
    m = (ves > thr) & fov
    return morphology.dilation(m, morphology.disk(dilate))


# ----------------------------------------------------------------------------
# Controlled lesion implantation
# ----------------------------------------------------------------------------

def implant_lesions(green: np.ndarray, fov: np.ndarray, n: int,
                    contrast: float, avoid: np.ndarray | None = None,
                    sigma_les: float = 3.0, min_gap: int = 26,
                    seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Insert `n` dark Gaussian blobs of relative contrast `contrast`.

    Microaneurysms are focal, round, low-contrast dark lesions of 20-150 um,
    i.e. roughly 3-8 px in a 45-degree 1411 px fundus image.  A Gaussian of
    sigma = 3 px with a depth of 5-25 % of the local intensity is a fair
    phantom for the *detectability* question this project asks.
    """
    rng = np.random.default_rng(seed)
    h, w = green.shape
    out = green.copy()
    cents: list[tuple[int, int]] = []

    rad = int(np.ceil(4 * sigma_les))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    prof = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_les ** 2))

    margin = int(0.15 * h)
    for _ in range(60000):
        if len(cents) >= n:
            break
        x = int(rng.integers(margin, w - margin))
        y = int(rng.integers(margin, h - margin))
        if not fov[y, x] or green[y, x] > 0.40:
            continue                      # outside pupil / on the optic disc
        if avoid is not None and avoid[y, x]:
            continue                      # on a vessel
        if cents and np.linalg.norm(np.array(cents) - [x, y], axis=1).min() < min_gap:
            continue
        out[y - rad:y + rad + 1, x - rad:x + rad + 1] *= (1.0 - contrast * prof)
        cents.append((x, y))

    return out, np.array(cents, float)


# ----------------------------------------------------------------------------
# Lesion response and peak detection
# ----------------------------------------------------------------------------

def lesion_response(img: np.ndarray, fov: np.ndarray,
                    s1: float = 2.0, s2: float = 5.0) -> np.ndarray:
    """Difference-of-Gaussians band-pass, tuned to the 3-8 px lesion scale.
    A dark lesion of that size produces a positive peak."""
    f = flat_field(img, fov)
    return ndi.gaussian_filter(f, s2) - ndi.gaussian_filter(f, s1)


def detect_peaks(resp: np.ndarray, fov: np.ndarray, vessel: np.ndarray | None,
                 k: float = 2.5, min_distance: int = 9) -> np.ndarray:
    """Keep local maxima above mean + k*sd of the response inside the valid
    region (pupil minus vessels)."""
    valid = fov.copy()
    if vessel is not None:
        valid &= ~vessel
    v = resp[valid]
    if v.size == 0:
        return np.zeros((0, 2))
    th = float(v.mean() + k * v.std())
    p = feature.peak_local_max(resp, min_distance=min_distance,
                               threshold_abs=th, exclude_border=False)
    if len(p):
        p = p[valid[p[:, 0], p[:, 1]]]
    return np.stack([p[:, 1], p[:, 0]], axis=1).astype(float) if len(p) else np.zeros((0, 2))


def cnr(resp: np.ndarray, cents: np.ndarray, fov: np.ndarray,
        vessel: np.ndarray, rad: int = 3) -> float:
    """Contrast-to-noise ratio of the implanted lesions against the background
    response distribution.  This is the standard detectability figure of merit
    for small low-contrast lesions."""
    vals = []
    for (x, y) in cents:
        xi, yi = int(round(x)), int(round(y))
        vals.append(resp[max(0, yi - rad):yi + rad + 1,
                         max(0, xi - rad):xi + rad + 1].max())
    vals = np.array(vals)
    bg = resp[fov & ~vessel]
    return float((vals.mean() - np.median(bg)) / (bg.std() + 1e-9))


def score_detection(pts: np.ndarray, truth: np.ndarray, radius: float = 8.0) -> dict:
    """One-to-one greedy matching, returns TP/FP/FN/P/R/F1."""
    if len(truth) == 0 or len(pts) == 0:
        return dict(tp=0, fp=len(pts), fn=len(truth), precision=0.0,
                    recall=0.0, f1=0.0, n=len(pts))
    d = np.linalg.norm(truth[:, None, :] - pts[None, :, :], axis=2)
    used_t, used_p = set(), set()
    for dist, i, j in sorted(((d[i, j], i, j) for i in range(d.shape[0])
                              for j in range(d.shape[1])), key=lambda t: t[0]):
        if dist > radius:
            break
        if i in used_t or j in used_p:
            continue
        used_t.add(i); used_p.add(j)
    tp = len(used_t)
    fp, fn = len(pts) - tp, len(truth) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r,
                f1=(2 * p * r / (p + r) if p + r else 0.0), n=len(pts))