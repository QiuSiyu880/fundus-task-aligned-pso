"""
objectives.py -- objective functions for the enhancement search.

Two objectives are provided so that the *choice of objective* can be tested as
an experimental variable:

    J(x)      generic no-reference image quality (entropy, local contrast,
              sharpness, minus noise and saturation).  This is the "obvious"
              objective: it only needs the image itself.

    D(x)      task-aligned lesion detectability.  A synthetic lesion phantom is
              implanted once into the working-resolution image (fixed seed), and
              the objective is the mean per-lesion detectability index d-prime
              of the band-pass response.  It needs a lesion *model*, but no
              clinical annotation.

Both are deterministic, so every reported number is reproducible.

d-prime definition
------------------
For each implanted lesion, take the maximum band-pass response in a core disc
(r <= 2 px) and compare it with the robust location/scale of an annulus
(5 <= r <= 12 px) around the same point:

    z_i = (core_max - median(annulus)) / (1.4826 * MAD(annulus))

D(x) = mean_i z_i.  The annulus is local on purpose: it cancels the slowly
varying background so that the measure reflects *local* lesion contrast, which
is what a reader (or a detector) actually uses.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology

import drpso as D

# geometry of the detectability measurement (working resolution, px)
CORE_R = 2
ANN_IN = 5
ANN_OUT = 12
_R = ANN_OUT
_YY, _XX = np.mgrid[-_R:_R + 1, -_R:_R + 1]
_RR = np.sqrt(_XX ** 2 + _YY ** 2)
_CORE = _RR <= CORE_R
_ANN = (_RR >= ANN_IN) & (_RR <= ANN_OUT)


# ----------------------------------------------------------------------------
# phantom
# ----------------------------------------------------------------------------

def cheap_vessel_proxy(green: np.ndarray, fov: np.ndarray,
                       q: float = 0.93) -> np.ndarray:
    """Fast stand-in for a vessel mask, used only to keep phantom lesions off
    the vessel tree.  A Frangi filter at working resolution costs seconds; the
    phantom only needs a rough exclusion."""
    inv = 1.0 - ndi.gaussian_filter(green, 1.0)
    m = inv > np.quantile(inv[fov], q)
    return morphology.dilation(m, morphology.disk(2)) & fov


def build_phantom(d: D.FundusData, n_lesions: int = 16, sigma_les: float = 1.8,
                  c_lo: float = 0.10, c_hi: float = 0.22,
                  seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Implant `n_lesions` dark Gaussian blobs of random relative contrast.

    A microaneurysm is a focal round dark lesion of 20-150 um.  At the working
    resolution of 705 px for a 45-degree field this is roughly sigma = 1.5-2 px,
    so sigma = 1.8 px with 10-22 % relative depth is a fair detectability
    phantom (it is deliberately the *hard* end of the clinical range)."""
    return implant_dark(d, n_lesions, None, sigma_les=sigma_les,
                        c_lo=c_lo, c_hi=c_hi, seed=seed)


def implant_dark(d: D.FundusData, n_lesions: int, contrast: float | None,
                 avoid: np.ndarray | None = None, sigma_les: float = 1.8,
                 min_gap: int = 22, c_lo: float = 0.10, c_hi: float = 0.22,
                 seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Insert `n_lesions` dark Gaussian blobs into the green channel.

    contrast : fixed relative depth, or None for a uniform draw in
               [c_lo, c_hi].  Lesions are kept inside the field of view, off the
               optic disc (bright region) and, when `avoid` is given, off the
               vessel tree.
    """
    g, fov = d.green, d.fov
    n = g.shape[0]
    vessel = cheap_vessel_proxy(g, fov) if avoid is None else avoid
    rng = np.random.default_rng(seed)
    out = g.copy()
    cents: list[tuple[int, int]] = []

    rad = int(np.ceil(4 * sigma_les))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    prof = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_les ** 2))
    margin = int(0.12 * n)

    for _ in range(400000):
        if len(cents) >= n_lesions:
            break
        x = int(rng.integers(margin, n - margin))
        y = int(rng.integers(margin, n - margin))
        if not fov[y, x] or vessel[y, x] or g[y, x] > 0.45:
            continue
        if cents and np.linalg.norm(np.array(cents) - [x, y], axis=1).min() < min_gap:
            continue
        c = float(contrast if contrast is not None else rng.uniform(c_lo, c_hi))
        out[y - rad:y + rad + 1, x - rad:x + rad + 1] *= (1.0 - c * prof)
        cents.append((x, y))

    return out, np.array(cents, float)


# ----------------------------------------------------------------------------
# detectability
# ----------------------------------------------------------------------------

def bandpass(img: np.ndarray, sigma_flat: float = 40.0,
             s1: float = 2.0, s2: float = 5.0) -> np.ndarray:
    """Flat-field, then Difference-of-Gaussians tuned to the 1.5-4 px lesion
    scale.  A dark lesion produces a positive core."""
    f = img / (ndi.gaussian_filter(img, sigma_flat, mode="nearest") + 1e-6)
    return ndi.gaussian_filter(f, s2) - ndi.gaussian_filter(f, s1)


def per_lesion_z(resp: np.ndarray, cents: np.ndarray) -> np.ndarray:
    z = []
    lim = resp.shape
    for (x, y) in cents:
        xi, yi = int(round(x)), int(round(y))
        if (yi - _R < 0 or yi + _R >= lim[0] or xi - _R < 0 or xi + _R >= lim[1]):
            continue
        pat = resp[yi - _R:yi + _R + 1, xi - _R:xi + _R + 1]
        ann = pat[_ANN]
        med = float(np.median(ann))
        mad = float(np.median(np.abs(ann - med))) * 1.4826
        z.append((float(pat[_CORE].max()) - med) / (mad + 1e-9))
    return np.array(z, float)


def dprime(img: np.ndarray, cents: np.ndarray) -> float:
    if len(cents) == 0:
        return 0.0
    z = per_lesion_z(bandpass(img), cents)
    return float(z.mean()) if z.size else 0.0


def detect_rate(img: np.ndarray, cents: np.ndarray, thr: float = 3.0) -> float:
    if len(cents) == 0:
        return 0.0
    z = per_lesion_z(bandpass(img), cents)
    return float((z > thr).mean()) if z.size else 0.0


# ----------------------------------------------------------------------------
# objective factories
# ----------------------------------------------------------------------------

def make_quality_objective(d: D.FundusData):
    """J(x) -- generic no-reference quality.  PSO maximises it."""
    greens, fov = d.green, d.fov

    def obj(x):
        img = D.enhance(greens, fov, x)
        return D.fitness_from_metrics(D.quality_metrics(img, fov))

    return obj


def make_dprime_objective(phantom: np.ndarray, cents: np.ndarray,
                         fov: np.ndarray):
    """D(x) -- mean lesion detectability on the fixed phantom."""
    def obj(x):
        return dprime(D.enhance(phantom, fov, x), cents)
    return obj