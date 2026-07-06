"""Per-frame photometric zero point (catalog calibration).

Port of ``phot_diff.zeropoint`` (DESIGN.md §2). Follows PhotometryPipeline
(Mommert 2017, A&C 18, 47), Section 2.2.4: the zero point of a frame is the
inverse-variance weighted mean of the residuals ``zeta_i = m_cat,i -
m_inst,i``, with the largest outlier rejected iteratively (blends,
variables, galaxies) down to a floor, and a conservative zero-point
uncertainty (their Eq. 2). No color term by default (single-band, like PP);
it can be enabled when catalog colors are available.

Pure library: numpy in, numbers out; no file access, no imports from
``steps``/``store``/``cli``.
"""

from __future__ import annotations

import numpy as np


def fit_zeropoint(m_inst, m_inst_err, m_cat, m_cat_err,
                  kappa=3.0, min_frac=0.5, min_stars=3):
    """Fit one frame's magnitude zero point from catalog stars.

    Parameters
    ----------
    m_inst, m_inst_err : array
        Instrumental magnitudes (``-2.5 log10 flux``) and their errors.
    m_cat, m_cat_err : array
        Catalog magnitudes and their errors (same band).
    kappa : float
        Outliers beyond this many sigma are rejected, largest first.
    min_frac : float
        Never reject below this fraction of the initial usable stars.
    min_stars : int
        Minimum stars for a valid calibration.

    Returns
    -------
    tuple
        ``(zp, zp_err, n_used)`` — ``(nan, nan, 0)`` if calibration is impossible.
    """
    m_inst = np.asarray(m_inst, dtype=float)
    m_cat = np.asarray(m_cat, dtype=float)
    si = np.asarray(m_inst_err, dtype=float)
    sc = np.asarray(m_cat_err, dtype=float)

    zeta = m_cat - m_inst
    sigma = np.hypot(si, sc)
    idx = np.where(np.isfinite(zeta) & np.isfinite(sigma) & (sigma > 0))[0]
    if idx.size < min_stars:
        return np.nan, np.nan, 0

    keep = idx.copy()
    floor = max(min_stars, int(np.ceil(min_frac * idx.size)))
    while True:
        z, s = zeta[keep], sigma[keep]
        w = 1.0 / s ** 2
        zp = float(np.sum(w * z) / np.sum(w))
        resid = np.abs(z - zp) / s
        jmax = int(np.argmax(resid))
        if resid[jmax] <= kappa or keep.size <= floor:
            break
        keep = np.delete(keep, jmax)

    z, s = zeta[keep], sigma[keep]
    w = 1.0 / s ** 2
    zp = float(np.sum(w * z) / np.sum(w))
    # conservative zero-point uncertainty (Mommert 2017, Eq. 2): mean residual
    # uncertainty (in quadrature) plus the weighted scatter of the residuals
    weighted_var = float(np.sum(w * (z - zp) ** 2) / np.sum(w))
    zp_err = float(np.sqrt(np.mean(s ** 2) + weighted_var))
    return zp, zp_err, int(keep.size)


def sigma_clip_mask(zeta, sigma, valid, kappa=3.0, min_frac=0.5, min_stars=3):
    """Per-frame calibrator selection by iterative batch sigma-clipping.

    Returns ``(good_mask, n_used)``. Equivalent in spirit to PP's one-at-a-time
    rejection but vectorised, so it scales to many frames x apertures.
    """
    good = (np.asarray(valid, bool) & np.isfinite(zeta) & np.isfinite(sigma)
            & (sigma > 0))
    n0 = int(good.sum())
    if n0 < min_stars:
        return np.zeros_like(good), 0
    floor = max(min_stars, int(np.ceil(min_frac * n0)))
    for _ in range(10):
        w = np.where(good, 1.0 / sigma ** 2, 0.0)
        zp = np.sum(w * np.where(good, zeta, 0.0)) / np.sum(w)
        resid = np.abs(zeta - zp) / sigma
        bad = good & (resid > kappa)
        if not bad.any() or good.sum() - bad.sum() < floor:
            break
        good = good & ~bad
    return good, int(good.sum())


def instrumental_mag(flux):
    """Instrumental magnitude ``-2.5 log10(flux)`` (NaN for non-positive flux)."""
    flux = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = -2.5 * np.log10(flux)
    m[~np.isfinite(m)] = np.nan
    return m
