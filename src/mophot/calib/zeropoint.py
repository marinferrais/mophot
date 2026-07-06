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


def zeropoints_matrix(m_inst, m_err, cat_mag, cat_err, valid_pf, color=None,
                      color_term=False, robust=False, kappa=3.0, min_stars=3,
                      ref_ap=None):
    """Per-(aperture, frame) zero points from a dense comp matrix (tracked
    fields) — port of the ZP block of ``phot_diff.diffphot.ZeroPointSolver``.

    ``zeta_s = ZP + C * colour_s``: outliers are rejected once per frame at
    the representative aperture ``ref_ap``; the colour term ``C`` (one per
    aperture) comes from within-frame centring, which isolates it from the
    frame-to-frame ZP variation. ``robust`` replaces the inverse-variance
    weighted mean with the plain median of the surviving calibrators —
    insensitive to a single star toggling in/out of the clipped set (the
    frame-to-frame ZP "sawtooth").

    Parameters
    ----------
    m_inst, m_err : np.ndarray
        ``(n_ap, n_comp, n_time)`` instrumental magnitudes and their errors.
    cat_mag, cat_err : np.ndarray
        ``(n_comp,)`` catalog magnitudes (NaN where unmatched).
    valid_pf : np.ndarray
        ``(n_time, n_comp)`` per-frame usability.
    color : np.ndarray or None
        ``(n_comp,)`` catalog colours for the optional colour term.

    Returns
    -------
    tuple
        ``(zp, zp_err, n_used, C, good)`` — ``(n_ap, n_time)`` zero points
        and errors, ``(n_time,)`` calibrator counts, ``(n_ap,)`` colour
        coefficients, and the ``(n_time, n_comp)`` per-frame star mask.
    """
    n_ap, n_comp, n_time = m_inst.shape
    if ref_ap is None:
        ref_ap = n_ap // 2
    cat_mag = np.asarray(cat_mag, dtype=float)
    cat_err = np.asarray(cat_err, dtype=float)

    zeta = cat_mag[None, :, None] - m_inst                       # (ap, comp, t)
    sig = np.sqrt(m_err ** 2 + cat_err[None, :, None] ** 2)

    good = np.zeros((n_time, n_comp), dtype=bool)
    n_used = np.zeros(n_time, dtype=int)
    for t in range(n_time):
        good[t], n_used[t] = sigma_clip_mask(
            zeta[ref_ap, :, t], sig[ref_ap, :, t], valid_pf[t],
            kappa=kappa, min_stars=min_stars)

    gw = good.T[None, :, :]                                      # (1, comp, t)
    w = np.where(gw & np.isfinite(sig) & np.isfinite(zeta), 1.0 / sig ** 2, 0.0)
    use_color = color_term and color is not None and np.isfinite(color).any()
    with np.errstate(divide="ignore", invalid="ignore"):
        wsum = w.sum(axis=1)
        zbar = (w * np.nan_to_num(zeta)).sum(axis=1) / wsum       # (ap, t)
        if use_color:
            colb = np.where(np.isfinite(color), color, 0.0)[None, :, None]
            wc = np.where(np.isfinite(color)[None, :, None], w, 0.0)
            cbar = (wc * colb).sum(axis=1) / wsum
            dz = np.nan_to_num(zeta) - zbar[:, None, :]
            dc = colb - cbar[:, None, :]
            num = (wc * dz * dc).sum(axis=(1, 2))
            den = (wc * dc * dc).sum(axis=(1, 2))
            C = np.where(den > 0, num / den, 0.0)                 # (n_ap,)
            zp = zbar - C[:, None] * cbar
            colterm = C[:, None, None] * colb
        else:
            C = np.zeros(n_ap)
            zp = zbar
            colterm = 0.0
        if robust:
            import warnings
            zc = np.where(gw & np.isfinite(zeta), zeta - colterm, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                   # all-NaN frames
                zp = np.nanmedian(zc, axis=1)
        resid = np.nan_to_num(zeta) - zp[:, None, :] - colterm
        wvar = (w * resid ** 2).sum(axis=1) / wsum
        mean_sig2 = (w * np.nan_to_num(sig ** 2)).sum(axis=1) / wsum
        zp_err = np.sqrt(mean_sig2 + wvar)                        # (ap, t)

    bad = n_used < min_stars
    zp[:, bad] = np.nan
    zp_err[:, bad] = np.nan
    return zp, zp_err, n_used, C, good


def zeropoints_detections(det_radec, det_flux, det_sky, cat_radec, cat_mag,
                          cat_err, radii_px, fwhm, params, match_arcsec,
                          cat_color=None, color_term=False, robust=False,
                          kappa=3.0, min_stars=3, annulus_out=8.0, ref_ap=None):
    """Per-frame zero points from detections matched to the catalog each
    frame (drifting fields) — port of ``ZeroPointSolver._solve_detect``.

    Handles arbitrary field drift: every frame keeps whatever calibrators it
    has. A global colour term is fit across frames (within-frame centred),
    then each frame's zero point is re-fit with the correction applied.

    Parameters
    ----------
    det_radec, det_flux, det_sky : list
        Per frame: ``(n_det, 2)`` deg, ``(n_det, n_ap)`` ADU, ``(n_det,)``.
    cat_radec, cat_mag, cat_err : np.ndarray
        Catalog positions/magnitudes; ``cat_color`` optional.
    radii_px : np.ndarray
        ``(n_ap, n_time)`` pixel aperture radii; ``fwhm`` is ``(n_time,)``.

    Returns
    -------
    tuple
        ``(zp, zp_err, n_used, C, zp_used, cat_counts)`` — per-(ap, frame)
        zero points/errors, calibrator counts, the global colour coefficient,
        the per-frame RA/Dec of the stars actually used (video overlay), and
        per-catalog-star usage counts (control-star selection).
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    from ..noise import ccd_relative_variance

    n_time = len(det_radec)
    n_ap = radii_px.shape[0]
    if ref_ap is None:
        ref_ap = n_ap // 2
    cat = SkyCoord(cat_radec[:, 0] * u.deg, cat_radec[:, 1] * u.deg)
    n_cat = len(cat_mag)

    zp = np.full((n_ap, n_time), np.nan)
    zp_err = np.full((n_ap, n_time), np.nan)
    n_used = np.zeros(n_time, dtype=int)
    zp_used = [np.empty((0, 2)) for _ in range(n_time)]
    cat_counts = np.zeros(n_cat)
    recs = {}                                # frame -> (zeta, sig, w, color)
    for i in range(n_time):
        if len(det_radec[i]) < min_stars:
            continue
        det = SkyCoord(det_radec[i][:, 0] * u.deg, det_radec[i][:, 1] * u.deg)
        idx, sep, _ = det.match_to_catalog_sky(cat)
        m = sep.arcsec < match_arcsec
        if int(m.sum()) < min_stars:
            continue
        di, ci = np.where(m)[0], idx[m]
        flux = det_flux[i][di]                               # (n_match, n_ap)
        sky = det_sky[i][di]
        cmag, cerr = cat_mag[ci], cat_err[ci]

        r = radii_px[:, i]
        n_pix = np.pi * r ** 2
        r_in = max(float(r.max()), 5.0 * fwhm[i])
        n_ann = max(np.pi * ((annulus_out * fwhm[i]) ** 2 - r_in ** 2), 1.0)
        inst_err = 1.0857 * np.sqrt(ccd_relative_variance(
            flux, n_pix[None, :], n_ann, sky[:, None], params))
        m_inst = instrumental_mag(flux)                      # (n_match, n_ap)

        good, nused = sigma_clip_mask(
            cmag - m_inst[:, ref_ap], np.hypot(inst_err[:, ref_ap], cerr),
            np.ones(len(cmag), bool), kappa=kappa, min_stars=min_stars)
        if nused < min_stars:
            continue
        zeta = cmag[good, None] - m_inst[good, :]            # (n_good, n_ap)
        sig = np.hypot(inst_err[good, :], cerr[good, None])
        w = 1.0 / sig ** 2
        wsum = w.sum(0)
        zp[:, i] = (np.median(zeta, axis=0) if robust
                    else (w * zeta).sum(0) / wsum)
        zp_err[:, i] = np.sqrt((sig ** 2).mean(0)
                               + (w * (zeta - zp[:, i]) ** 2).sum(0) / wsum)
        n_used[i] = nused
        cgood = ci[good]
        colr = (np.asarray(cat_color, dtype=float)[cgood]
                if cat_color is not None else np.full(int(good.sum()), np.nan))
        recs[i] = (zeta, sig, w, colr)
        zp_used[i] = det_radec[i][di[good]]
        np.add.at(cat_counts, cgood, 1.0)

    # global colour term across frames, then re-fit each frame with it applied
    C = 0.0
    use_color = color_term and cat_color is not None
    if use_color and recs:
        num = den = 0.0
        for zeta, sig, w, colr in recs.values():
            fin = np.isfinite(colr)
            if int(fin.sum()) < 2:
                continue
            wr, zr, cl = w[fin, ref_ap], zeta[fin, ref_ap], colr[fin]
            ws = wr.sum()
            zb, cb = (wr * zr).sum() / ws, (wr * cl).sum() / ws
            num += (wr * (zr - zb) * (cl - cb)).sum()
            den += (wr * (cl - cb) ** 2).sum()
        C = float(num / den) if den > 0 else 0.0
        for i, (zeta, sig, w, colr) in recs.items():
            zc = zeta - C * np.where(np.isfinite(colr), colr, 0.0)[:, None]
            wsum = w.sum(0)
            zp[:, i] = (np.median(zc, axis=0) if robust
                        else (w * zc).sum(0) / wsum)
            zp_err[:, i] = np.sqrt((sig ** 2).mean(0)
                                   + (w * (zc - zp[:, i]) ** 2).sum(0) / wsum)

    return zp, zp_err, n_used, C, zp_used, cat_counts
