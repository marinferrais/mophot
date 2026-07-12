"""Trail-model / matched-filter photometry, phase 1 (DESIGN.md §12.2).

A trailed source is the PSF dragged along a line at the (known) ephemeris
rate, so its model is ``K = PSF ⊛ line(L, θ)`` — nothing about the trail
geometry is fitted. Phase 1 uses an analytic Gaussian PSF from the frame's
measured FWHM: the SNR gain of matched filtering comes from the *weighting*,
not PSF fidelity, and Gaussian ⊛ line has a closed form,

    K(u, v) = N(v; σ) · [Φ((u+h)/σ) − Φ((u−h)/σ)] / 2h

in trail coordinates (u along, v across, h = L/2), reducing to the plain
Gaussian for h → 0. The measurement is one weighted linear least-squares
amplitude + constant local background over a stamp — the optimal linear
estimator for a known shape in background-limited noise.

The point-source (h = 0) fit on bright field stars ties the model fluxes to
the aperture-ladder system (per-frame, per-rung aperture corrections), so
the §5 solvers can consume matched-filter fluxes as a virtual ladder.

Pure library: numpy/scipy only, no file access.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

from .apertures import segment_distance

_MIN_PIX = 20          # fewest unmasked stamp pixels for a meaningful fit
_STAMP_SIGMAS = 4.0    # stamp margin around the trail, in PSF sigmas


def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def trail_kernel(xx, yy, p0, p1, sigma):
    """The unit-sum trail model sampled at pixel centres ``(xx, yy)``.

    ``p0``/``p1`` are the trail endpoints (equal for a point source),
    ``sigma`` the Gaussian PSF sigma in pixels. Discretely normalised so a
    fitted amplitude is the total flux in ADU.
    """
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 1e-6:
        k = np.exp(-((xx - xm) ** 2 + (yy - ym) ** 2) / (2.0 * sigma ** 2))
    else:
        ct, st = (x1 - x0) / length, (y1 - y0) / length
        u = (xx - xm) * ct + (yy - ym) * st
        v = -(xx - xm) * st + (yy - ym) * ct
        h = 0.5 * length
        along = _phi((u + h) / sigma) - _phi((u - h) / sigma)
        k = along * np.exp(-v ** 2 / (2.0 * sigma ** 2))
    s = float(k.sum())
    if s <= 0:
        return np.zeros_like(k)
    return k / s


def _lsq_amplitude(data, kernel, mask, sigma_pix):
    """Weighted (constant sigma) linear LSQ of ``data ≈ A·kernel + b`` over
    ``mask``. Returns ``(A, b, var_A, chi)`` — chi is the reduced residual
    chi (~1 when the model fits to the noise) — or None when degenerate."""
    m = mask & np.isfinite(data)
    n = int(m.sum())
    if n < _MIN_PIX:
        return None
    k, d = kernel[m], data[m]
    sk, skk = float(k.sum()), float((k * k).sum())
    sd, skd = float(d.sum()), float((k * d).sum())
    det = skk * n - sk * sk
    if det <= 0:
        return None
    amp = (skd * n - sk * sd) / det
    bkg = (skk * sd - sk * skd) / det
    var_amp = sigma_pix ** 2 * n / det
    resid = d - amp * k - bkg
    chi = float(np.sqrt(np.mean((resid / sigma_pix) ** 2)))
    return amp, bkg, var_amp, chi


def _shift_vertex(chi2s):
    """Vertex of the parabola through chi^2 at shifts (-1, 0, +1) px; NaN
    when the minimum is not bracketed."""
    c_m, c_0, c_p = chi2s
    denom = c_m - 2.0 * c_0 + c_p
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    return float(np.clip(0.5 * (c_m - c_p) / denom, -1.0, 1.0))


def fit_trail(data, p0, p1, sigma, bkg_rms, gain,
              sources_xy=None, mask_radius=0.0):
    """Matched-filter photometry of one trailed (or point) source.

    Parameters mirror :func:`mophot.phot.apertures.stadium_photometry`:
    ``p0``/``p1`` the trail endpoints (px), ``sigma`` the PSF sigma (px),
    ``bkg_rms`` the per-pixel sky noise (ADU), ``gain`` e-/ADU. Detected
    sources within ``mask_radius`` of the stamp — except any sitting on the
    trail itself, which is the target — have their pixels excluded from the
    fit (an aperture can only swallow a contaminant; the fit can ignore it).

    Returns a dict: ``flux`` (total, ADU), ``flux_err`` (fit + source
    Poisson), ``sky`` (fitted constant background), ``chi`` (reduced
    residual, ~1 = clean), ``d_along``/``d_cross`` (px offsets of the chi^2
    minimum along/across the trail: ephemeris-timing and astrometry checks).
    All-NaN when the fit is impossible (off frame, over-masked, degenerate).
    """
    bad = {"flux": np.nan, "flux_err": np.nan, "sky": np.nan,
           "chi": np.nan, "d_along": np.nan, "d_cross": np.nan}
    h, w = data.shape
    margin = _STAMP_SIGMAS * sigma + 2.0
    x_lo = int(np.floor(min(p0[0], p1[0]) - margin))
    x_hi = int(np.ceil(max(p0[0], p1[0]) + margin)) + 1
    y_lo = int(np.floor(min(p0[1], p1[1]) - margin))
    y_hi = int(np.ceil(max(p0[1], p1[1]) + margin)) + 1
    x_lo, x_hi = max(x_lo, 0), min(x_hi, w)
    y_lo, y_hi = max(y_lo, 0), min(y_hi, h)
    if x_hi - x_lo < 3 or y_hi - y_lo < 3:
        return bad
    stamp = np.asarray(data[y_lo:y_hi, x_lo:x_hi], dtype=float)
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi].astype(float)

    mask = np.ones(stamp.shape, dtype=bool)
    if sources_xy is not None and len(sources_xy) and mask_radius > 0:
        for sx, sy in np.asarray(sources_xy, dtype=float):
            if not (x_lo - mask_radius < sx < x_hi + mask_radius
                    and y_lo - mask_radius < sy < y_hi + mask_radius):
                continue
            on_trail = segment_distance(np.array([sx]), np.array([sy]),
                                        np.asarray(p0), np.asarray(p1))[0]
            if on_trail < mask_radius:      # the target itself — keep it
                continue
            mask &= np.hypot(xx - sx, yy - sy) >= mask_radius

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    kern = trail_kernel(xx, yy, p0, p1, sigma)
    fit = _lsq_amplitude(stamp, kern, mask, bkg_rms)
    if fit is None:
        return bad
    amp, bkg, var_amp, chi = fit

    # chi^2 parabola over +/-1 px kernel shifts along / across the trail:
    # the vertex offsets are free timing (along) and astrometry (across)
    # diagnostics — no extra nonlinear fitting
    length = float(np.hypot(*(p1 - p0)))
    if length > 1e-6:
        unit = (p1 - p0) / length
    else:
        unit = np.array([1.0, 0.0])
    normal = np.array([-unit[1], unit[0]])
    shifts = {}
    for name, vec in (("d_along", unit), ("d_cross", normal)):
        chi2s = []
        for s in (-1.0, 0.0, 1.0):
            if s == 0.0:
                chi2s.append(chi ** 2)
                continue
            k_s = trail_kernel(xx, yy, p0 + s * vec, p1 + s * vec, sigma)
            f_s = _lsq_amplitude(stamp, k_s, mask, bkg_rms)
            chi2s.append(f_s[3] ** 2 if f_s is not None else np.nan)
        shifts[name] = _shift_vertex(chi2s)

    var_flux = var_amp + max(amp, 0.0) / max(gain, 1e-6)
    return {"flux": float(amp), "flux_err": float(np.sqrt(var_flux)),
            "sky": float(bkg), "chi": chi,
            "d_along": shifts["d_along"], "d_cross": shifts["d_cross"]}


def point_apcorr(data, coords, ladder_flux, sigma, bkg_rms, gain,
                 min_stars=3):
    """Per-rung aperture corrections tying the ladder to the model system.

    ``coords`` are (n, 2) positions of bright, isolated, unsaturated stars;
    ``ladder_flux`` their (n, n_ap) aperture fluxes (already measured by the
    photometry step). Each star gets a point-source (h=0) model fit; the
    correction per rung is the sigma-free median of ``aperture / total``,
    i.e. the capture fraction the comps are measured with. Returns
    ``(apcorr (n_ap,), n_used)`` — NaN when fewer than ``min_stars`` fits
    survive, in which case the lightcurve falls back to the aperture ladder.
    """
    ladder_flux = np.asarray(ladder_flux, dtype=float)
    n_ap = ladder_flux.shape[1] if ladder_flux.ndim == 2 else 0
    ratios = []
    for (x, y), row in zip(np.asarray(coords, dtype=float), ladder_flux):
        res = fit_trail(data, (x, y), (x, y), sigma, bkg_rms, gain)
        total = res["flux"]
        if not (np.isfinite(total) and total > 0):
            continue
        with np.errstate(invalid="ignore"):
            ratios.append(row / total)
    if len(ratios) < min_stars:
        return np.full(n_ap, np.nan), 0
    return np.nanmedian(np.asarray(ratios), axis=0), len(ratios)
