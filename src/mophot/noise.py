"""Per-point uncertainties for the differential light curve.

Port of ``phot_diff.noise``, decoupled from the old
``Ensemble`` god-object: every function here takes plain arrays, so the
lightcurve step can feed it straight from the persisted tables.

The differential flux is a ratio F_diff = F_T / C, so relative errors add in
quadrature:

    (sigma_diff / F_diff)^2 = (sigma_T / F_T)^2 + (sigma_C / C)^2 + sigma_scint^2

with three a-priori terms:

* **target measurement noise** — the CCD equation (source shot noise + sky +
  read noise, with the finite-annulus background penalty);
* **comparison-ensemble noise** — the same CCD equation per comparison star,
  combined with the weights actually used to build C;
* **scintillation** — atmospheric, a noise floor that does *not* average down
  with more comparison stars (Osborn et al. 2015).

The a-priori prediction is then validated against the empirical
point-to-point scatter; their ratio says whether the noise model is complete
(ratio ~ 1) or there is unmodelled/red noise (ratio > 1).

Pure library: no file access, no imports from ``steps``/``store``/``cli``.
Instrument constants are resolved by ``Registry.noise_params`` (registry.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseParams:
    """Resolved detector / site constants used by the noise model."""

    gain: float            # e-/ADU
    read_noise: float      # e-
    diameter_cm: float | None
    elevation_m: float
    dark_current: float    # e-/pixel/frame


@dataclass
class NoiseModel:
    """Diagnostics: predicted vs empirical noise and the term breakdown."""

    params: NoiseParams
    predicted_white: float   # median a-priori sigma over clean frames
    empirical_pp: float      # point-to-point scatter, std(diff)/sqrt(2)
    ratio: float             # empirical / predicted (>1 => unmodelled noise)
    median_target: float     # median target-photon term (relative)
    median_ensemble: float   # median comparison-ensemble term (relative)
    median_scint: float      # median scintillation term (relative)
    rescaled: bool
    beta: float = 1.0        # red-noise inflation at the binning timescale (Pont 2006)
    sigma_red: float = 0.0   # correlated-noise floor on a binned point


def scintillation_rms(diameter_cm, airmass, elevation_m, exptime, coefficient=1.5):
    """Fractional scintillation noise (Osborn et al. 2015 practical form).

    ``coefficient`` is the empirical site factor (median ~1.5). Returns 0 if the
    aperture diameter is unknown.
    """
    if diameter_cm is None:
        return np.zeros_like(np.asarray(airmass, dtype=float))
    x = np.asarray(airmass, dtype=float)
    t = np.asarray(exptime, dtype=float)
    return (
        coefficient * 0.09
        * diameter_cm ** (-2.0 / 3.0)
        * x ** 1.75
        * np.exp(-elevation_m / 8000.0)
        / np.sqrt(2.0 * t)
    )


def ccd_relative_variance(flux_adu, n_pix, n_ann, sky_adu, params):
    """Relative variance (sigma/F)^2 from the CCD equation, in electrons.

    ``flux_adu`` is the net source flux, ``sky_adu`` the per-pixel background,
    ``n_pix``/``n_ann`` the aperture and annulus pixel counts (the annulus term
    is the finite-background penalty). Shapes broadcast together.
    """
    g = params.gain
    source_e = g * np.asarray(flux_adu, dtype=float)
    back = n_pix * (1.0 + n_pix / n_ann) * (
        g * np.asarray(sky_adu, dtype=float)
        + params.read_noise ** 2
        + params.dark_current
    )
    var_e = source_e + back
    with np.errstate(divide="ignore", invalid="ignore"):
        return var_e / source_e ** 2


def point_to_point_scatter(flux):
    """Empirical white noise from consecutive differences: std(diff)/sqrt(2).

    Insensitive to slow signal (rotation) because differencing removes it.
    Returns NaN with fewer than 3 finite points.
    """
    f = np.asarray(flux, dtype=float)
    f = f[np.isfinite(f)]
    if f.size < 3:
        return float("nan")
    return float(np.std(np.diff(f)) / np.sqrt(2))


def robust_point_to_point_scatter(flux):
    """:func:`point_to_point_scatter` with the biweight scale for the std:
    the white noise of the bulk of the points, which a few bad frames or a
    jump across a gap in the night do not inflate. NaN with fewer than 3
    finite points.
    """
    from astropy.stats import biweight_scale

    f = np.asarray(flux, dtype=float)
    f = f[np.isfinite(f)]
    if f.size < 3:
        return float("nan")
    return float(biweight_scale(np.diff(f)) / np.sqrt(2))


def noise_ratio(mag, err):
    """Observed over predicted frame-to-frame noise, robustly: the biweight
    scale of the consecutive differences of ``mag``, each divided by its
    predicted sigma ``hypot(err[i], err[i + 1])``. About 1 when ``err``
    describes the white noise, otherwise the factor to rescale it by.
    Points with a non-finite magnitude or a non-positive error are skipped;
    NaN with fewer than 3 left.

    Each difference is measured against its own prediction, so a night
    whose errors change (airmass, thin cloud) is not set by its noisiest
    part, and the biweight ignores the few bad frames and the jumps across
    gaps that set a plain std (they stay outliers, for the flags and the
    downstream clipping). Like any frame-to-frame measure it reads a signal
    much faster than the cadence as noise.
    """
    from astropy.stats import biweight_scale

    m = np.asarray(mag, dtype=float)
    e = np.asarray(err, dtype=float)
    use = np.isfinite(m) & np.isfinite(e) & (e > 0)
    m, e = m[use], e[use]
    if m.size < 3:
        return float("nan")
    return float(biweight_scale(np.diff(m) / np.hypot(e[:-1], e[1:])))


def local_residuals(time, mag, window, deg=2, min_neighbours=5, clip=5.0):
    """Leave-one-out residuals about a local trend: each point minus the
    value at its time of a degree-``deg`` polynomial fitted to the *other*
    points within ``window / 2`` of it (``time`` and ``window`` in the same
    unit). NaN where fewer than ``min_neighbours`` points are that close.

    Leaving the point out keeps the fit from absorbing its noise, so the
    residuals carry the noise on every timescale shorter than the window;
    a signal slower than the window (rotation) is followed by the trend.
    With ``clip``, a second pass leaves out of the fits the points whose
    first-pass residual is beyond ``clip`` robust sigma, so one bad frame
    does not drag the trend of its neighbours (it keeps its own residual).
    """
    t = np.asarray(time, dtype=float)
    x = np.asarray(mag, dtype=float)
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    half = window / 2.0
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")
    need = max(int(min_neighbours), deg + 2)

    def one_pass(usable):
        res = np.full(t.size, np.nan)
        for i in range(t.size):
            idx = np.r_[lo[i]:i, i + 1:hi[i]]
            idx = idx[usable[idx]]
            if idx.size < need:
                continue
            design = np.vander((t[idx] - t[i]) / half, deg + 1,
                               increasing=True)
            coef, *_ = np.linalg.lstsq(design, x[idx], rcond=None)
            res[i] = x[i] - coef[0]
        return res

    usable = np.ones(t.size, dtype=bool)
    res = one_pass(usable)
    fin = np.isfinite(res)
    if clip and fin.sum() > need:
        from astropy.stats import biweight_location, biweight_scale

        centre = biweight_location(res[fin])
        scale = biweight_scale(res[fin])
        if np.isfinite(scale) and scale > 0:
            usable = ~(fin & (np.abs(res - centre) > clip * scale))
            if not usable.all():
                # a point left with too few neighbours keeps its first pass
                second = one_pass(usable)
                res = np.where(np.isfinite(second), second, res)
    out = np.empty_like(res)
    out[order] = res
    return out


def local_scatter(time, mag, window, deg=2, min_points=8):
    """Robust scatter of a curve about its own local trend: the biweight
    scale of :func:`local_residuals`. NaN with fewer than ``min_points``
    residuals.

    A score for ranking apertures of one curve, not a calibrated noise: a
    leave-one-out residual also carries the trend's own error (a few tens of
    per cent, the same for every aperture sampled at the same times). It sees
    what consecutive differences miss, the noise slower than the cadence
    (seeing-driven aperture losses, stars drifting through the aperture), and
    ignores outliers and the jumps across gaps in the night.
    """
    from astropy.stats import biweight_scale

    r = local_residuals(time, mag, window, deg=deg)
    r = r[np.isfinite(r)]
    if r.size < min_points:
        return float("nan")
    return float(biweight_scale(r))


def red_noise_beta(time, flux, mask, bin_size, window):
    """Correlated-noise diagnostic (Pont, Zucker & Queloz 2006).

    The rotation signal is removed with a local quadratic fit over ``window``
    (days) — a *quadratic* (not a running median) so smooth signal curvature does
    not leak into the residuals and masquerade as red noise. The RMS of the
    residuals binned at the science ``bin_size`` is then compared to the
    white-noise ``1/sqrt(N)`` expectation. ``beta`` = observed/expected (>=1) is
    the factor by which a binned uncertainty must be inflated for red noise;
    ``sigma_red`` is the correlated-noise floor on a binned point. Red noise on
    timescales longer than ``window`` is absorbed by the detrend, not measured.

    Returns ``(beta, sigma_red)``.
    """
    t, f = time[mask], flux[mask]
    order = np.argsort(t)
    t, f = t[order], f[order]
    if t.size < 8:
        return 1.0, 0.0

    # local quadratic detrend: at each point fit deg-2 to neighbours within the
    # window and take the fit value there (the centred constant term)
    half = window / 2
    trend = np.empty_like(f)
    for i, ti in enumerate(t):
        sel = np.abs(t - ti) <= half
        if int(sel.sum()) >= 4:
            trend[i] = np.polyfit(t[sel] - ti, f[sel], 2)[-1]
        else:
            trend[i] = np.median(f[sel])
    resid = f - trend
    sw = np.std(np.diff(resid)) / np.sqrt(2)          # per-point white noise
    if not np.isfinite(sw) or sw == 0:
        return 1.0, 0.0

    edges = np.arange(t.min(), t.max() + bin_size, bin_size)
    which = np.digitize(t, edges)
    means, counts = [], []
    for b in np.unique(which):
        sel = which == b
        means.append(resid[sel].mean())
        counts.append(int(sel.sum()))
    means, counts = np.array(means), np.array(counts)

    multi = counts >= 2
    if multi.sum() < 2:
        return 1.0, 0.0
    n_eff = np.median(counts[multi])
    observed = np.std(means[multi])
    expected = sw / np.sqrt(n_eff)
    beta = max(observed / expected, 1.0)
    sigma_red = float(np.sqrt(max(observed ** 2 - expected ** 2, 0.0)))
    return float(beta), sigma_red


def comparison_variability_index(comp_flux, comp_sky, n_pix, n_ann, scint, params):
    """Per-comparison variability index = differential scatter / predicted noise.

    Each comparison star is divided by the (median) ensemble, which cancels the
    common atmospheric signal, so a *non-variable* star scatters at roughly the
    predicted *differential* noise (index ~ 1). A variable star — including the
    slow variables that Broeg's white-noise weighting barely penalises — has
    index >> 1. The predicted differential noise is ``sqrt(own^2 + ref^2)``: the
    median reference itself carries a noise floor common to every comp, so
    normalising by ``own`` alone would give a bright, stable comp a spuriously
    huge index and wrongly drop it (discarding the best comparisons).

    Parameters
    ----------
    comp_flux : np.ndarray
        ``(n_time, n_comp)`` net flux (ADU) at a representative aperture.
    comp_sky : np.ndarray
        ``(n_time, n_comp)`` per-comp background (ADU/pixel).
    n_pix, n_ann, scint : np.ndarray
        ``(n_time,)`` aperture area, annulus pixel count, scintillation rms.
    params : NoiseParams

    Returns
    -------
    np.ndarray
        Variability index per comparison star (``(n_comp,)``).
    """
    nf = comp_flux / np.nanmean(comp_flux, axis=0)
    ref = np.nanmedian(nf, axis=1, keepdims=True)
    measured = np.nanstd(nf / ref, axis=0)
    relvar = ccd_relative_variance(
        comp_flux, n_pix[:, None], n_ann[:, None], comp_sky, params
    )
    sigma_own = np.sqrt(np.nanmedian(relvar, axis=0) + np.nanmedian(scint) ** 2)
    # the reference (median ensemble) noise is common to every comp; estimate it
    # from the brightest comps (lowest own-noise), where measured ~ sigma_ref, and
    # fold it into the denominator so bright stable comps are not falsely flagged.
    order = np.argsort(sigma_own)
    k = max(5, len(sigma_own) // 10)
    sigma_ref = float(np.nanmedian(measured[order[:k]]))
    predicted = np.sqrt(sigma_own ** 2 + sigma_ref ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return measured / predicted


def differential_error_budget(target_flux, target_sky, comp_flux, comp_sky,
                              weights, n_pix, n_ann, scint, params,
                              target_rel=None):
    """A-priori relative uncertainty of the differential flux F_T / C.

    Was the core of ``phot_diff.noise.differential_errors``, now on plain
    arrays; empirical rescaling, red-noise beta and the invalid-frame masking
    are the lightcurve step's job.

    Parameters
    ----------
    target_flux, target_sky : np.ndarray
        ``(n_time,)`` target net flux (ADU) and per-pixel background.
    comp_flux, comp_sky : np.ndarray
        ``(n_comp, n_time)`` comparison fluxes and their own backgrounds.
    weights : np.ndarray
        ``(n_comp,)`` ensemble weights actually used to build C (non-finite
        or negative weights are treated as zero).
    n_pix, n_ann, scint : np.ndarray
        ``(n_time,)`` aperture area, annulus pixel count, scintillation rms.
    params : NoiseParams

    Returns
    -------
    tuple
        ``(rel, terms)`` — the ``(n_time,)`` relative sigma and a dict of the
        per-frame variance terms ``{"target", "ensemble", "scint"}`` for
        diagnostics (each ``(n_time,)``).
    """
    target_flux = np.asarray(target_flux, dtype=float)
    n_pix = np.asarray(n_pix, dtype=float)
    n_ann = np.asarray(n_ann, dtype=float)
    scint = np.asarray(scint, dtype=float)

    # 1) target shot+sky+RN term - or, when the measurement carries its own
    #    relative error (the matched-filter fit, whose noise area is
    #    the trail footprint rather than the aperture), that error directly
    if target_rel is not None:
        vt = np.asarray(target_rel, dtype=float) ** 2
    else:
        vt = ccd_relative_variance(target_flux, n_pix, n_ann, target_sky,
                                   params)

    # 2) comparison-ensemble term, weighted as the artificial LC actually was,
    #    using each comp's own background (not the target's)
    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    vc_i = ccd_relative_variance(
        comp_flux, n_pix[None, :], n_ann[None, :], comp_sky, params
    )
    wsum = np.sum(w)
    if wsum > 0:
        ve = np.sum((w[:, None] ** 2) * vc_i, axis=0) / wsum ** 2
    else:
        ve = np.zeros_like(vt)

    # 3) scintillation floor
    vs = scint ** 2

    with np.errstate(invalid="ignore"):
        rel = np.sqrt(vt + ve + vs)
    return rel, {"target": vt, "ensemble": ve, "scint": vs}
