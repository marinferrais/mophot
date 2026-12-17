"""Method ``broeg`` — Broeg (2005) weighted-ensemble differential photometry.

The ensemble approach: the artificial comparison lightcurve is built
from the dense common-star matrix with Eloy's iterative weights; the best
aperture is the one whose differential curve has the lowest scatter
(``rank_apertures``; with ``aperture_scatter = "p2p"`` Eloy's own
``stddiff`` choice, as before) over the ``min_aperture_px`` floor.
Relative by construction — no absolute anchor (``broeg_zp`` adds one,
``solvers/zp.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
from eloy import flux as eloy_flux

from ..noise import differential_error_budget
from .base import Bundle, Curve, aperture_mask, choose_aperture, make_control


def broeg_diff(bundle: Bundle):
    """The shared Broeg solve: ``(diffs, weights, best, bad, chosen_by)`` —
    the full differential cube, the comp weights, the chosen aperture, the
    unusable-frame mask (also the backbone of ``broeg_zp``) and the
    criterion that chose the aperture."""
    n_ap, n_comp, n_time = bundle.comp_flux.shape
    bad = (~bundle.valid
           | ~np.isfinite(bundle.tgt_flux[bundle.ref_ap])
           | (bundle.tgt_flux[bundle.ref_ap] <= 0))
    solve_flux = bundle.tgt_flux.copy()
    for a in range(n_ap):                    # auto_diff cannot take NaNs
        fill = np.nanmedian(np.where(bad, np.nan, solve_flux[a]))
        solve_flux[a, bad] = fill if np.isfinite(fill) else 1.0

    full = np.concatenate([bundle.comp_flux, solve_flux[:, None, :]], axis=1)
    with warnings.catch_warnings():
        # eloy's weighting emits benign all-NaN-slice RuntimeWarnings
        warnings.simplefilter("ignore", RuntimeWarning)
        diffs, weights = eloy_flux.auto_diff(full, n_comp)
        ap_ok = aperture_mask(bundle.radii_px, bundle.min_aperture_px,
                              bundle.forced_ap)
        chosen_by = "p2p"
        if bundle.aperture_scatter == "local":
            # the differential curve in magnitudes, without the frames
            # filled in for auto_diff above
            with np.errstate(divide="ignore", invalid="ignore"):
                dmag = -2.5 * np.log10(diffs[:, n_comp].astype(float))
            best, chosen_by = choose_aperture(
                bundle, dmag, ~bad & ~bundle.contaminated, ap_ok)
        if chosen_by == "p2p":                  # Eloy's choice, as before
            idxs = np.where(ap_ok)[0]
            best = int(idxs[eloy_flux.optimal_flux(diffs[idxs][:, n_comp],
                                                   method="stddiff")])
    return diffs, weights, best, bad, chosen_by


def solve(bundle: Bundle) -> Curve:
    n_comp = bundle.comp_flux.shape[1]
    diffs, weights, best, bad, chosen_by = broeg_diff(bundle)

    lc_flux = diffs[best, n_comp].astype(float).copy()
    lc_flux[bad] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = -2.5 * np.log10(lc_flux)
    clean = np.isfinite(mag) & ~bundle.contaminated
    mag -= np.nanmedian(mag[clean]) if clean.any() else 0.0

    n_pix = np.pi * bundle.radii_px[best] ** 2
    r_in = np.maximum(bundle.radii_px.max(axis=0), 5.0 * bundle.fwhm)
    # keep the outer radius beyond a wide (comet) aperture so the annulus
    # area stays positive (matches detect.annulus_radii's guard)
    r_out = np.maximum(8.0 * bundle.fwhm, r_in + 3.0 * bundle.fwhm)
    n_ann = np.maximum(np.pi * (r_out ** 2 - r_in ** 2), 1.0)
    w = np.asarray(weights[best][:n_comp], dtype=float)
    # the target term uses the measurement's own error: identical to the CCD
    # model for aperture fluxes (photometry computed tgt_err that way), and
    # the honest (smaller) fit error for matched-filter fluxes
    with np.errstate(divide="ignore", invalid="ignore"):
        t_rel = np.abs(bundle.tgt_err[best] / bundle.tgt_flux[best])
    rel, _terms = differential_error_budget(
        bundle.tgt_flux[best], bundle.tgt_sky, bundle.comp_flux[best],
        bundle.comp_sky, w, n_pix, n_ann, bundle.scint, bundle.params,
        target_rel=t_rel)
    err_pho = 1.0857 * rel
    err_pho[~np.isfinite(mag)] = np.nan

    control = None
    if bundle.control and bundle.control.get("matrix_col", -1) >= 0:
        k = int(bundle.control["matrix_col"])
        d = np.asarray(diffs[best, k, :], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            cmag = -2.5 * np.log10(np.where(d > 0, d, np.nan))
        # relative reduction: repeatability about the comp's own median
        control = make_control(cmag, np.isfinite(cmag),
                               {**bundle.control, "catalog_mag": float("nan")})

    nan = np.full(len(bundle.jd), np.nan)
    return Curve(
        mag=mag, err_pho=err_pho, err_abs=nan.copy(), flux_rel=lc_flux,
        best_ap=best, method="broeg/stddiff", calibrated=False,
        zp_used=nan.copy(), zp_err_used=nan.copy(), rescalable=True,
        control=control,
        extras={"weights": w, "n_comps": n_comp,
                "aperture_scatter": chosen_by},
    )
