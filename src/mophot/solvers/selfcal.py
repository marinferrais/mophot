"""Methods ``selfcal`` and ``selfcal_zp`` — self-calibration / ubercal.

The calibrate step solved ``m_inst(star, frame) = M_star + ZP_frame`` (on
the fixed comp list, or on chained detections when the field drifts) at the
reference aperture, and gave every other aperture the frame's aperture
correction measured on the same stars: ``zp[a] = corr[a] - ZP_frame``. The
target's curve in aperture ``a`` is simply ``m_inst[a] + zp[a]``,
internally consistent as stars come and go. The reported aperture is
chosen as for ``zeropoint`` (lowest scatter, ``rank_apertures``, or the
pinned one in comet mode); the aperture correction's error adds to the
point's photometric error.

``selfcal`` is relative (median 0). ``selfcal_zp`` adds one catalog level
per piece of the star network, ``C = median(cat - M_star)`` (calibrate puts
it in ``zp``): the shape stays the self-calibrated one, the level is
absolute, and ``err_abs`` is the level's error. Its check is the
frame-by-frame catalog zero point, fitted as for ``zeropoint``: where the
two disagree beyond their noise, one of them is wrong in that frame — the
self-calibration through a flat-field pattern the drift carries along, or
the catalog fit through too few or odd stars.
"""

from __future__ import annotations

import numpy as np

from .base import Bundle, Curve, aperture_mask, choose_aperture, control_on_zp, \
    instrumental_target, make_control

ZP_CHECK_KAPPA = 4.0     # catalog vs selfcal zero point: flag beyond this sigma


def zp_check_sigma(zp_cat_err, n_cat, zp_err):
    """Frame-to-frame error of the catalog-minus-selfcal zero point: the
    per-frame catalog zero point's ``zp_err`` over sqrt(N) (that ``zp_err``
    is the calibrators' scatter, Mommert 2017, not the error of their mean)
    and the aperture correction's error."""
    n = np.asarray(n_cat, dtype=float)
    n = np.where(n > 0, n, np.nan)
    zp_err = np.asarray(zp_err, dtype=float)
    return np.hypot(np.asarray(zp_cat_err, dtype=float) / np.sqrt(n),
                    np.where(np.isfinite(zp_err), zp_err, 0.0))


def zp_disagree(check, sigma, kappa=ZP_CHECK_KAPPA):
    """Frames where the catalog and the self-calibrated zero points disagree:
    their difference is off its night median by more than ``kappa`` sigma."""
    check = np.asarray(check, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    ok = np.isfinite(check) & np.isfinite(sigma)
    out = np.zeros(check.shape, dtype=bool)
    if ok.any():
        out[ok] = np.abs(check[ok] - np.median(check[ok])) > kappa * sigma[ok]
    return out


def _aperture(bundle: Bundle, cal):
    ok = bundle.valid & ~bundle.contaminated
    ap_ok = aperture_mask(bundle.radii_px, bundle.min_aperture_px,
                          bundle.forced_ap)
    # calibrate products from before the aperture corrections carry a zero
    # point at the reference aperture only
    has_zp = np.isfinite(bundle.zp).any(axis=1)
    if (ap_ok & has_zp).any():
        ap_ok = ap_ok & has_zp
    return choose_aperture(bundle, cal, ok, ap_ok)    # (ap, chosen_by)


def _curve(bundle: Bundle):
    """(aperture, magnitude on the zero points' system, err_pho, the
    criterion that chose the aperture)."""
    m_inst, m_err = instrumental_target(bundle)
    cal = m_inst + bundle.zp                           # (n_ap, n_time)
    ap, chosen_by = _aperture(bundle, cal)
    mag = cal[ap].copy()
    mag[~bundle.valid] = np.nan
    zp_err = np.where(np.isfinite(bundle.zp_err[ap]), bundle.zp_err[ap], 0.0)
    err_pho = np.hypot(m_err[ap], zp_err)
    err_pho[~np.isfinite(mag)] = np.nan
    return ap, mag, err_pho, chosen_by


def solve(bundle: Bundle) -> Curve:
    ap, mag, err_pho, chosen_by = _curve(bundle)
    clean = bundle.valid & ~bundle.contaminated & np.isfinite(mag)
    mag = mag - (np.nanmedian(mag[clean]) if clean.any() else 0.0)
    with np.errstate(over="ignore"):
        flux_rel = 10 ** (-0.4 * mag)

    control = None
    cmag = control_on_zp(bundle, ap)
    if cmag is not None:
        control = make_control(cmag, np.isfinite(cmag),
                               {**bundle.control, "catalog_mag": float("nan")})

    nan = np.full(len(bundle.jd), np.nan)
    return Curve(
        mag=mag, err_pho=err_pho, err_abs=nan, flux_rel=flux_rel,
        best_ap=ap, method="selfcal/ubercal", calibrated=False,
        zp_used=bundle.zp[ap], zp_err_used=bundle.zp_err[ap],
        rescalable=True, control=control,
        extras={"aperture_scatter": chosen_by},
    )


def solve_anchored(bundle: Bundle) -> Curve:
    ap, mag, err_pho, chosen_by = _curve(bundle)
    n_time = len(bundle.jd)
    anchor = (np.full(n_time, np.nan) if bundle.zp_anchor is None
              else np.asarray(bundle.zp_anchor, dtype=float))
    anchor_err = (np.full(n_time, np.nan) if bundle.zp_anchor_err is None
                  else np.asarray(bundle.zp_anchor_err, dtype=float))
    err_abs = np.where(np.isfinite(mag), anchor_err, np.nan)

    clean = bundle.valid & ~bundle.contaminated & np.isfinite(mag)
    ref = float(np.nanmedian(mag[clean])) if clean.any() else 0.0
    with np.errstate(over="ignore"):
        flux_rel = 10 ** (-0.4 * (mag - ref))

    control = None
    cmag = control_on_zp(bundle, ap)
    if cmag is not None:
        control = make_control(cmag, np.isfinite(cmag), bundle.control)

    extras = {"aperture_scatter": chosen_by}
    levels, counts = np.unique(anchor[np.isfinite(anchor)], return_counts=True)
    if levels.size:                    # the level of the largest anchored piece
        k = int(np.argmax(counts))
        extras["zp_single"] = float(levels[k])
        extras["zp_single_err"] = float(anchor_err[anchor == levels[k]][0])
    if bundle.zp_catalog is not None:
        zp_cat = np.asarray(bundle.zp_catalog, dtype=float)[ap]
        check = zp_cat - bundle.zp[ap]
        sigma = zp_check_sigma(np.asarray(bundle.zp_catalog_err, dtype=float)[ap],
                               bundle.n_catalog, bundle.zp_err[ap])
        extras.update(zp_catalog=zp_cat, zp_check=check,
                      zp_disagree=zp_disagree(check, sigma))
    return Curve(
        mag=mag, err_pho=err_pho, err_abs=err_abs, flux_rel=flux_rel,
        best_ap=ap, method="selfcal_zp/ubercal", calibrated=True,
        zp_used=bundle.zp[ap], zp_err_used=bundle.zp_err[ap],
        rescalable=True, control=control, extras=extras,
    )
