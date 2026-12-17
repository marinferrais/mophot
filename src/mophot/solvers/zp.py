"""Methods ``zeropoint`` and ``broeg_zp`` — catalog-anchored curves.

``zeropoint`` (per-frame anchor): the target's instrumental magnitude plus
that frame's catalog zero point (fit in the calibrate step, tracked or
drifting) gives a calibrated apparent magnitude; the best aperture minimises
the scatter of the *calibrated* curve (``rank_apertures``).

``broeg_zp`` (single anchor): the *shape* comes from the comp-cleaned Broeg
differential curve; only its absolute level is set by the catalog —
``C = median(M_abs - D)`` over clean frames, where ``M_abs`` is the noisy
per-frame-ZP absolute magnitude. The per-frame ZP noise averages down over
the night, so ``C`` is well determined even where a single frame's ZP is not
(port of ``phot_diff.diffphot.calibrate_broeg_single_zp``).
"""

from __future__ import annotations

import numpy as np

from .base import Bundle, Curve, aperture_mask, choose_aperture, \
    control_on_zp, instrumental_target, make_control
from .broeg import solve as broeg_solve


def _apply_zp(bundle: Bundle, m_inst):
    """Calibrated magnitudes ``m_inst + zp (+ C * target colour)``, (n_ap, t)."""
    cal = m_inst + bundle.zp
    if np.isfinite(bundle.target_color):
        cal = cal + bundle.color_coeff[:, None] * bundle.target_color
    return cal


def _control_calibrated(bundle: Bundle, best):
    """Control star measured in the target's aperture and reduced with that
    aperture's per-frame zero point, like the target (its colour term is not
    re-applied — the calibrate step selects controls near the target's
    brightness, where the residual colour bias is small)."""
    cmag = control_on_zp(bundle, best)
    if cmag is None:
        return None
    return make_control(cmag, np.isfinite(cmag), bundle.control)


def solve_zeropoint(bundle: Bundle) -> Curve:
    m_inst, m_err = instrumental_target(bundle)
    cal = _apply_zp(bundle, m_inst)
    ok = bundle.valid & ~bundle.contaminated
    ap_ok = aperture_mask(bundle.radii_px, bundle.min_aperture_px,
                          bundle.forced_ap)
    best, chosen_by = choose_aperture(bundle, cal, ok, ap_ok)

    mag = cal[best].copy()
    mag[~bundle.valid] = np.nan
    err_pho = m_err[best].copy()
    err_pho[~np.isfinite(mag)] = np.nan
    err_abs = bundle.zp_err[best].copy()

    clean = ok & np.isfinite(mag)
    ref = np.nanmedian(mag[clean]) if clean.any() else 0.0
    with np.errstate(over="ignore"):
        flux_rel = 10 ** (-0.4 * (mag - ref))

    return Curve(
        mag=mag, err_pho=err_pho, err_abs=err_abs, flux_rel=flux_rel,
        best_ap=best, method="zeropoint", calibrated=True,
        zp_used=bundle.zp[best], zp_err_used=bundle.zp_err[best],
        rescalable=False,
        control=_control_calibrated(bundle, best),
        extras={"color_coeff": float(bundle.color_coeff[best]),
                "aperture_scatter": chosen_by},
    )


def solve_broeg_zp(bundle: Bundle, min_anchor=3) -> Curve:
    diff = broeg_solve(bundle)
    best = diff.best_ap
    m_inst, _ = instrumental_target(bundle)

    M_abs = m_inst[best] + bundle.zp[best]          # noisy absolute level
    D = diff.mag                                    # precise relative shape
    clean = (bundle.valid & ~bundle.contaminated
             & np.isfinite(M_abs) & np.isfinite(D))
    if int(clean.sum()) < min_anchor:
        # not enough catalog anchor: return the relative curve, flagged so
        diff.method = "broeg_zp/unanchored"
        return diff

    delta = (M_abs - D)[clean]
    C = float(np.median(delta))
    nmad = float(1.4826 * np.median(np.abs(delta - C)))
    sigma_C = float(np.hypot(
        nmad / np.sqrt(clean.sum()),
        np.nanmedian(bundle.zp_err[best][clean]) / np.sqrt(clean.sum())))

    mag = D + C
    err_abs = np.full_like(mag, sigma_C)
    err_abs[~np.isfinite(mag)] = np.nan

    # normalise the flux so the display lines up with mag = D + C
    fclean = clean & np.isfinite(diff.flux_rel)
    med = float(np.nanmedian(diff.flux_rel[fclean])) if fclean.any() else 1.0
    med = med if (np.isfinite(med) and med > 0) else 1.0

    offset_series = M_abs - D
    offset_series[~np.isfinite(mag)] = np.nan
    return Curve(
        mag=mag, err_pho=diff.err_pho, err_abs=err_abs,
        flux_rel=diff.flux_rel / med, best_ap=best,
        method="broeg_zp/stddiff", calibrated=True,
        zp_used=bundle.zp[best], zp_err_used=bundle.zp_err[best],
        rescalable=True,
        control=_control_calibrated(bundle, best),
        extras={**diff.extras, "zp_single": C, "zp_single_err": sigma_C,
                "zp_offset": offset_series},
    )
