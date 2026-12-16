"""Method ``selfcal`` — self-calibration / ubercal (relative).

The calibrate step solved ``m_inst(star, frame) = M_star + ZP_frame`` (on
the fixed comp list, or on chained detections when the field drifts) at the
reference aperture, and gave every other aperture the frame's aperture
correction measured on the same stars: ``zp[a] = corr[a] - ZP_frame``. The
target's relative curve in aperture ``a`` is simply ``m_inst[a] + zp[a]``,
internally consistent as stars come and go. Like ``zeropoint``, the
reported aperture is the one with the lowest point-to-point scatter (or the
pinned one in comet mode); the aperture correction's error adds to the
point's photometric error.
"""

from __future__ import annotations

import numpy as np

from .base import Bundle, Curve, aperture_mask, best_by_scatter, control_on_zp, \
    instrumental_target, make_control


def solve(bundle: Bundle) -> Curve:
    m_inst, m_err = instrumental_target(bundle)
    cal = m_inst + bundle.zp                           # (n_ap, n_time)
    ok = bundle.valid & ~bundle.contaminated
    ap_ok = aperture_mask(bundle.radii_px, bundle.min_aperture_px,
                          bundle.forced_ap)
    # calibrate products from before the aperture corrections carry a zero
    # point at the reference aperture only
    has_zp = np.isfinite(bundle.zp).any(axis=1)
    if (ap_ok & has_zp).any():
        ap_ok = ap_ok & has_zp
    ap = best_by_scatter(cal, ok, ap_ok)

    mag = cal[ap].copy()
    clean = ok & np.isfinite(mag)
    mag = mag - (np.nanmedian(mag[clean]) if clean.any() else 0.0)
    mag[~bundle.valid] = np.nan

    zp_err = np.where(np.isfinite(bundle.zp_err[ap]), bundle.zp_err[ap], 0.0)
    err_pho = np.hypot(m_err[ap], zp_err)
    err_pho[~np.isfinite(mag)] = np.nan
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
        extras={},
    )
