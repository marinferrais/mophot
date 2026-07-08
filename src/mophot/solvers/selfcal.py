"""Method ``selfcal`` — self-calibration / ubercal (relative).

The calibrate step solved ``m_inst(star, frame) = M_star + ZP_frame`` (on
the fixed comp list, or on chained detections when the field drifts) and
persisted the additive per-frame terms as ``zp = -ZP_frame``, so the
target's relative curve is simply ``m_inst + zp``, internally consistent as
stars come and go. Solved at the representative aperture only — the
ubercal ties frames together at one aperture; a per-aperture solve would
just re-fit the aperture correction noise (as in phot_diff).
"""

from __future__ import annotations

import numpy as np

from .base import Bundle, Curve, aperture_mask, instrumental_target, \
    make_control


def solve(bundle: Bundle) -> Curve:
    ap_ok = aperture_mask(bundle.radii_px, bundle.min_aperture_px,
                          bundle.forced_ap)
    ap = bundle.ref_ap
    if not ap_ok[ap] and ap_ok.any():
        ap = int(np.where(ap_ok)[0][0])

    m_inst, m_err = instrumental_target(bundle)
    mag = m_inst[ap] + bundle.zp[ap]
    clean = bundle.valid & ~bundle.contaminated & np.isfinite(mag)
    mag = mag - (np.nanmedian(mag[clean]) if clean.any() else 0.0)
    mag[~bundle.valid] = np.nan

    err_pho = m_err[ap].copy()
    err_pho[~np.isfinite(mag)] = np.nan
    with np.errstate(over="ignore"):
        flux_rel = 10 ** (-0.4 * mag)

    control = None
    if bundle.control and "m_inst" in bundle.control:
        cmag = np.asarray(bundle.control["m_inst"], dtype=float) + bundle.zp[ap]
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
