"""Step 5 — lightcurve: combine target photometry x calibration.

Phase 1 stub: writes the ``lightcurve.ecsv`` product-of-record skeleton with
the §7 column contract. Phase 4 adds the science of DESIGN.md §4.5: method
assembly via the solver matrix, optimal aperture selection, the noise model
with empirical rescaling and red-noise beta, binning, the per-point flags
bitmask, and the ``.rst`` / ALCDEF / ``.npz`` exports.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from .base import Context

NAME = "lightcurve"
NEEDS = ("photometry", "calibrate")
PRODUCTS = ("lightcurve.ecsv",)
SECTIONS = ("lightcurve",)

log = logger.getChild(NAME)


def run(ctx: Context) -> dict:
    frames = ctx.store.read_table("frames.ecsv")
    n = len(frames)
    log.info("assembling %d-point skeleton (stub - no magnitudes yet)", n)

    nan = np.full(n, np.nan)
    lc = Table({
        "epoch_jd": nan.copy(),
        "mag": nan.copy(),
        "err_pho": nan.copy(),   # photometric error
        "err_abs": nan.copy(),   # calibration (ZP) error, kept separate (§13)
        "flux_rel": nan.copy(),
        "snr": nan.copy(),
        "zp": nan.copy(), "zp_err": nan.copy(),
        "airmass": nan.copy(), "fwhm": nan.copy(),
        "flags": [""] * n,
        "aperture_fwhm": nan.copy(), "aperture_px": nan.copy(),
    })
    lc.meta.update({
        "target": ctx.config.target.id,
        "observatory": ctx.config.target.observatory,
        "method": ctx.config.calibrate.method,
    })
    ctx.store.write_table(
        lc, "lightcurve.ecsv",
        step=NAME, config_hash=config_hash(ctx.config, SECTIONS),
        inputs=["phot/target.ecsv", "calib/zeropoints.ecsv", "calib/comps.ecsv"],
    )
    return {"n_points": n, "n_flagged": 0}
