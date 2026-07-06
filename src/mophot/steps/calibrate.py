"""Step 4 — calibrate: comparison ensemble, catalogs, zero points.

Cheaply re-runnable: it only reads tables from step 3, never pixels. Phase 1
stub: writes the ``calib/*`` table skeletons for the configured method and
appends the ZP columns to the frames table. Phases 2 and 4 add the science
of DESIGN.md §4.4: ensemble building, catalog cross-match with hierarchy and
band transforms, per-frame / single / ubercal zero points, variable-comp
rejection and control-star selection.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from .base import Context

NAME = "calibrate"
NEEDS = ("photometry",)
PRODUCTS = ("calib/zeropoints.ecsv", "calib/comps.ecsv", "calib/catalog.ecsv")
SECTIONS = ("calibrate",)

log = logger.getChild(NAME)


def run(ctx: Context) -> dict:
    frames = ctx.store.read_table("frames.ecsv")
    n = len(frames)
    method = ctx.config.calibrate.method
    log.info("method: %s (stub - no calibration solved yet)", method)

    cfg_hash = config_hash(ctx.config, SECTIONS)
    nan = np.full(n, np.nan)
    zeropoints = Table({
        "file": frames["file"],
        "zp": nan.copy(), "zp_err": nan.copy(),
        "n_used": np.zeros(n, dtype=int),
        "method": [method] * n,
    })
    ctx.store.write_table(
        zeropoints, "calib/zeropoints.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["phot/target.ecsv", "phot/sources.npz"],
    )

    # §7 contracts, zero rows until Phases 2/4 populate them
    comps = Table(
        names=("comp_id", "ra", "dec", "cat_mag", "cat_mag_err", "cat_color",
               "variability_index", "weight", "kept", "drop_reason", "near_target"),
        dtype=(int, float, float, float, float, float,
               float, float, bool, "U32", bool),
    )
    ctx.store.write_table(
        comps, "calib/comps.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["phot/sources.npz"],
    )
    catalog = Table(
        names=("ra", "dec", "mag", "mag_err", "color"),
        dtype=(float, float, float, float, float),
    )
    ctx.store.write_table(
        catalog, "calib/catalog.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=[],
    )

    frames["zp"] = nan.copy()
    frames["zp_err"] = nan.copy()
    frames["n_zp_stars"] = np.zeros(n, dtype=int)
    ctx.store.write_table(
        frames, "frames.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["frames.ecsv", "calib/zeropoints.ecsv"],
    )
    return {"n_frames": n, "method": method, "n_comps": 0}
