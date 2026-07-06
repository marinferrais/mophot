"""Step 2 — track: the target's per-frame position and trail.

Phase 1 stub: resolves which position provider the config implies, writes
the ``track.ecsv`` skeleton and appends the track columns to the frames
table. Phase 2 ports the Horizons machinery (with the on-disk cache);
Phase 3 adds the science of DESIGN.md §4.2: RA/Dec -> pixel via each
frame's WCS, sky motion rates, trail vectors, predicted V, phase angle,
ranges, optional bounded centroid refinement.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from .base import Context

NAME = "track"
NEEDS = ("ingest",)
PRODUCTS = ("track.ecsv",)
SECTIONS = ("target", "track")

log = logger.getChild(NAME)


def run(ctx: Context) -> dict:
    frames = ctx.store.read_table("frames.ecsv")
    n = len(frames)
    provider = "file" if ctx.config.target.positions else "horizons"
    log.info("position provider: %s (stub - no positions computed yet)", provider)

    nan = np.full(n, np.nan)
    track = Table({
        "file": frames["file"],
        # §4.2 placeholders — populated in Phases 2-3
        "ra": nan.copy(), "dec": nan.copy(),
        "x": nan.copy(), "y": nan.copy(),
        "trail_px": nan.copy(),
        "predicted_v": nan.copy(),
    })
    cfg_hash = config_hash(ctx.config, SECTIONS)
    ctx.store.write_table(
        track, "track.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["frames.ecsv"],
    )

    # frames.ecsv grows per step (§7): track contributes the pixel track
    frames["target_x"] = nan.copy()
    frames["target_y"] = nan.copy()
    frames["trail_px"] = nan.copy()
    ctx.store.write_table(
        frames, "frames.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["frames.ecsv", "track.ecsv"],
    )
    return {"n_frames": n, "provider": provider}
