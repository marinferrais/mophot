"""Step 3 — photometry: detect + measure everything, once.

The only expensive step (parallel over frames from Phase 3 on). Phase 1
stub: writes the ``phot/target.ecsv`` skeleton with the configured aperture
ladder geometry and an empty ``phot/sources.npz``, and appends the detection
count to the frames table. Phase 3 adds the science of DESIGN.md §4.3:
source detection, the full multi-aperture ladder with masked-annulus sky,
forced circle/capsule target photometry, contamination and ``near_target``
labelling.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from .base import Context

NAME = "photometry"
NEEDS = ("ingest", "track")
PRODUCTS = ("phot/target.ecsv", "phot/sources.npz")
SECTIONS = ("photometry",)

log = logger.getChild(NAME)


def aperture_ladder(ctx: Context) -> tuple[str, np.ndarray]:
    """The configured ladder: ('fixed', radii_px) or ('relative', radii_fwhm)."""
    phot = ctx.config.photometry
    if phot.fixed_aperture_px:
        return "fixed", np.asarray(phot.fixed_aperture_px, dtype=float)
    rr = phot.relative_radii
    return "relative", np.linspace(rr.start, rr.stop, rr.n)


def run(ctx: Context) -> dict:
    frames = ctx.store.read_table("frames.ecsv")
    n = len(frames)
    kind, radii = aperture_ladder(ctx)
    log.info("aperture ladder: %d %s radii (stub - no pixels measured yet)",
             len(radii), kind)

    nan = np.full(n, np.nan)
    target = Table({
        "file": frames["file"],
        "sky": nan.copy(),
        "aperture_kind": ["circle"] * n,
        "valid": np.zeros(n, dtype=bool),
        "contaminated": np.zeros(n, dtype=bool),
        "x_used": nan.copy(), "y_used": nan.copy(),
        "refined": np.zeros(n, dtype=bool),
    })
    # one column block per aperture (§7) — NaN until Phase 3 measures
    for a in range(len(radii)):
        target[f"flux_{a}"] = nan.copy()
        target[f"flux_err_{a}"] = nan.copy()
    target.meta["aperture_ladder"] = {"kind": kind, "radii": radii.tolist()}

    cfg_hash = config_hash(ctx.config, SECTIONS)
    ctx.store.write_table(
        target, "phot/target.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["frames.ecsv", "track.ecsv"],
    )

    # per-frame detection lists (ragged) live in one compressed store (§7)
    per_frame = {
        f"frame_{i:05d}": np.empty((0, 4))  # x, y, flux, sky — Phase 3
        for i in range(n)
    }
    np.savez_compressed(
        ctx.store.prepare("phot/sources.npz"),
        files=np.asarray(frames["file"], dtype=str),
        **per_frame,
    )

    frames["n_detected"] = np.zeros(n, dtype=int)
    ctx.store.write_table(
        frames, "frames.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["frames.ecsv"],
    )
    return {"n_frames": n, "n_apertures": len(radii), "aperture_kind": kind}
