"""Step 1 — ingest: discover frames, header QC, the frames table.

Phase 1 stub: discovers and orders the files and writes the ``frames.ecsv``
skeleton so the downstream wiring is real. Phase 3 adds the science of
DESIGN.md §4.1: header time/filter/airmass parsing, observatory resolution
via the registry, WCS validity, background/FWHM/ellipticity metrics,
saturation, hard rejects and the continuous quality weight.
"""

from __future__ import annotations

import glob

import numpy as np
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from .base import Context, StepError

NAME = "ingest"
NEEDS: tuple[str, ...] = ()
PRODUCTS = ("frames.ecsv",)
SECTIONS = ("paths", "target", "ingest")

log = logger.getChild(NAME)


def run(ctx: Context) -> dict:
    pattern = ctx.config.frames_pattern
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise StepError(f"no files match {pattern}")
    log.info("%d frames match %s", len(files), pattern)

    n = len(files)
    frames = Table({
        "file": files,
        # QC placeholders — populated in Phase 3 (§4.1)
        "wcs_ok": np.ones(n, dtype=bool),
        "quality_weight": np.ones(n),
        "rejected": np.zeros(n, dtype=bool),
        "reject_reason": [""] * n,
    })
    ctx.store.write_table(
        frames, "frames.ecsv",
        step=NAME, config_hash=config_hash(ctx.config, SECTIONS),
        inputs=[pattern],
    )
    return {"n_frames": n, "n_rejected": 0}
