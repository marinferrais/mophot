"""Pipeline steps, in run order (DESIGN.md §4).

``STEPS`` is the ordered registry the runner and the CLI iterate over; each
step module contributes NAME/NEEDS/PRODUCTS/SECTIONS constants and a
``run(ctx)`` function, assembled here into ``Step`` records.
"""

from __future__ import annotations

from .base import Context, Step, StepError, execute, run_pipeline
from . import calibrate, ingest, lightcurve, photometry, report, subtract, track

STEPS: dict[str, Step] = {
    module.NAME: Step(
        name=module.NAME,
        needs=tuple(module.NEEDS),
        # per-target steps declare PRODUCTS as a callable(config)
        products=(module.PRODUCTS if callable(module.PRODUCTS)
                  else tuple(module.PRODUCTS)),
        sections=tuple(module.SECTIONS),
        run=module.run,
    )
    for module in (ingest, track, subtract, photometry, calibrate,
                   lightcurve, report)
}

__all__ = ["Context", "STEPS", "Step", "StepError", "execute", "run_pipeline"]
