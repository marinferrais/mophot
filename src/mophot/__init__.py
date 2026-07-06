"""mophot — moving-object photometry pipeline.

Step-based, resumable and fully logged (see DESIGN.md): each step reads and
writes files in a work directory, so a run can go end-to-end, one step at a
time, or restart from any step — and everything is recorded in a human log
and a machine-readable manifest.

The public API is imported lazily so ``import mophot`` stays cheap.
"""

from __future__ import annotations

import importlib

__version__ = "0.1.0"

# name -> module holding it; resolved on first attribute access
_LAZY = {
    "Config": ".config",
    "Store": ".store",
    "Context": ".steps.base",
    "StepError": ".steps.base",
    "run_pipeline": ".steps.base",
}


def __getattr__(name: str):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
