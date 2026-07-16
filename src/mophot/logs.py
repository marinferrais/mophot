"""Logging: the human twin of the manifest (DESIGN.md §9).

One hierarchical logger tree (``mophot``, ``mophot.ingest``, ...), set up
once per invocation by the CLI — never by library code:

* file handler (unless ``--no-log``): ``work/mophot.log``, append mode,
  ``time level step message``, so the log reads as a lab notebook of the run;
* console handler on ``stderr``: warnings always shown, INFO with ``-v``,
  DEBUG with ``-vv``;
* setup is idempotent and teardown closes handlers, so repeated runs in one
  process neither duplicate lines nor leave the file locked (matters on
  Windows, where an open handle blocks deletion/rename).

Steps log through ``logger.getChild(step_name)``; the file format shows the
last name component as the step column. The handler/teardown/capture
mechanics live in :mod:`photsuite_core.logs`; this module keeps mophot's
policy: one append-mode run log, plain stderr console, warnings-only default.
"""

from __future__ import annotations

import logging
from pathlib import Path

from photsuite_core import logs as _core
from photsuite_core.logs import quiet_dependency_warnings  # noqa: F401  (re-exported API)
from photsuite_core.logs import capture_warnings as _capture_warnings

logger = _core.init_package_logger("mophot")


def setup(log_file: Path | None, verbosity: int = 0) -> list[logging.Handler]:
    """Attach the file handler (append) and the console handler.

    ``verbosity``: 0 -> warnings only on console, 1 (-v) -> INFO,
    2+ (-vv) -> DEBUG. Returns the attached handlers. A file-open failure is
    downgraded to a single stderr note — logging must never break science.
    """
    teardown()  # idempotent: drop any handler we owned from a prior run
    handlers: list[logging.Handler] = []

    if log_file is not None:
        fh = _core.attach_file_handler(logger, log_file, step_width=10)
        if fh is not None:
            handlers.append(fh)

    handlers.append(_core.attach_console_handler(logger, verbosity))
    quiet_dependency_warnings()
    return handlers


def teardown(handlers: list[logging.Handler] | None = None) -> None:
    """Flush, close and detach the handlers we own (all of them if None).
    Safe to call when nothing was set up."""
    _core.teardown(logger, handlers)


def capture_warnings():
    """Collect WARNING+ messages emitted inside the block (for the manifest,
    so a step's warnings can be replayed in the end-of-run summary)."""
    return _capture_warnings(logger)


def step_banner(step_name: str, version: str, cfg_hash: str) -> None:
    """Open a step section in the log: ``==== photometry | mophot 0.1.0 |
    config a1b2c3 ====`` (the closing headline is logged by the runner)."""
    logger.getChild(step_name).info(
        "==== %s | mophot %s | config %s ====", step_name, version, cfg_hash
    )
