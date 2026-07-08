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
last name component as the step column.
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("mophot")
logger.setLevel(logging.DEBUG)
# Keep stdlib quiet when the package is used as a library without setup().
logger.addHandler(logging.NullHandler())
logger.propagate = False

# Tag our own handlers so setup/teardown only ever touches these, never a
# handler a host application may have attached to the same logger.
_OWNED = "_mophot_owned"

_DATE_FMT = "%Y-%m-%d %H:%M:%S"


class _FileFormatter(logging.Formatter):
    """``time level step message`` — step is the child-logger suffix."""

    def __init__(self):
        super().__init__("%(asctime)s %(levelname)-7s %(step)-10s %(message)s",
                         datefmt=_DATE_FMT)

    def format(self, record):
        record.step = record.name.rsplit(".", 1)[-1]
        return super().format(record)


class _ConsoleFormatter(logging.Formatter):
    """Plain message on INFO/DEBUG; ``LEVEL: message`` for WARNING and above,
    so the terminal stays readable but problems still stand out."""

    def format(self, record):
        msg = record.getMessage()
        if record.levelno >= logging.WARNING:
            return f"{record.levelname}: {msg}"
        return msg


def setup(log_file: Path | None, verbosity: int = 0) -> list[logging.Handler]:
    """Attach the file handler (append) and the console handler.

    ``verbosity``: 0 -> warnings only on console, 1 (-v) -> INFO,
    2+ (-vv) -> DEBUG. Returns the attached handlers. A file-open failure is
    downgraded to a single stderr note — logging must never break science.
    """
    teardown()  # idempotent: drop any handler we owned from a prior run
    handlers: list[logging.Handler] = []

    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(_FileFormatter())
            setattr(fh, _OWNED, True)
            logger.addHandler(fh)
            handlers.append(fh)
        except OSError as exc:
            print(f"mophot: could not open log file ({exc}); file logging "
                  "disabled for this run.", file=sys.stderr)

    console_level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(console_level)
    ch.setFormatter(_ConsoleFormatter())
    setattr(ch, _OWNED, True)
    logger.addHandler(ch)
    handlers.append(ch)

    quiet_dependency_warnings()
    return handlers


def quiet_dependency_warnings() -> None:
    """Silence the non-actionable ``warnings.warn`` storms our dependencies
    emit on real data — chiefly astropy's per-frame WCS header "fixups"
    (``FITSFixedWarning``) when a telescope writes non-standard or deprecated
    keywords, plus FITS card-verification and erfa date noise.

    mophot's OWN warnings go through the logger (``logger.warning``), not
    ``warnings.warn``, so they are untouched and still always shown. Only the
    non-actionable fixup/date categories are filtered — ``AstropyUserWarning``
    (below-horizon, NaN-in-data, ...) is deliberately left visible. This is
    process-global and idempotent: the CLI calls it for the main process and
    every worker pool calls it from its initializer, so parallel steps
    (photometry, subtract) stay quiet too."""
    import warnings

    for module, name in (("astropy.wcs", "FITSFixedWarning"),
                         ("astropy.io.fits.verify", "VerifyWarning"),
                         ("erfa", "ErfaWarning")):
        try:
            category = getattr(__import__(module, fromlist=[name]), name)
        except Exception:
            continue
        warnings.filterwarnings("ignore", category=category)


def teardown(handlers: list[logging.Handler] | None = None) -> None:
    """Flush, close and detach the handlers we own (all of them if None).
    Safe to call when nothing was set up."""
    targets = handlers if handlers is not None else [
        h for h in list(logger.handlers) if getattr(h, _OWNED, False)
    ]
    for h in targets:
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        if h in logger.handlers:
            logger.removeHandler(h)


@contextmanager
def capture_warnings():
    """Collect WARNING+ messages emitted inside the block (for the manifest,
    so a step's warnings can be replayed in the end-of-run summary)."""
    captured: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    collector = _Collector(level=logging.WARNING)
    logger.addHandler(collector)
    try:
        yield captured
    finally:
        logger.removeHandler(collector)


def step_banner(step_name: str, version: str, cfg_hash: str) -> None:
    """Open a step section in the log: ``==== photometry | mophot 0.1.0 |
    config a1b2c3 ====`` (the closing headline is logged by the runner)."""
    logger.getChild(step_name).info(
        "==== %s | mophot %s | config %s ====", step_name, version, cfg_hash
    )
