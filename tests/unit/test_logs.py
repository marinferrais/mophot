"""Logging + dependency-warning quieting (DESIGN.md §9)."""

from __future__ import annotations

import logging
import warnings

from mophot.logs import logger, quiet_dependency_warnings, setup, teardown


def test_quiet_filters_fitsfixed_but_keeps_real_warnings():
    from astropy.utils.exceptions import AstropyUserWarning
    from astropy.wcs import FITSFixedWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet_dependency_warnings()            # installs the ignore filters
        warnings.warn("datfix header change", FITSFixedWarning)
        warnings.warn("target below the horizon", AstropyUserWarning)
        warnings.warn("something else entirely", UserWarning)

    messages = [str(w.message) for w in caught]
    assert "datfix header change" not in messages          # dependency noise gone
    assert "target below the horizon" in messages          # actionable, kept
    assert "something else entirely" in messages           # unrelated, kept


def test_setup_quiets_dependencies_and_keeps_own_warnings(capsys):
    from astropy.wcs import FITSFixedWarning

    handlers = setup(log_file=None, verbosity=0)
    try:
        warnings.warn("obsfix header change", FITSFixedWarning)  # astropy noise
        logger.getChild("ingest").warning("real pipeline warning")  # our own
    finally:
        teardown(handlers)

    err = capsys.readouterr().err
    assert "obsfix header change" not in err
    assert "WARNING: real pipeline warning" in err          # still always shown


def test_mophot_own_logger_is_untouched():
    # quieting dependencies must not raise the mophot logger's threshold or
    # detach anything: it operates only on the warnings module
    before = logger.level
    quiet_dependency_warnings()
    assert logger.level == before
    assert logging.getLogger("mophot") is logger
