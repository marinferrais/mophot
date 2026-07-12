"""Deliverable naming: <id>_<IAU code>_<night date>_<filter> (mophot.naming)."""

from __future__ import annotations

import numpy as np
from astropy.table import Table
from astropy.time import Time

from mophot.naming import night_date, night_stem, stem_for


def _jd(isot):
    return float(Time(isot, format="isot", scale="utc").jd)


def test_night_date_is_the_nights_start():
    # evening start (before midnight UT): the same date
    assert night_date(_jd("2026-07-09T23:30:00")) == "2026-07-09"
    # after-midnight UT start (a TRAPPIST-South night): still the 9th
    assert night_date(_jd("2026-07-10T01:00:00")) == "2026-07-09"
    assert night_date(_jd("2026-07-10T09:15:00")) == "2026-07-09"
    # the boundary is UT noon: an afternoon frame opens a new night
    assert night_date(_jd("2026-07-10T13:00:00")) == "2026-07-10"


def test_night_stem_format_and_sanitising():
    jd = _jd("2026-07-10T05:00:00")
    assert night_stem("15624", "I40", jd, "R") == "15624_I40_2026-07-09_R"
    # odd filter names are cleaned, empties get placeholders
    assert night_stem("x", "Z53", jd, "R'c ") == "x_Z53_2026-07-09_Rc"
    assert night_stem("x", "", jd, "") == "x_obs_2026-07-09_x"


def test_stem_for_uses_first_usable_frame():
    frames = Table({
        "jd_mid": [_jd("2026-07-09T22:00:00"), _jd("2026-07-10T02:00:00"),
                   _jd("2026-07-10T04:00:00")],
        "filter": ["Exo", "Exo", "Exo"],
        "rejected": [True, False, False],     # the earliest frame is rejected
    })
    stem = stem_for("lamberton", {"observatory": "I40"}, frames)
    # first USABLE frame is after midnight; the night date is still the 9th
    assert stem == "lamberton_I40_2026-07-09_Exo"
    assert np.isfinite(_jd("2026-07-10T02:00:00"))
