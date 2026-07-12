"""Deliverable file naming: ``<id>_<IAU code>_<night date>_<filter>.<suffix>``.

The *products of record* keep their stable machine names
(``lightcurves/<slug>.ecsv`` etc.) — they are the files-as-API the steps and
the staleness machinery depend on, computable from the config alone. The
*terminal deliverables* a human takes away (the ``.rst``/ALCDEF/``.npz``
exports, the diagnostics figure, the movie) carry the informative night stem
built here from runtime facts (observatory code, first-frame JD, filter).

Pure helpers: no file access beyond the tables handed in.
"""

from __future__ import annotations

import re

import numpy as np
from astropy.time import Time


def night_date(jd_first: float) -> str:
    """``YYYY-MM-DD`` of the *night* an observation belongs to.

    The civil date of ``jd - 12h``: anything between one UT noon and the
    next carries the date of the evening in between, so frames taken after
    midnight UT still get the night's starting date. Exact for observatory
    longitudes west of ~+90 deg E (the Americas, Europe, Africa — both
    TRAPPISTs); a far-eastern site whose night starts before local noon UT
    would need a longitude-aware boundary.
    """
    return Time(float(jd_first) - 0.5, format="jd").strftime("%Y-%m-%d")


def _clean(text, fallback: str) -> str:
    out = re.sub(r"[^A-Za-z0-9+\-]", "", str(text or ""))
    return out or fallback


def night_stem(slug: str, observatory: str, jd_first: float,
               filter_name: str) -> str:
    """``<id>_<IAU code>_<YYYY-MM-DD>_<filter>`` for terminal deliverables."""
    return "_".join([str(slug), _clean(observatory, "obs"),
                     night_date(jd_first), _clean(filter_name, "x")])


def stem_for(slug: str, manifest: dict, frames) -> str:
    """The night stem from the step products at hand: the manifest's
    observatory code and the first usable frame's JD and filter."""
    good = ~np.asarray(frames["rejected"]) if "rejected" in frames.colnames \
        else np.ones(len(frames), dtype=bool)
    jds = np.asarray(frames["jd_mid"], dtype=float)[good]
    filt = str(np.asarray(frames["filter"])[good][0]) if good.any() else ""
    jd_first = float(np.nanmin(jds)) if len(jds) else 0.0
    return night_stem(slug, manifest.get("observatory", ""), jd_first, filt)
