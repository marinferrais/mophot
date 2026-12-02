"""Photometric reference catalogs for per-frame zero-point calibration.

Port of ``phot_diff.catalog``. A configurable hierarchy (Gaia
DR3 synthetic photometry -> ATLAS RefCat2 -> APASS9 -> ...) is queried via
Vizier; the first catalog that yields enough usable stars in the requested
band wins. Gaia DR3 synthetic photometry (Montegriffo et al. 2023, Vizier
I/360/syntphot) gives Johnson-Cousins *and* SDSS bands directly (all-sky,
G<~17.6), so for most filters no band transformation is needed; when no
Vizier server answers it is read from the Gaia archives over TAP (ESA, then
AIP; :mod:`mophot.tap`). Gaia DR4's synthetic photometry (``gaia4_synth``,
opt-in) is served by the ESA archive only. Sloan
catalogs are transformed to Cousins with the Lupton (2005) relations when a
direct band is unavailable, and Pan-STARRS1 with the Tonry et al. (2012)
relations (the transform PhotometryPipeline uses). Optional ``solar``-colour
selection keeps only stars near the Sun's colour (asteroids reflect
sunlight), matching PP and shrinking the band-transform / target-colour
systematic.

Differences from phot_diff: the FITS-filter -> band mapping lives on the
observatory registry (``Registry.band_for_filter``), and on-disk caching of
query results is the calibrate step's job — this module
stays a pure provider library (network only, no local files). Vizier server
selection and mirror fallback live in :mod:`mophot.vizier`; an unreachable
network raises :class:`~mophot.vizier.VizierUnreachable` instead of looking
like an empty catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from astropy import units as u
from astropy.table import Table, vstack

from .. import tap, vizier
from ..logs import logger
from ..vizier import VizierUnreachable

log = logger.getChild("catalogs")


# --- Sloan -> Cousins transforms (Lupton 2005) -------------------------------
def _lupton(table, band):
    """Cousins R/I or Johnson V/B from SDSS g,r,i (Lupton 2005). Returns
    ``(mag, extra_sigma)`` or None if the needed Sloan bands are absent."""
    def col(b):
        return np.asarray(table[b], dtype=float)
    try:
        if band == "R":
            return col("r") - 0.1837 * (col("g") - col("r")) - 0.0971, 0.0106
        if band == "V":
            return col("g") - 0.5784 * (col("g") - col("r")) - 0.0038, 0.0054
        if band == "I":
            return col("i") - 0.3780 * (col("i") - col("z")) - 0.3974, 0.0063
        if band == "B":
            return col("g") + 0.3130 * (col("g") - col("r")) + 0.2271, 0.0107
    except (KeyError, TypeError):
        return None
    return None


# --- per-catalog band extraction --------------------------------------------
def _gaia_synth_band(t, band):
    """Direct Johnson-Cousins (U,B,V,R,I) or SDSS (g,r,i,z,y) mag + error.

    The catalog has no magnitude-error column; we derive it from the synthetic
    flux: sigma_mag = 1.0857 * e_F / F.

    ``*Flag`` (Gaia ``*_flag``) is **1** when the star's G magnitude and BP-RP
    colour lie in the range where the standardisation was validated, **0**
    when the magnitude extrapolates it (Gaia Collaboration, Montegriffo et al.
    2023, Sect. 6.2; 206 of the 219 million R magnitudes are validated). Only
    validated magnitudes are kept. (Up to 2026-12 this test was inverted and
    kept only the ~6% extrapolated stars, which made Gaia-synth look sparse.)
    """
    jc = {"U": "U", "B": "B", "V": "V", "R": "R", "I": "I"}
    sdss = {"g": "g", "r": "r", "i": "i", "z": "z", "y": "y"}
    if band in jc:
        m, fx = f"{jc[band]}mag", f"F{jc[band]}"
    elif band in sdss:
        m, fx = f"{sdss[band]}mag", f"F{sdss[band]}"
    else:
        return None
    if m not in t.colnames or fx not in t.colnames:
        return None
    mag = np.asarray(t[m], dtype=float)
    flux = np.asarray(t[fx], dtype=float)
    eflux = np.asarray(t[f"e_{fx}"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = 1.0857 * eflux / flux
    flagcol = f"{m[0]}Flag"        # 'RFlag' for Rmag, 'rFlag' for rmag
    if flagcol in t.colnames:
        col = t[flagcol]
        col = col.filled(0) if hasattr(col, "filled") else col   # no flag: not validated
        validated = np.asarray(col, dtype=float) == 1
    else:
        validated = np.ones(len(mag), dtype=bool)
    err[(~np.isfinite(mag)) | (~np.isfinite(err)) | ~validated] = np.nan
    return mag, err


# --- PS1 -> BVRI / SDSS transforms (Tonry et al. 2012) -----------------------
def _tonry(table, band):
    """Pan-STARRS1 grizy -> Johnson-Cousins BVRI (Vega) or SDSS griz (AB),
    Tonry et al. 2012 (ApJ 750, 99), Table 6 — the exact transform
    PhotometryPipeline uses for Pan-STARRS (``x = (g-r)_PS1``). The BVRI block is
    in the **Vega** system (so V is built from g, not r), matching PP; the griz
    block is the small PS1->SDSS (AB) tweak. Returns ``(mag, extra_sigma)`` or
    None if the needed PS1 bands are absent."""
    def col(b):
        return np.asarray(table[b], dtype=float)
    try:
        g, r = col("g"), col("r")
    except (KeyError, TypeError):
        return None
    x = g - r
    if band == "B":
        return g + 0.212 + 0.556 * x + 0.034 * x ** 2, 0.032
    if band == "V":
        return g + 0.005 - 0.536 * x + 0.011 * x ** 2, 0.012
    if band == "R":
        return r - 0.137 - 0.108 * x - 0.029 * x ** 2, 0.015
    if band in ("I", "i", "z"):
        try:
            other = col(band if band != "I" else "i")
        except (KeyError, TypeError):
            return None
        if band == "I":
            return other - 0.366 - 0.136 * x - 0.018 * x ** 2, 0.017
        if band == "i":
            return other - 0.005 + 0.011 * x + 0.010 * x ** 2, 0.004
        return other + 0.013 - 0.039 * x - 0.012 * x ** 2, 0.010  # z
    if band == "g":
        return g + 0.013 + 0.145 * x + 0.019 * x ** 2, 0.008
    if band == "r":
        return r - 0.001 + 0.004 * x + 0.007 * x ** 2, 0.004
    return None


def _ps1_tonry_band(colmap):
    """PS1 band extractor via the **Tonry (2012)** transforms (PP's recipe)
    rather than Lupton. ``colmap`` maps the PS1 Sloan bands g,r,i,z to their
    (mag_col, err_col); BVRI come out Vega, griz get the small PS1->SDSS tweak."""
    # PS1 band whose photon error dominates each transformed band
    base_band = {"B": "g", "V": "g", "R": "r", "I": "i",
                 "g": "g", "r": "r", "i": "i", "z": "z"}

    def extract(t, band):
        sloan, errs = {}, {}
        for b, (mcol, ecol) in colmap.items():
            if b in ("g", "r", "i", "z") and mcol in t.colnames:
                sloan[b] = np.asarray(t[mcol], dtype=float)
                errs[b] = (np.asarray(t[ecol], dtype=float)
                           if ecol and ecol in t.colnames
                           else np.full_like(sloan[b], 0.02))
        if {"g", "r"} <= set(sloan):
            res = _tonry(Table(sloan), band)
            if res is not None:
                mag, extra = res
                e_base = errs.get(base_band.get(band, "r"),
                                  np.full_like(mag, 0.03))
                return mag, np.hypot(e_base, extra)
        return None
    return extract


def _solar_mask(spec, t, sol_gr=0.44, sol_ri=0.11, solcol=0.2):
    """Boolean mask of ~solar-colour stars (PhotometryPipeline's recipe): keep
    sources with ``(g-r)`` and ``(r-i)`` within +/- ``solcol`` of the solar values
    (0.44, 0.11). Asteroids reflect sunlight, so calibrating on solar-colour stars
    makes the band-transform residual *and* the unknown target colour negligible.
    Colours come from the catalog's own band extractor (so PS1 uses its Tonry
    SDSS griz, like PP). Returns all-True if g,r are unavailable."""
    g = spec.extract(t, "g")
    r = spec.extract(t, "r")
    if g is None or r is None:
        return np.ones(len(t), dtype=bool)
    mask = np.abs((g[0] - r[0]) - sol_gr) <= solcol
    i = spec.extract(t, "i")
    if i is not None:
        mask &= np.abs((r[0] - i[0]) - sol_ri) <= solcol
    return mask


def _sloan_catalog_band(colmap):
    """Build an extractor for a Sloan-style catalog (RefCat2/APASS/PS1/SDSS).

    ``colmap`` maps canonical band -> (mag_col, err_col). Bands not present are
    synthesised from g,r,i,z via Lupton (2005)."""
    def extract(t, band):
        if band in colmap:
            mcol, ecol = colmap[band]
            if mcol in t.colnames:
                mag = np.asarray(t[mcol], dtype=float)
                err = (np.asarray(t[ecol], dtype=float) if ecol and ecol in t.colnames
                       else np.full_like(mag, 0.02))
                return mag, err
        # transform from Sloan if we have g & r (& i,z)
        sloan = {}
        for b, (mcol, ecol) in colmap.items():
            if b in ("g", "r", "i", "z") and mcol in t.colnames:
                sloan[b] = np.asarray(t[mcol], dtype=float)
        if {"g", "r"} <= set(sloan):
            res = _lupton(Table(sloan), band)
            if res is not None:
                mag, extra = res
                # propagate ~0.03 mag Sloan error + transform scatter
                err = np.hypot(0.03, extra) * np.ones_like(mag)
                return mag, err
        return None
    return extract


@dataclass
class CatalogSpec:
    name: str
    vizier_id: str             # "" when the catalog is not on Vizier
    ra_col: str
    de_col: str
    extract: Callable          # (table, band) -> (mag, err) or None
    columns: list              # Vizier columns to request
    dec_range: tuple = (-90.0, 90.0)
    quality: Callable = None   # (table) -> bool mask of clean rows, or None
    native_bands: tuple = ()   # bands provided DIRECTLY (no colour transform)
    # TAP services (base URLs, in order) holding the catalog, tried when
    # Vizier is unreachable or does not carry it, and the query builder
    # (center, radius_deg, row_limit) -> ADQL whose rows, renamed through
    # ``tap_columns`` (archive name -> Vizier name), match ``columns``
    tap_services: tuple = ()
    tap_query: Callable = None
    tap_columns: dict = None


# Gaia synthetic photometry (GSPC) in the Gaia archives: archive column stem
# per Vizier I/360 band name. Positions come from gaia_source (join on
# source_id): J2016.0 for DR3, J2017.5 for DR4 - no proper-motion propagation,
# like Vizier's RA_ICRS/DE_ICRS.
_GSPC_BANDS = {"B": "b_jkc", "V": "v_jkc", "R": "r_jkc", "I": "i_jkc",
               "g": "g_sdss", "r": "r_sdss", "i": "i_sdss", "z": "z_sdss"}
_GSPC_COLUMNS = {"ra": "RA_ICRS", "dec": "DE_ICRS"}
for _b, _stem in _GSPC_BANDS.items():
    _GSPC_COLUMNS.update({f"{_stem}_mag": f"{_b}mag", f"{_stem}_flux": f"F{_b}",
                          f"{_stem}_flux_error": f"e_F{_b}",
                          f"{_stem}_flag": f"{_b}Flag"})
_GAIA_SYNTH_COLUMNS = list(_GSPC_COLUMNS.values())


def _gspc_query(release):
    """ADQL builder for a cone of ``<release>.synthetic_photometry_gspc``
    (``gaiadr3``, ``gaiadr4``), nearest rows first (so a row limit trims the
    cone symmetrically, like Vizier's ``+_r``)."""
    cols = ", ".join(["g.ra", "g.dec"] + [f"s.{c}" for c in _GSPC_COLUMNS
                                          if c not in ("ra", "dec")])

    def build(center, radius_deg, row_limit):
        ra, dec = float(center.ra.deg), float(center.dec.deg)
        top = f"TOP {int(row_limit)} " if row_limit and row_limit > 0 else ""
        here = f"POINT('ICRS', {ra:.7f}, {dec:.7f})"
        return (f"SELECT {top}{cols}, "
                f"DISTANCE(POINT('ICRS', g.ra, g.dec), {here}) AS dist "
                f"FROM {release}.synthetic_photometry_gspc AS s "
                f"JOIN {release}.gaia_source AS g ON g.source_id = s.source_id "
                f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
                f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {float(radius_deg):.7f})) "
                f"ORDER BY dist")
    return build


CATALOGS = {
    "gaia_synth": CatalogSpec(
        name="GaiaDR3-synth", vizier_id="I/360/syntphot",
        ra_col="RA_ICRS", de_col="DE_ICRS", extract=_gaia_synth_band,
        columns=_GAIA_SYNTH_COLUMNS,
        # synthetic photometry: every supported band is a direct measurement
        native_bands=("B", "V", "R", "I", "g", "r", "i", "z"),
        # the same table in the Gaia archives, when no Vizier server answers
        tap_services=(tap.ESA, tap.AIP), tap_query=_gspc_query("gaiadr3"),
        tap_columns=_GSPC_COLUMNS,
    ),
    # Gaia DR4 GSPC (2026-12-02; 566 million stars vs 219 million in DR3):
    # opt-in (catalog = "gaiadr4-synth"), served by the ESA archive only.
    # DR4 known issue: its Johnson B is incomplete (colour range cut at
    # BP-RP >= 0.5 instead of -0.5); R, V, I and SDSS are unaffected.
    "gaia4_synth": CatalogSpec(
        name="GaiaDR4-synth", vizier_id="",
        ra_col="RA_ICRS", de_col="DE_ICRS", extract=_gaia_synth_band,
        columns=_GAIA_SYNTH_COLUMNS,
        native_bands=("B", "V", "R", "I", "g", "r", "i", "z"),
        tap_services=(tap.ESA,), tap_query=_gspc_query("gaiadr4"),
        tap_columns=_GSPC_COLUMNS,
    ),
    "refcat2": CatalogSpec(
        name="ATLAS-RefCat2", vizier_id="J/ApJ/867/105/refcat2",
        ra_col="RA_ICRS", de_col="DE_ICRS",
        extract=_sloan_catalog_band({
            "g": ("gmag", "e_gmag"), "r": ("rmag", "e_rmag"),
            "i": ("imag", "e_imag"), "z": ("zmag", "e_zmag")}),
        columns=["RA_ICRS", "DE_ICRS", "gmag", "e_gmag", "rmag", "e_rmag",
                 "imag", "e_imag", "zmag", "e_zmag", "dupvar"],
        native_bands=("g", "r", "i", "z"),
    ),
    "apass": CatalogSpec(
        name="APASS9", vizier_id="II/336/apass9",
        ra_col="RAJ2000", de_col="DEJ2000",
        extract=_sloan_catalog_band({
            "V": ("Vmag", "e_Vmag"), "B": ("Bmag", "e_Bmag"),
            "g": ("g'mag", "e_g'mag"), "r": ("r'mag", "e_r'mag"),
            "i": ("i'mag", "e_i'mag")}),
        columns=["RAJ2000", "DEJ2000", "Vmag", "e_Vmag", "Bmag", "e_Bmag",
                 "g'mag", "e_g'mag", "r'mag", "e_r'mag", "i'mag", "e_i'mag"],
        native_bands=("B", "V", "g", "r", "i"),
    ),
    "ps1": CatalogSpec(
        name="Pan-STARRS1", vizier_id="II/349/ps1",
        ra_col="RAJ2000", de_col="DEJ2000",
        # BVRI via Tonry 2012 (PP's recipe); griz get the small PS1->SDSS tweak
        extract=_ps1_tonry_band({
            "g": ("gmag", "e_gmag"), "r": ("rmag", "e_rmag"),
            "i": ("imag", "e_imag"), "z": ("zmag", "e_zmag")}),
        columns=["RAJ2000", "DEJ2000", "gmag", "e_gmag", "rmag", "e_rmag",
                 "imag", "e_imag", "zmag", "e_zmag", "Qual"],
        dec_range=(-30.0, 90.0),       # PS1 covers Dec > -30
        # Qual bits: 1=extended(PS1), 64=suspect, 128=poor -> drop those
        quality=lambda t: (np.asarray(t["Qual"], dtype=float).astype(int)
                           & (1 | 64 | 128)) == 0,
        native_bands=("g", "r", "i", "z"),
    ),
    "sdss": CatalogSpec(
        name="SDSS-DR16", vizier_id="V/154/sdss16",
        ra_col="RA_ICRS", de_col="DE_ICRS",
        extract=_sloan_catalog_band({
            "g": ("gmag", "e_gmag"), "r": ("rmag", "e_rmag"),
            "i": ("imag", "e_imag"), "z": ("zmag", "e_zmag")}),
        columns=["RA_ICRS", "DE_ICRS", "gmag", "e_gmag", "rmag", "e_rmag",
                 "imag", "e_imag", "zmag", "e_zmag", "class", "mode"],
        quality=lambda t: (np.asarray(t["class"], dtype=float) == 3)       # point source
                        & (np.asarray(t["mode"], dtype=float) == 1),       # primary (dedup)
        native_bands=("g", "r", "i", "z"),
    ),
}

# name -> hierarchy key (for forcing a single catalog across a track)
_NAME_TO_KEY = {spec.name: key for key, spec in CATALOGS.items()}

# friendly aliases the user may type on the CLI (case-insensitive) -> key
_CATALOG_ALIASES = {
    "refcat2": "refcat2", "refcat": "refcat2", "atlas": "refcat2",
    "atlas-refcat2": "refcat2", "atlasrefcat2": "refcat2",
    "gaia": "gaia_synth", "gaia_synth": "gaia_synth", "gaia-synth": "gaia_synth",
    "gaiadr3-synth": "gaia_synth", "synth": "gaia_synth", "syntphot": "gaia_synth",
    "gaia4": "gaia4_synth", "gaiadr4": "gaia4_synth", "gaia-dr4": "gaia4_synth",
    "gaia4_synth": "gaia4_synth", "gaia4-synth": "gaia4_synth",
    "gaiadr4-synth": "gaia4_synth",
    "apass": "apass", "apass9": "apass",
    "ps1": "ps1", "ps": "ps1", "panstarrs": "ps1", "pan-starrs": "ps1",
    "pan-starrs1": "ps1", "panstarrs1": "ps1",
    "sdss": "sdss", "sdss16": "sdss", "sdss-dr16": "sdss", "sdssdr16": "sdss",
}


def resolve_catalog_key(name):
    """Map a user-supplied catalog name to a :data:`CATALOGS` key.

    Accepts a key (``'refcat2'``), a friendly alias (``'atlas'``, ``'ps1'``,
    ``'gaia'``, ...) or a display name (``'ATLAS-RefCat2'``), case-insensitively.
    Returns ``None`` for a falsy input; raises ``ValueError`` on an unknown name
    (so a CLI typo fails fast with the list of valid choices)."""
    if not name:
        return None
    s = str(name).strip().lower()
    if s in _CATALOG_ALIASES:
        return _CATALOG_ALIASES[s]
    if s in CATALOGS:
        return s
    for key, spec in CATALOGS.items():          # display-name match
        if spec.name.lower() == s:
            return key
    raise ValueError(
        f"Unknown catalog {name!r}. Choose from keys "
        f"{sorted(CATALOGS)} or names {[s.name for s in CATALOGS.values()]}.")

# Order matters only *within* the direct-band and fallback tiers (see
# query_catalog's two-tier selection). For a direct band (e.g. SDSS g) RefCat2
# wins by density; for a transformed band (e.g. Cousins R) Gaia-synth's *direct*
# R is preferred when dense enough, else RefCat2's Lupton-transformed R is the
# fallback. 'ps1'/'sdss' are available but not default (RefCat2 is PS1-derived,
# all-sky); add them via the [calibrate] hierarchy config.
DEFAULT_HIERARCHY = ["refcat2", "gaia_synth", "apass"]


def _rename_tap(t, mapping):
    """TAP rows -> a table with the Vizier column names of `mapping`
    (archive name -> Vizier name, matched case-insensitively). Masked values
    become NaN (floats) or 0 (integer flags: 'not validated')."""
    lower = {c.lower(): c for c in t.colnames}
    out = Table()
    for arch, name in mapping.items():
        c = lower.get(arch.lower())
        if c is None:
            continue
        col = t[c]
        if hasattr(col, "filled"):
            col = col.filled(np.nan if col.dtype.kind == "f" else 0)
        out[name] = np.asarray(col)
    return out


def _fetch_rows(spec, center, radius, row_limit):
    """The raw rows of one catalog cone (a Table), or None when there are none.

    Vizier first, through :mod:`mophot.vizier`'s mirror fallback. A catalog
    that is not on Vizier, or that no Vizier server could serve, is asked of
    its TAP services (:mod:`mophot.tap`; the Gaia archives for the Gaia
    synthetic photometry) and its rows renamed to the Vizier columns, so the
    extractors are shared. Raises :class:`VizierUnreachable` (with every
    server and service tried) when nobody could be asked: an outage must
    never read as "no stars"."""
    errors = {}
    if spec.vizier_id:
        # g & r are already in every spec's default columns, so the colour
        # bands need no extra request. "+_r" makes Vizier sort by distance from
        # the cone centre: if row_limit truncates a dense (galactic-plane) cone,
        # coverage shrinks to a smaller *symmetric* cone instead of whatever
        # slab Vizier's native row order produces (a dec-zone slice missed a
        # third of the 15624 Lamberton field entirely).
        try:
            res = vizier.query_region(spec.vizier_id, center, radius,
                                      ["+_r"] + spec.columns, row_limit)
            return res[0] if len(res) else None
        except VizierUnreachable as exc:
            if not spec.tap_services:
                raise
            errors.update(exc.errors)
            log.info("%s: no Vizier server answered; asking %s", spec.name,
                     ", ".join(tap.host(s) for s in spec.tap_services))
    if not spec.tap_services:
        return None
    radius_deg = (radius.to_value(u.deg) if hasattr(radius, "to_value")
                  else float(radius))
    try:
        t = tap.query(spec.name, spec.tap_services,
                      spec.tap_query(center, radius_deg, row_limit))
    except tap.TapUnreachable as exc:
        raise VizierUnreachable(spec.vizier_id or spec.name,
                                {**errors, **exc.errors}) from exc
    return _rename_tap(t, spec.tap_columns) if len(t) else None


def _query_one(spec, center, radius, band, mag_limit, max_err, row_limit, color_bands,
               solar=False, solcol=0.2):
    """Query a single catalog spec; return a Table of **all** usable stars
    (``ra, dec, mag, mag_err, [color]``, sorted brightest-first) or ``None``.
    No min/max-star cut — the caller decides which catalog to keep. ``solar``
    keeps only ~solar-colour stars (``+/- solcol``; see :func:`_solar_mask`)."""
    try:
        # Vizier mirror / TAP fallback lives in _fetch_rows; an unreachable
        # network raises VizierUnreachable (handled below), never "no stars".
        t = _fetch_rows(spec, center, radius, row_limit)
        if t is None:
            return None
        truncated = 0 < row_limit <= len(t)
        got = spec.extract(t, band)
        if got is None:
            return None
        mag, err = got
        ra = np.asarray(t[spec.ra_col], dtype=float)
        de = np.asarray(t[spec.de_col], dtype=float)
        good = np.isfinite(mag) & np.isfinite(err) & (err < max_err) & (mag < mag_limit)
        if spec.quality is not None:
            try:
                good &= np.asarray(spec.quality(t), dtype=bool)
            except Exception:
                pass
        if solar:
            try:
                good &= np.asarray(_solar_mask(spec, t, solcol=solcol), dtype=bool)
            except Exception:
                pass
        cols_out = {"ra": ra, "dec": de, "mag": mag, "mag_err": err}
        if color_bands:
            color = _catalog_color(spec, t, color_bands)
            if color is not None:
                good &= np.isfinite(color)
                cols_out["color"] = color
        if good.sum() == 0:
            return None
        out = Table({k: v[good] for k, v in cols_out.items()})
        out.sort("mag")                       # brightest first
        out.meta["catalog"] = spec.name
        out.meta["band"] = band
        if truncated:                         # the caller can warn loudly
            out.meta["truncated"] = True
        return out
    except VizierUnreachable:
        raise                                 # "could not ask" != "no stars"
    except Exception as exc:                  # malformed answer, missing column...
        msg = str(exc).splitlines()[0][:160] if str(exc) else ""
        log.warning("catalog %s query failed (%s: %s); skipping it",
                    spec.name, type(exc).__name__, msg)
        return None


def query_catalog(center, radius, band, hierarchy=None, mag_limit=20.0,
                  max_err=0.05, min_stars=3, max_stars=10000, row_limit=50000,
                  color_bands=None, min_direct_stars=15, density_factor=4.0,
                  solar=False, solcol=0.2):
    """Query the catalog hierarchy for reference stars in ``band``.

    **Direct-band vs density.** A catalog that provides ``band`` *directly* (no
    colour transform — see ``CatalogSpec.native_bands``) avoids the Sloan->Cousins
    Lupton transform's ~10-15 mmag of per-star scatter and its small zero-point
    bias, so it is preferred when it has >= ``min_direct_stars`` usable stars.
    But a per-frame zero point's error scales as sigma / sqrt(N), so a *much*
    denser transformed catalog beats a sparse direct one: the direct band is
    kept only unless a fallback catalog is at least ``density_factor`` x denser,
    in which case that denser catalog wins. This is what keeps a drifting or
    galactic-plane field off a sparse Gaia-synth cone (1997 NC1: Gaia-synth 21
    direct-R stars vs RefCat2 6824 transformed-R -> RefCat2).

    Returns an astropy ``Table`` (``ra, dec, mag, mag_err, [color]``) with
    ``meta['catalog']`` / ``meta['band']``, or ``None``. ``color_bands`` (e.g.
    ``("g", "r")``) adds a ``color`` column for the optional zero-point colour term.

    Raises :class:`~mophot.vizier.VizierUnreachable` when no catalog could be
    used because Vizier could not be reached (rather than returning ``None``,
    which means the field genuinely has too few usable stars). When some
    catalogs were unreachable but another could be used, the returned table's
    ``meta['unreachable']`` lists the names of those left out: the choice
    might differ once they answer again.
    """
    hierarchy = hierarchy or DEFAULT_HIERARCHY
    dec = float(center.dec.deg)
    cache = {}
    unreachable = []                 # VizierUnreachable per catalog that failed
    missed = []                      # ... and that catalog's display name

    def fetch(key):
        if key not in cache:
            spec = CATALOGS.get(key)
            if spec is None or not (spec.dec_range[0] <= dec <= spec.dec_range[1]):
                cache[key] = (None, None)
            else:
                try:
                    out = _query_one(spec, center, radius, band, mag_limit,
                                     max_err, row_limit, color_bands, solar,
                                     solcol)
                except VizierUnreachable as exc:
                    unreachable.append(exc)
                    missed.append(spec.name)
                    out = None
                cache[key] = (spec, out)
        return cache[key]

    def finalize(out):
        # truncation is brightest-first (tables are mag-sorted). Any cap below
        # the field's usable-star count cuts the FAINT end - and the census
        # keeps exactly the fainter, unsaturated stars - so a low cap starves
        # the ZP of matches in a crowded field (the 15624 Lamberton failure at
        # the old cap of 300; still only 19/285 comps matched at 3000). The
        # default matches the Vizier row_limit, i.e. no extra thinning.
        return out[:max_stars] if (max_stars and len(out) > max_stars) else out

    # densest direct-band catalog robust enough for a per-frame ZP, and the
    # densest catalog overall (any band, transform allowed)
    direct = dense = None
    for key in hierarchy:
        spec, out = fetch(key)
        if spec is None or out is None or len(out) < min_stars:
            continue
        if dense is None or len(out) > len(dense):
            dense = out
        if (band in spec.native_bands and len(out) >= min_direct_stars
                and (direct is None or len(out) > len(direct))):
            direct = out
    if unreachable:
        if dense is None:            # nothing answered: say so, not "no stars"
            raise unreachable[0]
        log.warning("catalog choice made without %s: Vizier unreachable for "
                    "it", ", ".join(e.catalog for e in unreachable))
    # keep the direct band unless a transformed catalog is >= density_factor x
    # denser (its sqrt(N) precision then outweighs the transform penalty)
    if direct is not None and (dense is None
                               or len(dense) < density_factor * len(direct)):
        chosen = direct
    elif dense is not None:
        chosen = dense
    else:
        return None
    out = finalize(chosen)
    if missed:
        out.meta["unreachable"] = list(missed)
    return out


def _catalog_color(spec, t, color_bands):
    """color = mag(b1) - mag(b2) via the spec's own band extractor, or None."""
    b1 = spec.extract(t, color_bands[0])
    b2 = spec.extract(t, color_bands[1])
    if b1 is None or b2 is None:
        return None
    return b1[0] - b2[0]


def track_centers(radec_track, radius):
    """Cone centres spaced ~``radius`` apart along a SkyCoord track.

    For a non-sidereally tracked fast mover the field drifts along the target's
    path; a chain of overlapping cones covers it without a single huge query.
    """
    if len(radec_track) <= 1:
        return [radec_track[0]] if len(radec_track) else []
    seps = radec_track[:-1].separation(radec_track[1:]).to(u.arcmin).value
    cum = np.concatenate([[0.0], np.cumsum(seps)])
    step = 0.8 * radius.to(u.arcmin).value
    centers, mark = [radec_track[0]], step
    for i in range(1, len(cum)):
        if cum[i] >= mark:
            centers.append(radec_track[i])
            mark += step
    if cum[-1] > 0:
        centers.append(radec_track[-1])
    return centers


def query_catalog_track(centers, radius, band, hierarchy=None, mag_limit=20.0,
                        max_err=0.05, max_stars_per_cone=3000, row_limit=50000,
                        color_bands=None, min_direct_stars=15, density_factor=4.0,
                        solar=False, solcol=0.2):
    """Query the catalog at several cone centres along a track and merge them
    (de-duplicating stars within ~1 arcsec). Returns a Table or None.

    The catalog is decided from **several probe cones** spread along the track and
    forced on every cone (one consistent system). A *direct-band* catalog is used
    only when it is robust (>= ``min_direct_stars``) in **all** probes; if its
    coverage is uneven along the drift it falls back to the densest catalog, which
    is reliably populated everywhere — this avoids forcing a sparse Gaia-synth
    across a drifting field just because the central cone happened to be rich."""
    if not centers:
        return None
    n = len(centers)

    def probe(idx, mds):
        return query_catalog(centers[idx], radius, band, hierarchy=hierarchy,
                             mag_limit=mag_limit, max_err=max_err, min_stars=1,
                             max_stars=max_stars_per_cone, row_limit=row_limit,
                             color_bands=color_bands, min_direct_stars=mds,
                             density_factor=density_factor,
                             solar=solar, solcol=solcol)

    picks = [probe(i, min_direct_stars) for i in sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})]
    names = [p.meta.get("catalog") for p in picks if p is not None]
    same = names and len(set(names)) == 1
    spec0 = CATALOGS.get(_NAME_TO_KEY.get(names[0])) if names else None
    if same and spec0 is not None and band in spec0.native_bands:
        key = _NAME_TO_KEY.get(names[0])            # a direct band, robust throughout
    else:                                            # uneven/transformed -> densest catalog
        dense = probe(n // 2, 10 ** 9)               # direct-band preference disabled
        key = _NAME_TO_KEY.get(dense.meta.get("catalog")) if dense is not None else None
        picks.append(dense)
    chosen = [key] if key else hierarchy
    tables = []
    for c in centers:
        t = query_catalog(c, radius, band, hierarchy=chosen, mag_limit=mag_limit,
                          max_err=max_err, min_stars=1, max_stars=max_stars_per_cone,
                          row_limit=row_limit, color_bands=color_bands,
                          min_direct_stars=min_direct_stars,
                          density_factor=density_factor, solar=solar, solcol=solcol)
        if t is not None:
            tables.append(t)
    if not tables:
        return None
    merged = vstack(tables, metadata_conflicts="silent")
    key = (np.round(np.asarray(merged["ra"]) * 3600.0).astype(np.int64) * 10_000_000
           + np.round(np.asarray(merged["dec"]) * 3600.0).astype(np.int64))
    _, idx = np.unique(key, return_index=True)
    merged = merged[np.sort(idx)]
    merged.meta["catalog"] = tables[0].meta.get("catalog", "")
    merged.meta["band"] = band
    merged.meta.pop("unreachable", None)
    missed = sorted({name for t in [*picks, *tables] if t is not None
                     for name in t.meta.get("unreachable", [])})
    if missed:                         # the choice was made without them
        merged.meta["unreachable"] = missed
    return merged
