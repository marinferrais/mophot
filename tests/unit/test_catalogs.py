"""Catalog providers, offline: band transforms, extractors, hierarchy logic."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from mophot.calib import catalogs as cat


# --- Vizier truncation geometry ------------------------------------------------

class _FakeVizier:
    """Captures the requested columns and returns ``n_rows`` plausible
    RefCat2 rows, standing in for a dense (galactic-plane) cone."""

    last_columns: list = []
    n_rows = 0

    def __init__(self, columns, row_limit):
        _FakeVizier.last_columns = list(columns)
        self.row_limit = row_limit

    def query_region(self, center, radius, catalog):
        rng = np.random.default_rng(7)
        n = _FakeVizier.n_rows
        r = rng.uniform(14.0, 17.0, n)
        return [Table({
            "RA_ICRS": rng.uniform(286.0, 287.0, n),
            "DE_ICRS": rng.uniform(-26.4, -25.8, n),
            "gmag": r + 0.4, "e_gmag": np.full(n, 0.01),
            "rmag": r, "e_rmag": np.full(n, 0.01),
            "imag": r - 0.1, "e_imag": np.full(n, 0.01),
            "zmag": r - 0.15, "e_zmag": np.full(n, 0.01),
            "dupvar": np.zeros(n, dtype=int),
        })]


def test_query_one_sorts_by_distance_and_flags_truncation(monkeypatch):
    """A dense cone truncated at the Vizier row limit must come back sorted
    by distance from the centre (symmetric coverage, not a dec slab — the
    15624 Lamberton failure) and flagged so the step can warn."""
    import astroquery.vizier

    monkeypatch.setattr(astroquery.vizier, "Vizier", _FakeVizier)
    center = SkyCoord(286.5, -26.0, unit="deg")

    _FakeVizier.n_rows = 500                       # == row_limit -> truncated
    out = cat._query_one(cat.CATALOGS["refcat2"], center, 0.3, "r",
                         mag_limit=20.0, max_err=0.05, row_limit=500,
                         color_bands=None)
    assert _FakeVizier.last_columns[0] == "+_r"     # distance-sorted server-side
    assert out.meta.get("truncated") is True

    _FakeVizier.n_rows = 499                        # under the limit -> complete
    out2 = cat._query_one(cat.CATALOGS["refcat2"], center, 0.3, "r",
                          mag_limit=20.0, max_err=0.05, row_limit=500,
                          color_bands=None)
    assert "truncated" not in out2.meta
    assert len(out2) == 499


# --- transforms ---------------------------------------------------------------

def test_lupton_r_from_sloan():
    t = Table({"g": [15.44], "r": [15.0], "i": [14.89], "z": [14.85]})
    mag, extra = cat._lupton(t, "R")
    assert mag[0] == pytest.approx(15.0 - 0.1837 * 0.44 - 0.0971)
    assert extra == 0.0106
    mag_v, _ = cat._lupton(t, "V")
    assert mag_v[0] == pytest.approx(15.44 - 0.5784 * 0.44 - 0.0038)
    assert cat._lupton(Table({"g": [15.0]}), "R") is None      # r missing
    assert cat._lupton(t, "y") is None                          # unknown band


def test_tonry_ps1_transforms():
    t = Table({"g": [15.44], "r": [15.0], "i": [14.89], "z": [14.85]})
    x = 0.44
    mag, extra = cat._tonry(t, "V")
    assert mag[0] == pytest.approx(15.44 + 0.005 - 0.536 * x + 0.011 * x ** 2)
    assert extra == 0.012
    mag_r, _ = cat._tonry(t, "R")
    assert mag_r[0] == pytest.approx(15.0 - 0.137 - 0.108 * x - 0.029 * x ** 2)
    mag_i, _ = cat._tonry(t, "i")                # small PS1->SDSS AB tweak
    assert mag_i[0] == pytest.approx(14.89 - 0.005 + 0.011 * x + 0.010 * x ** 2)
    assert cat._tonry(Table({"g": [15.0]}), "V") is None


def test_gaia_synth_extractor():
    # Gaia *_flag = 1: G and BP-RP inside the validated standardisation range;
    # 0: extrapolated (Montegriffo et al. 2023, Sect. 6.2) -> dropped
    t = Table({
        "Rmag": [15.0, 16.0, 17.0],
        "FR": [100.0, 50.0, 20.0],
        "e_FR": [1.0, 0.5, 0.2],
        "RFlag": [1, 0, 1],                      # star 1 extrapolated -> dropped
    })
    mag, err = cat._gaia_synth_band(t, "R")
    assert mag[0] == 15.0
    assert err[0] == pytest.approx(1.0857 * 1.0 / 100.0)
    assert np.isnan(err[1])                       # not validated
    assert np.isfinite(err[2])
    assert cat._gaia_synth_band(t, "g") is None   # column absent
    assert cat._gaia_synth_band(t, "K") is None   # unsupported band


def test_sloan_extractor_direct_and_transformed():
    colmap = {"g": ("gmag", "e_gmag"), "r": ("rmag", "e_rmag"),
              "i": ("imag", "e_imag"), "z": ("zmag", "e_zmag")}
    extract = cat._sloan_catalog_band(colmap)
    t = Table({"gmag": [15.44], "e_gmag": [0.01], "rmag": [15.0],
               "e_rmag": [0.01], "imag": [14.89], "e_imag": [0.01],
               "zmag": [14.85], "e_zmag": [0.01]})
    # direct band: straight from the columns
    mag, err = extract(t, "r")
    assert mag[0] == 15.0 and err[0] == 0.01
    # non-Sloan band: Lupton transform + inflated error
    mag_r, err_r = extract(t, "R")
    assert mag_r[0] == pytest.approx(15.0 - 0.1837 * 0.44 - 0.0971)
    assert err_r[0] == pytest.approx(np.hypot(0.03, 0.0106))
    assert extract(Table({"gmag": [15.0]}), "R") is None


def test_ps1_extractor_uses_tonry():
    extract = cat.CATALOGS["ps1"].extract
    t = Table({"gmag": [15.44], "e_gmag": [0.01], "rmag": [15.0],
               "e_rmag": [0.02], "imag": [14.89], "e_imag": [0.01],
               "zmag": [14.85], "e_zmag": [0.01]})
    x = 0.44
    mag, err = extract(t, "R")
    assert mag[0] == pytest.approx(15.0 - 0.137 - 0.108 * x - 0.029 * x ** 2)
    assert err[0] == pytest.approx(np.hypot(0.02, 0.015))   # e_r + transform


def test_solar_mask():
    spec = cat.CATALOGS["refcat2"]
    t = Table({
        # star 0 solar (g-r=0.44, r-i=0.11); star 1 blue; star 2 red
        "gmag": [15.44, 15.0, 16.5], "e_gmag": [0.01] * 3,
        "rmag": [15.00, 15.2, 15.5], "e_rmag": [0.01] * 3,
        "imag": [14.89, 15.3, 14.9], "e_imag": [0.01] * 3,
        "zmag": [14.85, 15.3, 14.7], "e_zmag": [0.01] * 3,
    })
    mask = cat._solar_mask(spec, t, solcol=0.2)
    assert list(mask) == [True, False, False]
    # no colour information -> permissive all-True
    spec_v = cat.CATALOGS["apass"]
    t_v = Table({"Vmag": [15.0], "e_Vmag": [0.01]})
    assert list(cat._solar_mask(spec_v, t_v)) == [True]


def test_resolve_catalog_key():
    assert cat.resolve_catalog_key("atlas") == "refcat2"
    assert cat.resolve_catalog_key("PS1") == "ps1"
    assert cat.resolve_catalog_key("Gaia") == "gaia_synth"
    assert cat.resolve_catalog_key("ATLAS-RefCat2") == "refcat2"
    assert cat.resolve_catalog_key("") is None
    assert cat.resolve_catalog_key(None) is None
    with pytest.raises(ValueError, match="Unknown catalog"):
        cat.resolve_catalog_key("hipparcos")


# --- hierarchy selection (network stubbed out) ---------------------------------

CENTER = SkyCoord(150.0, 20.0, unit="deg")
RADIUS = 10 * __import__("astropy.units", fromlist=["arcmin"]).arcmin


def fake_query_one(rows_by_key, calls=None):
    """Stand-in for _query_one returning a table with N stars per catalog key."""
    def _fake(spec, center, radius, band, mag_limit, max_err, row_limit,
              color_bands, solar=False, solcol=0.2):
        key = cat._NAME_TO_KEY[spec.name]
        if calls is not None:
            calls.append(key)
        n = rows_by_key.get(key, 0)
        if not n:
            return None
        out = Table({
            "ra": np.linspace(149.9, 150.1, n),
            "dec": np.full(n, 20.0),
            "mag": np.sort(np.linspace(14.0, 18.0, n)),
            "mag_err": np.full(n, 0.02),
        })
        out.meta["catalog"] = spec.name
        out.meta["band"] = band
        return out
    return _fake


def test_direct_band_catalog_preferred_at_comparable_density(monkeypatch):
    # Cousins R with comparable densities: the direct-R catalog wins (it skips
    # the Lupton transform's per-star scatter + ZP bias). refcat2 90 < 4 x 30.
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 90, "gaia_synth": 30}))
    out = cat.query_catalog(CENTER, RADIUS, "R")
    assert out.meta["catalog"] == "GaiaDR3-synth"
    assert len(out) == 30


def test_dense_transformed_beats_sparse_direct(monkeypatch):
    # the 1997 NC1 case: Gaia-synth has direct R but is ~300x sparser than
    # RefCat2 here; per-frame ZP error ~ sigma/sqrt(N) makes the dense
    # transformed catalog win (>= density_factor x denser)
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 6800, "gaia_synth": 21}))
    out = cat.query_catalog(CENTER, RADIUS, "R")
    assert out.meta["catalog"] == "ATLAS-RefCat2"


def test_density_factor_boundary(monkeypatch):
    # just below density_factor keeps the direct band; at/above flips to dense
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 119, "gaia_synth": 30}))
    assert cat.query_catalog(CENTER, RADIUS, "R").meta["catalog"] == "GaiaDR3-synth"
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 120, "gaia_synth": 30}))
    assert cat.query_catalog(CENTER, RADIUS, "R").meta["catalog"] == "ATLAS-RefCat2"


def test_falls_back_to_densest_when_direct_too_sparse(monkeypatch):
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 100, "gaia_synth": 5}))
    out = cat.query_catalog(CENTER, RADIUS, "R", min_direct_stars=15)
    assert out.meta["catalog"] == "ATLAS-RefCat2"


def test_native_band_first_in_hierarchy_wins(monkeypatch):
    monkeypatch.setattr(cat, "_query_one",
                        fake_query_one({"refcat2": 100, "gaia_synth": 100}))
    out = cat.query_catalog(CENTER, RADIUS, "g")     # g native to refcat2
    assert out.meta["catalog"] == "ATLAS-RefCat2"


def test_max_stars_truncates_brightest_first(monkeypatch):
    monkeypatch.setattr(cat, "_query_one", fake_query_one({"refcat2": 400}))
    out = cat.query_catalog(CENTER, RADIUS, "g", max_stars=300)
    assert len(out) == 300
    assert out["mag"][0] <= out["mag"][-1]


def test_no_catalog_returns_none(monkeypatch):
    monkeypatch.setattr(cat, "_query_one", fake_query_one({}))
    assert cat.query_catalog(CENTER, RADIUS, "R") is None


def test_dec_range_skips_ps1_without_querying(monkeypatch):
    calls = []
    monkeypatch.setattr(cat, "_query_one", fake_query_one({"ps1": 100}, calls))
    south = SkyCoord(150.0, -45.0, unit="deg")
    out = cat.query_catalog(south, RADIUS, "g", hierarchy=["ps1"])
    assert out is None
    assert calls == []                       # never queried below its dec range


# --- track queries --------------------------------------------------------------

def test_track_centers_cover_the_drift():
    import astropy.units as u
    track = SkyCoord(np.linspace(150.0, 151.0, 50), np.full(50, 20.0), unit="deg")
    radius = 10 * u.arcmin
    centers = cat.track_centers(track, radius)
    assert centers[0].separation(track[0]).arcsec < 1e-6
    assert centers[-1].separation(track[-1]).arcsec < 1e-6
    # consecutive centres overlap: spacing below the cone diameter
    for a, b in zip(centers[:-1], centers[1:]):
        assert a.separation(b) < 2 * radius
    single = cat.track_centers(track[:1], radius)
    assert len(single) == 1
    assert single[0].separation(track[0]).arcsec < 1e-6
    assert cat.track_centers(track[:0], radius) == []


def test_query_catalog_track_merges_and_deduplicates(monkeypatch):
    import astropy.units as u

    shared = (150.0, 20.0)                    # one star present in every cone

    def fake_query(center, radius, band, **kwargs):
        ra_off = float(center.ra.deg) - 150.0
        out = Table({
            "ra": [shared[0], 150.05 + ra_off],
            "dec": [shared[1], 20.0],
            "mag": [14.0, 15.0],
            "mag_err": [0.02, 0.02],
        })
        out.meta["catalog"] = "GaiaDR3-synth"
        out.meta["band"] = band
        return out

    monkeypatch.setattr(cat, "query_catalog", fake_query)
    centers = [SkyCoord(150.0 + d, 20.0, unit="deg") for d in (0.0, 0.2, 0.4)]
    merged = cat.query_catalog_track(centers, 10 * u.arcmin, "R")
    assert merged.meta["catalog"] == "GaiaDR3-synth"
    # 3 cones x 2 stars, the shared one kept once
    assert len(merged) == 4
    assert cat.query_catalog_track([], 10 * u.arcmin, "R") is None
