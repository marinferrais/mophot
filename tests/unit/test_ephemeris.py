"""Ephemeris: target resolution, chunked-query realignment, on-disk cache."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

from mophot import ephemeris as eph_mod
from mophot.ephemeris import (
    horizons_name,
    is_comet,
    project_to_pixels,
    query_ephemeris,
    refine_centroid,
    resolve_target,
)


def test_is_comet():
    for comet in ("10P", "0010P", "3D", "C/2023 A3", "P/2019 LD2", "c/1995 O1"):
        assert is_comet(comet), comet
    for asteroid in ("1997 NC1", "705", "Nysa", "2005 GN59", "44"):
        assert not is_comet(asteroid), asteroid


def test_resolve_target_comets_and_no_rocks(monkeypatch):
    from photsuite_core import naming as core_naming

    assert resolve_target("0010P") == "10P"
    assert resolve_target("C/2023 A3") == "C/2023 A3"
    # without rocks, asteroid names pass through untouched (resolution lives
    # in photsuite_core.naming now; the stub goes there)
    monkeypatch.setattr(core_naming, "rocks", None)
    assert resolve_target("1997 NC1") == "1997 NC1"
    assert eph_mod.format_target_name("1997 NC1") == "1997 NC1"
    assert eph_mod.format_target_name("0010P") == "10P"


def test_horizons_name():
    t = Table({"targetname": ["44 Nysa (A857 GA)"]})
    assert horizons_name(t) == "44 Nysa"
    t = Table({"targetname": ["10P/Tempel 2"]})
    assert horizons_name(t) == "10P/Tempel 2"
    assert horizons_name(Table()) is None


def fake_horizons(jds_returned, calls):
    """Fake _fetch_horizons: rows shuffled + a duplicate, to exercise realign."""
    def _fake(tid, observatory, jds, chunk_size, comet):
        calls.append(list(jds))
        jd = np.asarray(jds_returned, dtype=float)
        rng = np.random.default_rng(0)
        order = rng.permutation(jd.size)
        jd = np.concatenate([jd[order], jd[:1]])          # shuffle + dup
        return Table({
            "targetname": ["44 Nysa (A857 GA)"] * jd.size,
            "datetime_jd": jd,
            "RA": 150.0 + (jd - jd.min()) * 1.0,          # 1 deg/day drift
            "DEC": 20.0 + (jd - jd.min()) * 0.5,
            "RA_rate": np.full(jd.size, 30.0),
            "DEC_rate": np.full(jd.size, 15.0),
            "V": np.full(jd.size, 15.5),
            "alpha": np.full(jd.size, 10.0),
            "r": np.full(jd.size, 2.4),
            "delta": np.full(jd.size, 1.5),
        })
    return _fake


def test_query_realigns_to_frame_order(monkeypatch):
    jds = 2460000.5 + np.array([0.00, 0.01, 0.02, 0.03])
    calls = []
    monkeypatch.setattr(eph_mod, "_fetch_horizons", fake_horizons(jds, calls))

    radec, eph = query_ephemeris("Nysa", "I40", jds)
    assert len(eph) == len(jds)
    # row i corresponds to frame i regardless of Horizons row order
    assert np.asarray(eph["datetime_jd"], dtype=float) == pytest.approx(jds)
    assert np.all(np.diff(radec.ra.deg) > 0)              # monotonic drift
    assert eph.meta["observatory"] == "I40"
    # only the §4.2 column subset is kept
    assert "RA_rate" in eph.colnames and "targetname" in eph.colnames


def test_cache_round_trip(monkeypatch, tmp_path):
    jds = 2460000.5 + np.array([0.00, 0.01, 0.02])
    calls = []
    monkeypatch.setattr(eph_mod, "_fetch_horizons", fake_horizons(jds, calls))
    cache = tmp_path / "cache"

    radec1, eph1 = query_ephemeris("Nysa", "I40", jds, cache_dir=cache)
    assert len(calls) == 1
    assert len(list(cache.glob("horizons_*.ecsv"))) == 1

    # identical query: served from disk, network untouched
    radec2, eph2 = query_ephemeris("Nysa", "I40", jds, cache_dir=cache)
    assert len(calls) == 1
    assert radec2.ra.deg == pytest.approx(radec1.ra.deg)
    assert np.asarray(eph2["V"]) == pytest.approx(np.asarray(eph1["V"]))

    # different epochs or observatory -> a fresh query, separately cached
    query_ephemeris("Nysa", "I40", jds + 0.5, cache_dir=cache)
    assert len(calls) == 2
    query_ephemeris("Nysa", "Z53", jds, cache_dir=cache)
    assert len(calls) == 3
    assert len(list(cache.glob("horizons_*.ecsv"))) == 3


def test_query_without_cache_always_fetches(monkeypatch):
    jds = 2460000.5 + np.array([0.0, 0.01])
    calls = []
    monkeypatch.setattr(eph_mod, "_fetch_horizons", fake_horizons(jds, calls))
    query_ephemeris("Nysa", "I40", jds)
    query_ephemeris("Nysa", "I40", jds)
    assert len(calls) == 2


def make_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [50.0, 50.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    return wcs


def test_project_to_pixels_scalar_and_array():
    wcs = make_wcs()
    xy = project_to_pixels(wcs, SkyCoord(150.0, 20.0, unit="deg"))
    assert xy.shape == (1, 2)
    assert xy[0] == pytest.approx([49.0, 49.0])
    track = SkyCoord([150.0, 150.001], [20.0, 20.0], unit="deg")
    xy = project_to_pixels(wcs, track)
    assert xy.shape == (2, 2)
    assert xy[1, 0] < xy[0, 0]          # RA increases -> x decreases (cdelt < 0)


def test_refine_centroid():
    yy, xx = np.mgrid[0:41, 0:41].astype(float)
    true_x, true_y = 20.6, 19.6
    data = 50.0 + 1000.0 * np.exp(
        -((xx - true_x) ** 2 + (yy - true_y) ** 2) / (2 * 2.0 ** 2))

    x, y, ok = refine_centroid(data, 20.0, 20.0, box=15)
    assert ok
    assert x == pytest.approx(true_x, abs=0.05)
    assert y == pytest.approx(true_y, abs=0.05)

    # a runaway shift is rejected and the input position kept
    x, y, ok = refine_centroid(data, 20.0, 20.0, box=15, max_shift=0.2)
    assert not ok and (x, y) == (20.0, 20.0)

    # flat field: nothing to centroid on
    x, y, ok = refine_centroid(np.full((41, 41), 7.0), 20.0, 20.0)
    assert not ok

    # off the edge: empty cutout
    x, y, ok = refine_centroid(data, 1.0, 1.0, box=15)
    assert not ok or (0 <= x <= 40)
