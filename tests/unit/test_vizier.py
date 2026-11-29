"""Vizier mirror fallback and unreachable-network reporting, offline."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from astropy.coordinates import SkyCoord
from astropy.table import Table

from mophot import vizier
from mophot.calib import catalogs as cat
from mophot.steps import calibrate as calibrate_step
from mophot.steps.base import StepError

PRIMARY, CFA, IUCAA = vizier.MIRRORS
CENTER = SkyCoord(350.74, 13.39, unit="deg")


def _rows(n=50):
    rng = np.random.default_rng(1)
    r = rng.uniform(14.0, 17.0, n)
    return [Table({
        "RA_ICRS": rng.uniform(350.6, 350.9, n),
        "DE_ICRS": rng.uniform(13.2, 13.5, n),
        "gmag": r + 0.4, "e_gmag": np.full(n, 0.01),
        "rmag": r, "e_rmag": np.full(n, 0.01),
        "imag": r - 0.1, "e_imag": np.full(n, 0.01),
        "zmag": r - 0.15, "e_zmag": np.full(n, 0.01),
        "dupvar": np.zeros(n, dtype=int),
    })]


class _FakeVizier:
    """Per-server behaviour: 'dns' | 'timeout' | 'http<status>' |
    'empty' | 'rows' | 'boom'. Records every (server, catalog) queried."""

    behaviour: dict = {}
    calls: list = []

    def __init__(self, columns, row_limit):
        self.VIZIER_SERVER = "unset"

    def query_region(self, center, radius, catalog):
        srv = self.VIZIER_SERVER
        _FakeVizier.calls.append((srv, catalog))
        what = _FakeVizier.behaviour.get(srv, "rows")
        if what == "dns":
            raise requests.exceptions.ConnectionError(
                f"HTTPSConnectionPool(host='{srv}', port=443): Max retries "
                f"exceeded (Caused by NameResolutionError(\"Failed to resolve "
                f"'{srv}' ([Errno -2] Name or service not known)\"))")
        if what == "timeout":
            raise requests.exceptions.ReadTimeout("read timed out")
        if what.startswith("http"):
            resp = requests.Response()
            resp.status_code = int(what[4:])
            raise requests.exceptions.HTTPError("server said no", response=resp)
        if what == "boom":
            raise KeyError("unexpected VOTable column")
        if what == "empty":
            return []
        return _rows()


@pytest.fixture(autouse=True)
def fake_vizier(monkeypatch):
    import astroquery.vizier

    monkeypatch.setattr(astroquery.vizier, "Vizier", _FakeVizier)
    monkeypatch.delenv(vizier.ENV_VAR, raising=False)
    monkeypatch.setattr(astroquery.vizier.conf, "server", PRIMARY)
    _FakeVizier.behaviour = {}
    _FakeVizier.calls = []
    vizier.reset()
    yield
    vizier.reset()


@pytest.fixture
def mlog(caplog):
    """caplog wired to the ``mophot`` logger (which does not propagate)."""
    lg = logging.getLogger("mophot")
    lg.addHandler(caplog.handler)
    old = lg.level
    lg.setLevel(logging.INFO)
    yield caplog
    lg.setLevel(old)
    lg.removeHandler(caplog.handler)


def _query(catalog="J/ApJ/867/105/refcat2"):
    return vizier.query_region(catalog, CENTER, 0.3, ["+_r", "RA_ICRS"], 100)


# --- server list ---------------------------------------------------------------

def test_server_list_puts_astroquery_server_first_and_dedups(monkeypatch):
    import astroquery.vizier

    monkeypatch.setattr(astroquery.vizier.conf, "server", CFA)
    assert vizier.servers() == [CFA, PRIMARY, IUCAA]


def test_env_var_overrides_server_list(monkeypatch):
    monkeypatch.setenv(vizier.ENV_VAR, f" https://{IUCAA}/ , {CFA},{IUCAA}")
    assert vizier.servers() == [IUCAA, CFA]


def test_network_error_classification():
    assert vizier.is_network_error(requests.exceptions.ConnectionError())
    assert vizier.is_network_error(requests.exceptions.ConnectTimeout())
    assert vizier.is_network_error(TimeoutError())
    def http(status):
        r = requests.Response()
        r.status_code = status
        return requests.exceptions.HTTPError(response=r)

    for status in (503, 500, 404, 429):
        assert vizier.is_network_error(http(status)), status
    for status in (400, 401, 403):
        assert not vizier.is_network_error(http(status)), status
    assert not vizier.is_network_error(KeyError("x"))


# --- fallback --------------------------------------------------------------------

def test_primary_answering_is_used_alone():
    assert len(_query()) == 1
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY]


def test_dns_failure_falls_back_to_next_mirror(mlog):
    _FakeVizier.behaviour = {PRIMARY: "dns"}
    res = _query()
    assert len(res) == 1
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY, CFA]
    assert "DNS lookup failed" in mlog.text
    assert f"served by mirror {CFA}" in mlog.text


def test_outage_page_404_falls_back_to_mirror():
    """2026-11-29: vizier.cds.unistra.fr resolved again but served a 404
    'Page unavailable' for every query."""
    _FakeVizier.behaviour = {PRIMARY: "http404"}
    assert len(_query()) == 1
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY, CFA]
    assert "HTTP 404" in vizier._dead[PRIMARY][1]


def test_failed_server_is_skipped_on_later_queries():
    _FakeVizier.behaviour = {PRIMARY: "timeout"}
    _query()
    _query("I/360/syntphot")
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY, CFA, CFA]


def test_failed_server_is_retried_after_ttl(monkeypatch):
    _FakeVizier.behaviour = {PRIMARY: "dns"}
    _query()
    monkeypatch.setattr(vizier, "DEAD_TTL_S", -1.0)   # every failure expired
    _FakeVizier.behaviour = {}
    _query()
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY, CFA, PRIMARY]


def test_empty_primary_answer_is_trusted():
    _FakeVizier.behaviour = {PRIMARY: "empty"}
    assert len(_query()) == 0
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY]


def test_empty_mirror_answer_is_double_checked():
    """The CfA mirror carries no RefCat2: with the primary down, an empty CfA
    answer must not end the search."""
    _FakeVizier.behaviour = {PRIMARY: "dns", CFA: "empty"}
    assert len(_query()) == 1
    assert [s for s, _ in _FakeVizier.calls] == [PRIMARY, CFA, IUCAA]


def test_empty_answer_from_a_mirror_configured_first_is_double_checked(monkeypatch):
    """astroquery.cfg pointing at CfA must not hide RefCat2, which only CDS
    (and other full mirrors) serve."""
    import astroquery.vizier

    monkeypatch.setattr(astroquery.vizier.conf, "server", CFA)
    _FakeVizier.behaviour = {CFA: "empty"}
    assert len(_query()) == 1
    assert [s for s, _ in _FakeVizier.calls] == [CFA, PRIMARY]


def test_all_mirrors_empty_returns_empty_not_unreachable():
    _FakeVizier.behaviour = {PRIMARY: "dns", CFA: "empty", IUCAA: "empty"}
    assert len(_query()) == 0


def test_all_unreachable_raises_with_every_server():
    _FakeVizier.behaviour = {PRIMARY: "dns", CFA: "http500", IUCAA: "timeout"}
    with pytest.raises(vizier.VizierUnreachable) as err:
        _query()
    assert set(err.value.errors) == {PRIMARY, CFA, IUCAA}
    # a second query fails fast, without touching the network again
    n = len(_FakeVizier.calls)
    with pytest.raises(vizier.VizierUnreachable):
        _query("I/360/syntphot")
    assert len(_FakeVizier.calls) == n


def test_non_network_error_is_not_masked_as_unreachable():
    _FakeVizier.behaviour = {PRIMARY: "http400"}
    with pytest.raises(requests.exceptions.HTTPError):
        _query()
    _FakeVizier.behaviour = {PRIMARY: "boom"}
    with pytest.raises(KeyError):
        _query()


# --- catalogs / calibrate integration -------------------------------------------

def test_query_one_propagates_unreachable():
    _FakeVizier.behaviour = {s: "dns" for s in vizier.MIRRORS}
    with pytest.raises(vizier.VizierUnreachable):
        cat._query_one(cat.CATALOGS["refcat2"], CENTER, 0.3, "r",
                       mag_limit=20.0, max_err=0.05, row_limit=500,
                       color_bands=None)


def test_query_one_logs_and_skips_a_bad_answer(mlog):
    _FakeVizier.behaviour = {PRIMARY: "boom"}
    out = cat._query_one(cat.CATALOGS["refcat2"], CENTER, 0.3, "r",
                         mag_limit=20.0, max_err=0.05, row_limit=500,
                         color_bands=None)
    assert out is None
    assert "ATLAS-RefCat2 query failed" in mlog.text


def test_query_catalog_raises_when_every_catalog_unreachable():
    """The 2P 2026-11 failure: DNS down for Vizier used to read as 'no
    reference catalog with >= 3 stars'."""
    _FakeVizier.behaviour = {s: "dns" for s in vizier.MIRRORS}
    with pytest.raises(vizier.VizierUnreachable):
        cat.query_catalog(CENTER, 0.3, "R")


def test_query_catalog_still_none_when_reachable_but_starless():
    _FakeVizier.behaviour = {PRIMARY: "empty"}
    assert cat.query_catalog(CENTER, 0.3, "R") is None


def test_query_catalog_uses_reachable_catalog_and_warns(monkeypatch, mlog):
    real = cat._query_one

    def flaky(spec, *a, **k):
        if spec.name == "ATLAS-RefCat2":
            raise vizier.VizierUnreachable(spec.vizier_id, {PRIMARY: "x"})
        return real(spec, *a, **k)

    monkeypatch.setattr(cat, "_query_one", flaky)
    monkeypatch.setattr(cat, "_gaia_synth_band",
                        lambda t, band: (np.asarray(t["rmag"], float),
                                         np.full(len(t), 0.01)))
    monkeypatch.setitem(cat.CATALOGS, "gaia_synth", cat.CatalogSpec(
        **{**cat.CATALOGS["gaia_synth"].__dict__,
           "ra_col": "RA_ICRS", "de_col": "DE_ICRS",
           "extract": cat._gaia_synth_band}))
    out = cat.query_catalog(CENTER, 0.3, "R")
    assert out is not None and out.meta["catalog"] == "GaiaDR3-synth"
    assert "made without J/ApJ/867/105/refcat2" in mlog.text


def test_calibrate_reports_network_problem_not_missing_stars(tmp_path, monkeypatch):
    def unreachable(*a, **k):
        raise vizier.VizierUnreachable("I/360/syntphot",
                                       {PRIMARY: "DNS lookup failed"})

    monkeypatch.setattr(calibrate_step.cat_mod, "query_catalog", unreachable)
    ctx = SimpleNamespace(
        config=SimpleNamespace(calibrate=SimpleNamespace(
            catalog="", color_term=False, solar_colors=False)),
        store=SimpleNamespace(path=lambda rel: tmp_path / rel))
    per_frame = [{"radec": np.array([[350.7, 13.4], [350.8, 13.3]])}]
    with pytest.raises(StepError) as err:
        calibrate_step._fetch_catalog(ctx, per_frame, "R")
    msg = str(err.value)
    assert "Vizier could not be reached" in msg
    assert "DNS lookup failed" in msg
    assert vizier.ENV_VAR in msg
    assert not (tmp_path / "calib/cache").exists()      # nothing cached
