"""Gaia archive (TAP) access and the Gaia-synth fallback, offline."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import pyvo
import requests
from astropy.coordinates import SkyCoord
from astropy.table import MaskedColumn, Table

from mophot import tap, vizier
from mophot.calib import catalogs as cat

_REAL_RUN_JOB = tap._run_job          # conftest swaps in an offline stub per test
CENTER = SkyCoord(6.274, 18.840, unit="deg")        # 2P, TRAPPIST-North 2026-10-11
ESA, AIP = tap.ESA, tap.AIP


def _archive_rows():
    """Four GSPC rows as the Gaia archive returns them (lower-case archive
    names): flags 1, 1, 0 (extrapolated) and NULL."""
    r = np.array([14.0, 15.0, 16.0, 17.0])
    flux = 10 ** (-0.4 * (r - 25.0))
    t = Table({"ra": [6.27, 6.28, 6.29, 6.30], "dec": [18.84] * 4,
               "r_jkc_mag": r, "r_jkc_flux": flux, "r_jkc_flux_error": flux / 200,
               "r_jkc_flag": MaskedColumn([1, 1, 0, 0], mask=[False, False, False, True]),
               "g_sdss_mag": r + 0.5, "r_sdss_mag": r + 0.2,
               "dist": [0.0, 0.01, 0.02, 0.03]})
    return t


class _FakeJob:
    def __init__(self, what):
        self.what = what
        self.deleted = False

    def run(self):
        return self

    @property
    def phase(self):
        return {"hang": "EXECUTING", "error": "ERROR"}.get(self.what, "COMPLETED")

    def raise_if_error(self):
        if self.phase == "ERROR":
            raise pyvo.dal.DALQueryError("Table 'gaiadr4.synthetic_photometry_gspc' "
                                         "does not exist")

    def fetch_result(self):
        rows = _archive_rows() if self.what == "rows" else _archive_rows()[:0]
        return SimpleNamespace(to_table=lambda: rows)

    def delete(self):
        self.deleted = True


def _http_error(url, status, body):
    """pyvo's error for an HTTP answer, as raised on submit (cause = the
    requests HTTPError carrying the response)."""
    resp = requests.Response()
    resp.status_code, resp.url = status, url + "/async"
    resp._content = body.encode()
    resp.headers["content-type"] = "application/xml; charset=utf-8"
    err = requests.exceptions.HTTPError(f"{status} Client Error for url: {resp.url}",
                                        response=resp)
    return pyvo.dal.DALServiceError.from_except(err, url)


# the archives' own words, 2026-12-03 (shared anonymous queues full)
AIP_BUSY = ('<VOTABLE><RESOURCE type="results"><INFO name="QUERY_STATUS" value="ERROR">'
            'QUERY: Too many active jobs. Please abort some of your active jobs or wait '
            'until they are completed.</INFO></RESOURCE></VOTABLE>')
ESA_BUSY = ("<html><body><h1>SERVICE ERROR - 429</h1><li><b>Message: </b>User (anonymous) "
            "has reached the maximum number of jobs allowed per user in the queue (50). "
            "Please wait until this queue gets released.</li></body></html>")


class _FakeService:
    """Per-URL behaviour: 'rows' | 'empty' | '429' | '504' | 'dns' | 'hang' |
    'error' | 'busy400' (AIP's full queue) | 'busy429' (ESA's) | 'bad400'."""

    behaviour: dict = {}
    calls: list = []
    jobs: list = []
    sessions: list = []          # (host, session) of every service built

    def __init__(self, url, session=None):
        self.url, self.session = url, session
        _FakeService.sessions.append((tap.host(url), session))

    def submit_job(self, adql, language="ADQL"):
        what = _FakeService.behaviour.get(self.url, "rows")
        _FakeService.calls.append((tap.host(self.url), adql))
        if what == "403-if-logged-in":   # a wrong or revoked API token
            if self.session is not None:
                raise pyvo.dal.DALServiceError("Invalid token.", 403, None, self.url)
            what = "rows"
        if what in ("429", "504"):
            raise pyvo.dal.DALServiceError(f"HTTP {what}", int(what), None, self.url)
        if what == "busy400":
            raise _http_error(self.url, 400, AIP_BUSY)
        if what == "busy429":
            raise _http_error(self.url, 429, ESA_BUSY)
        if what == "bad400":
            raise _http_error(self.url, 400, "<VOTABLE><INFO name='QUERY_STATUS' "
                              "value='ERROR'>Unknown column 'rmag'</INFO></VOTABLE>")
        if what == "dns":
            raise pyvo.dal.DALServiceError.from_except(
                requests.exceptions.ConnectionError(
                    "Failed to resolve 'gea.esac.esa.int'"), self.url)
        job = _FakeJob(what)
        _FakeService.jobs.append(job)
        return job


@pytest.fixture(autouse=True)
def fake_tap(monkeypatch):
    monkeypatch.setattr(tap, "_run_job", _REAL_RUN_JOB)
    monkeypatch.setattr(pyvo.dal, "TAPService", _FakeService)
    monkeypatch.setattr(tap, "POLL_S", 0.0)
    _FakeService.behaviour, _FakeService.calls, _FakeService.jobs = {}, [], []
    _FakeService.sessions = []
    tap.reset()
    yield
    tap.reset()


@pytest.fixture
def vizier_down(monkeypatch):
    def unreachable(catalog, *a, **k):
        raise vizier.VizierUnreachable(catalog, {"vizier.cds.unistra.fr": "HTTP 404"})
    monkeypatch.setattr(vizier, "query_region", unreachable)


@pytest.fixture
def mlog(caplog):
    lg = logging.getLogger("mophot")
    lg.addHandler(caplog.handler)
    old = lg.level
    lg.setLevel(logging.INFO)
    yield caplog
    lg.setLevel(old)
    lg.removeHandler(caplog.handler)


def _one(key, band="R"):
    return cat._query_one(cat.CATALOGS[key], CENTER, 0.3, band, mag_limit=20.0,
                          max_err=0.05, row_limit=500, color_bands=None)


# --- the query -------------------------------------------------------------------

def test_gspc_query_joins_positions_cone_and_sorts_by_distance():
    adql = cat.CATALOGS["gaia4_synth"].tap_query(CENTER, 0.3, 500)
    assert "FROM gaiadr4.synthetic_photometry_gspc AS s" in adql
    assert "JOIN gaiadr4.gaia_source AS g ON g.source_id = s.source_id" in adql
    assert "CIRCLE('ICRS', 6.2740000, 18.8400000, 0.3000000)" in adql
    assert adql.startswith("SELECT TOP 500 g.ra, g.dec, ")
    assert "s.r_jkc_flag" in adql and adql.endswith("ORDER BY dist")
    assert "gaiadr3." in cat.CATALOGS["gaia_synth"].tap_query(CENTER, 0.3, 0)
    assert "TOP" not in cat.CATALOGS["gaia_synth"].tap_query(CENTER, 0.3, 0)


def test_archive_columns_map_onto_the_vizier_ones():
    """Same extractor for both sources: every Vizier I/360 column requested
    has an archive counterpart."""
    spec = cat.CATALOGS["gaia_synth"]
    assert sorted(spec.tap_columns.values()) == sorted(spec.columns)
    assert spec.tap_columns["r_jkc_flag"] == "RFlag"
    assert spec.tap_columns["r_sdss_mag"] == "rmag"


# --- Gaia DR4: archive only ----------------------------------------------------------

def test_dr4_is_read_from_the_esa_archive_keeping_validated_stars(monkeypatch):
    monkeypatch.setattr(vizier, "query_region",
                        lambda *a, **k: pytest.fail("DR4 is not on Vizier"))
    out = _one("gaia4_synth")
    assert [h for h, _ in _FakeService.calls] == ["gea.esac.esa.int"]
    assert out.meta["catalog"] == "GaiaDR4-synth"
    assert list(out["mag"]) == [14.0, 15.0]          # flag 0 and NULL dropped
    assert out["mag_err"][0] == pytest.approx(1.0857 / 200)
    assert all(j.deleted for j in _FakeService.jobs)  # no jobs left on the server


def test_dr4_is_opt_in_and_resolvable():
    for name in ("gaia4", "GaiaDR4", "gaiadr4-synth", "GaiaDR4-synth"):
        assert cat.resolve_catalog_key(name) == "gaia4_synth"
    assert cat.resolve_catalog_key("gaia") == "gaia_synth"     # still DR3
    assert "gaia4_synth" not in cat.DEFAULT_HIERARCHY


# --- Gaia DR3: Vizier first, archives when Vizier is down -----------------------------

def test_dr3_uses_vizier_when_it_answers(monkeypatch):
    vt = Table({"RA_ICRS": [6.27], "DE_ICRS": [18.84], "Rmag": [15.0],
                "FR": [100.0], "e_FR": [0.5], "RFlag": [1]})
    monkeypatch.setattr(vizier, "query_region", lambda *a, **k: [vt])
    out = _one("gaia_synth")
    assert len(out) == 1 and _FakeService.calls == []


def test_dr3_empty_vizier_answer_is_final(monkeypatch):
    monkeypatch.setattr(vizier, "query_region", lambda *a, **k: [])
    assert _one("gaia_synth") is None
    assert _FakeService.calls == []


def test_dr3_falls_back_to_the_esa_archive_when_vizier_is_down(vizier_down, mlog):
    out = _one("gaia_synth")
    assert out.meta["catalog"] == "GaiaDR3-synth" and len(out) == 2
    assert [h for h, _ in _FakeService.calls] == ["gea.esac.esa.int"]
    assert "gaiadr3.synthetic_photometry_gspc" in _FakeService.calls[0][1]
    assert "no Vizier server answered; asking gea.esac.esa.int, gaia.aip.de" in mlog.text
    assert "served by the TAP service gea.esac.esa.int" in mlog.text


def test_rate_limited_esa_falls_back_to_aip_and_is_skipped_afterwards(vizier_down):
    """2026-12-02, DR4 release day: the ESA archive answered only HTTP 429."""
    _FakeService.behaviour = {ESA: "429"}
    assert len(_one("gaia_synth")) == 2
    assert len(_one("gaia_synth")) == 2
    assert [h for h, _ in _FakeService.calls] == ["gea.esac.esa.int", "gaia.aip.de",
                                                  "gaia.aip.de"]
    assert tap._dead[ESA][1] == "HTTP 429 (rate limited)"


def test_hung_job_times_out_and_falls_back(vizier_down, monkeypatch):
    monkeypatch.setattr(tap, "JOB_TIMEOUT_S", 0.0)
    _FakeService.behaviour = {ESA: "hang"}
    assert len(_one("gaia_synth")) == 2
    assert "timed out" in tap._dead[ESA][1]
    assert all(j.deleted for j in _FakeService.jobs)


def test_full_job_queues_are_busy_services_not_bad_queries(vizier_down):
    """2026-12-03: both archives' shared anonymous queues were full; ESA said
    so with a 429, Gaia@AIP with an HTTP 400. That is a busy service: the
    catalog is reported unreachable, never "no reference catalog with >= 3
    stars"."""
    _FakeService.behaviour = {ESA: "busy429", AIP: "busy400"}
    with pytest.raises(vizier.VizierUnreachable) as err:
        _one("gaia_synth")
    assert err.value.errors["gea.esac.esa.int"] == "HTTP 429 (job queue full)"
    assert err.value.errors["gaia.aip.de"] == "HTTP 400 (job queue full)"
    assert AIP in tap._dead


def test_full_aip_queue_moves_on_to_the_next_service():
    _FakeService.behaviour = {AIP: "busy400"}
    assert len(tap.query("x", [AIP, ESA], "SELECT 1")) == 4
    assert [h for h, _ in _FakeService.calls] == ["gaia.aip.de", "gea.esac.esa.int"]


def test_other_http_400_is_still_a_rejected_query():
    _FakeService.behaviour = {AIP: "bad400"}
    with pytest.raises(pyvo.dal.DALServiceError):
        tap.query("x", [AIP, ESA], "SELECT 1")
    assert AIP not in tap._dead
    assert [h for h, _ in _FakeService.calls] == ["gaia.aip.de"]


def test_everything_down_is_unreachable_naming_vizier_and_archives(vizier_down):
    _FakeService.behaviour = {ESA: "429", AIP: "504"}
    with pytest.raises(vizier.VizierUnreachable) as err:
        _one("gaia_synth")
    assert set(err.value.errors) == {"vizier.cds.unistra.fr", "gea.esac.esa.int",
                                     "gaia.aip.de"}
    assert err.value.catalog == "I/360/syntphot"
    with pytest.raises(vizier.VizierUnreachable) as err4:      # DR4: archive only
        _one("gaia4_synth")
    assert err4.value.catalog == "GaiaDR4-synth"


def test_dns_failure_is_an_outage(vizier_down):
    _FakeService.behaviour = {ESA: "dns", AIP: "dns"}
    with pytest.raises(vizier.VizierUnreachable) as err:
        _one("gaia_synth")
    assert err.value.errors["gea.esac.esa.int"] == "DNS lookup failed"


def test_query_error_is_not_mistaken_for_an_outage(vizier_down, mlog):
    """A rejected query (unknown table, bad ADQL) is a bug to surface, not a
    reason to try the next service or to report the network down."""
    _FakeService.behaviour = {ESA: "error"}
    with pytest.raises(pyvo.dal.DALQueryError):
        tap.query("x", [ESA, AIP], "SELECT 1")
    assert ESA not in tap._dead
    assert [h for h, _ in _FakeService.calls] == ["gea.esac.esa.int"]
    assert _one("gaia4_synth") is None                  # logged and skipped
    assert "GaiaDR4-synth query failed" in mlog.text


def test_empty_archive_answer_means_no_stars(vizier_down):
    _FakeService.behaviour = {ESA: "empty"}
    assert _one("gaia_synth") is None
    assert [h for h, _ in _FakeService.calls] == ["gea.esac.esa.int"]


def test_hierarchy_counts_gaia_from_the_archive_when_vizier_is_down(vizier_down):
    """With every Vizier server down, query_catalog still has Gaia DR3 (from
    the archive) instead of failing on the Vizier-only catalogs."""
    out = cat.query_catalog(CENTER, 0.3, "R", min_stars=1)
    assert out.meta["catalog"] == "GaiaDR3-synth"


# --- error classification --------------------------------------------------------------

def test_network_error_classification():
    def dal(code):
        return pyvo.dal.DALServiceError("x", code, None, ESA)
    for code in (429, 500, 502, 503, 504, 404, 408):
        assert tap.is_network_error(dal(code)), code
    for code in (400, 401, 403):
        assert not tap.is_network_error(dal(code)), code
    assert tap.is_network_error(TimeoutError())
    assert tap.is_network_error(requests.exceptions.ConnectTimeout())
    assert tap.is_network_error(pyvo.dal.DALServiceError.from_except(
        requests.exceptions.ConnectionError("refused"), ESA))
    assert not tap.is_network_error(pyvo.dal.DALQueryError("no such table"))
    assert not tap.is_network_error(KeyError("x"))


# --- logging in (own job queue instead of the shared anonymous one) -----------------

SECRET = "s3cret-pw"


@pytest.fixture
def esa_login(monkeypatch):
    """Fake ESA form login: records (url, data); answers `status` (200 = ok)."""
    rec = SimpleNamespace(calls=[], status=200)

    def post(self, url, data=None, timeout=None, **kw):
        rec.calls.append((url, dict(data or {})))
        return SimpleNamespace(status_code=rec.status)

    monkeypatch.setattr(requests.Session, "post", post)
    return rec


def _netrc(tmp_path, monkeypatch, text):
    path = tmp_path / "netrc"
    path.write_text(text)
    path.chmod(0o600)
    monkeypatch.setenv("NETRC", str(path))


def test_without_credentials_jobs_run_anonymously(vizier_down, esa_login):
    assert len(_one("gaia_synth")) == 2
    assert _FakeService.sessions == [("gea.esac.esa.int", None)]
    assert esa_login.calls == [] and not tap.logged_in(ESA)


def test_esa_login_from_netrc(tmp_path, monkeypatch, vizier_down, esa_login, mlog):
    _netrc(tmp_path, monkeypatch, f"machine gea.esac.esa.int login alice password {SECRET}\n")
    assert len(_one("gaia_synth")) == 2
    assert len(_one("gaia_synth")) == 2                  # one login per process
    assert esa_login.calls == [("https://gea.esac.esa.int/tap-server/login",
                                {"username": "alice", "password": SECRET})]
    assert all(s is tap._sessions[ESA] is not None for _, s in _FakeService.sessions)
    assert "logged in as alice" in mlog.text and SECRET not in mlog.text


def test_credentials_go_to_their_own_archive_only(tmp_path, monkeypatch):
    _netrc(tmp_path, monkeypatch, f"machine gea.esac.esa.int login alice password {SECRET}\n")
    assert tap.credentials(ESA) == ("alice", SECRET)
    assert tap.credentials(AIP) is None
    assert tap.credentials("https://example.org/tap") is None


def test_environment_wins_over_netrc(tmp_path, monkeypatch):
    _netrc(tmp_path, monkeypatch, "machine gea.esac.esa.int login alice password a\n"
                                  "machine gaia.aip.de password netrc-token\n")
    monkeypatch.setenv("MOPHOT_GAIA_ESA_USER", "bob")
    monkeypatch.setenv("MOPHOT_GAIA_ESA_PASSWORD", "b")
    monkeypatch.setenv("MOPHOT_GAIA_AIP_TOKEN", "env-token")
    assert tap.credentials(ESA) == ("bob", "b")
    assert tap.credentials(AIP) == ("", "env-token")


def test_aip_token_is_sent_as_authorization_header(monkeypatch, vizier_down, esa_login):
    monkeypatch.setenv("MOPHOT_GAIA_AIP_TOKEN", "abc123")
    _FakeService.behaviour = {ESA: "429"}
    assert len(_one("gaia_synth")) == 2
    (h1, s1), (h2, s2) = _FakeService.sessions
    assert (h1, s1) == ("gea.esac.esa.int", None)        # no ESA credentials
    assert h2 == "gaia.aip.de" and s2.headers["Authorization"] == "Token abc123"
    assert esa_login.calls == []                         # a token needs no login


def test_refused_login_is_warned_and_the_job_runs_anonymously(
        tmp_path, monkeypatch, vizier_down, esa_login, mlog):
    _netrc(tmp_path, monkeypatch, f"machine gea.esac.esa.int login alice password {SECRET}\n")
    esa_login.status = 401
    assert len(_one("gaia_synth")) == 2
    assert _FakeService.sessions == [("gea.esac.esa.int", None)]
    assert "login as alice refused (HTTP 401 - wrong user name or password?)" in mlog.text
    assert SECRET not in mlog.text
    assert len(esa_login.calls) == 1                     # not retried on every query
    _one("gaia_synth")
    assert len(esa_login.calls) == 1


def test_rejected_token_falls_back_to_anonymous(monkeypatch, mlog):
    monkeypatch.setenv("MOPHOT_GAIA_AIP_TOKEN", "revoked")
    _FakeService.behaviour = {AIP: "403-if-logged-in"}
    assert len(tap.query("x", [AIP], "SELECT 1")) == 4
    assert [s is None for _, s in _FakeService.sessions] == [False, True]
    assert "gaia.aip.de refused your credentials" in mlog.text
    assert tap._sessions[AIP] is None and AIP not in tap._dead
    tap.query("x", [AIP], "SELECT 1")                   # anonymous from now on
    assert _FakeService.sessions[-1][1] is None


def test_unreadable_netrc_is_warned_not_fatal(tmp_path, monkeypatch, mlog):
    _netrc(tmp_path, monkeypatch, "garbage line\n")
    assert tap.credentials(ESA) is None
    assert "not reading" in mlog.text and "bad toplevel token" in mlog.text


def test_unreachable_error_says_which_archives_were_asked_anonymously(
        monkeypatch, tmp_path):
    from mophot.steps import calibrate as calibrate_step
    from mophot.steps.base import StepError

    errors = {"vizier.cds.unistra.fr": "HTTP 404 (service unavailable)",
              "gea.esac.esa.int": "HTTP 429 (rate limited)",
              "gaia.aip.de": "HTTP 504 (service unavailable)"}

    def unreachable(*a, **k):
        raise vizier.VizierUnreachable("I/360/syntphot", errors)

    monkeypatch.setattr(calibrate_step.cat_mod, "query_catalog", unreachable)
    ctx = SimpleNamespace(
        config=SimpleNamespace(calibrate=SimpleNamespace(
            catalog="", color_term=False, solar_colors=False)),
        store=SimpleNamespace(path=lambda rel: tmp_path / rel))
    per_frame = [{"radec": np.array([[6.27, 18.84], [6.28, 18.85]])}]
    with pytest.raises(StepError) as err:
        calibrate_step._fetch_catalog(ctx, per_frame, "R")
    msg = str(err.value)
    assert "Asked gea.esac.esa.int, gaia.aip.de anonymously" in msg
    assert "Gaia archive accounts" in msg
    monkeypatch.setenv("MOPHOT_GAIA_AIP_TOKEN", "abc123")   # AIP logged in
    tap.reset()
    assert tap.login_hint(errors).startswith("Asked gea.esac.esa.int anonymously")
    assert tap.login_hint({"vizier.cds.unistra.fr": "x"}) == ""
