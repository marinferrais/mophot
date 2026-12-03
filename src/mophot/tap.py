"""Gaia archive access over TAP, with service fallback.

The Gaia catalogs live in the ESA Gaia archive and its partner data centres
independently of Vizier, so they stay reachable when every Vizier server is
down (2026-11/12 CDS outage), and Gaia DR4 is served there only (from
2026-12-02). :func:`query` runs one ADQL query as an *asynchronous* TAP job
(AIP refuses synchronous queries; async also has no small row cap) on the
first service that answers, moving on when a service cannot be reached or is
overloaded: connection errors and timeouts, HTTP 5xx, 404/408 and 429 (rate
limiting; the ESA archive answered nothing but 429 on DR4 release day), and
a full job queue whatever its status (:data:`QUEUE_FULL`: Gaia@AIP says so
with an HTTP 400). A service that failed is skipped for ``DEAD_TTL_S``
seconds. Errors in the query itself (bad ADQL, unknown table) are raised as
they are, not taken for an outage.

Like :mod:`mophot.vizier`, which service answers does not change the
science and lives outside the night config (no config hash change).

Logging in. Each archive gives anonymous users one shared job queue, which
can stay full for days (after DR4's release, 2026-12). With an account you
get your own: when :func:`credentials` finds some for a service (environment
variables :data:`ENV`, else ``~/.netrc`` by host name), its jobs run logged
in - the ESA archive through its form login (a session cookie, as
``astroquery.gaia`` does), Gaia@AIP with the account's API token. Credentials
go to their own archive only and never into the night config or the logs; a
refused login or token is warned about and the query runs anonymously.

The TAP client is pyvo, which astroquery already depends on.
"""

from __future__ import annotations

import os
import time

from .logs import logger

log = logger.getChild("tap")

ESA = "https://gea.esac.esa.int/tap-server/tap"     # ESA Gaia archive (DR3, DR4)
AIP = "https://gaia.aip.de/tap"                      # Gaia@AIP partner centre (DR3)

DEAD_TTL_S = 600.0
JOB_TIMEOUT_S = 180.0      # one cone of synthetic photometry takes seconds
POLL_S = 1.0
UNAVAILABLE_STATUS = {404, 408, 429}
# A full job queue means "busy", not "bad query", but only the answer's body
# says so: the ESA archive gives HTTP 429 "User (anonymous) has reached the
# maximum number of jobs allowed per user in the queue (50)", Gaia@AIP an
# HTTP 400 VOTable "Too many active jobs". Anonymous users share one queue
# on both, which other people's jobs filled for days after DR4's release
# (2026-12-03), so the 400 read as a rejected query and calibrate reported
# "no reference catalog with >= 3 stars".
QUEUE_FULL = ("too many active jobs", "maximum number of jobs")

_dead: dict[str, tuple[float, str]] = {}   # service -> (monotonic time, reason)
_noted: set[tuple[str, str]] = set()       # (label, service) already logged

# How each service takes a login: "password" = the ESA archive's form login
# (POST user name + password to <service>/../login, keep the session cookie);
# "token" = a Daiquiri API token sent as "Authorization: Token <key>".
LOGIN = {ESA: "password", AIP: "token"}
# Environment variables (user, secret) per service; they win over ~/.netrc.
ENV = {ESA: ("MOPHOT_GAIA_ESA_USER", "MOPHOT_GAIA_ESA_PASSWORD"),
       AIP: (None, "MOPHOT_GAIA_AIP_TOKEN")}
LOGIN_TIMEOUT_S = 30.0
_sessions: dict = {}   # service -> logged-in requests.Session, or None = anonymous


class TapUnreachable(RuntimeError):
    """No TAP service could be reached for a query; ``errors`` maps each
    service tried (or skipped as recently failed) to a short reason."""

    def __init__(self, label: str, errors: dict[str, str]):
        self.label = label
        self.errors = dict(errors)
        detail = "; ".join(f"{s}: {e}" for s, e in self.errors.items())
        super().__init__(f"no TAP service reachable for {label} ({detail})")


def reset() -> None:
    """Forget recently failed services and logins (tests; a new run in one
    process)."""
    _dead.clear()
    _noted.clear()
    _sessions.clear()


def host(url: str) -> str:
    """``https://gea.esac.esa.int/tap-server/tap`` -> ``gea.esac.esa.int``."""
    return url.split("://", 1)[-1].split("/", 1)[0]


def _status(exc: BaseException):
    """HTTP status behind a requests or pyvo error, or None."""
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None):
        return int(resp.status_code)
    code = getattr(exc, "code", None)         # pyvo DALServiceError
    return int(code) if isinstance(code, int) and code > 0 else None


def _queue_full(exc: BaseException) -> bool:
    """True when the error (its message, or the body of the HTTP answer
    behind it) says the service's job queue is full."""
    texts = [str(exc)]
    for e in (exc, getattr(exc, "cause", None)):
        resp = getattr(e, "response", None)
        if resp is not None:
            try:
                texts.append(str(resp.text)[:4000])
            except Exception:
                pass
    text = " ".join(texts).lower()
    return any(key in text for key in QUEUE_FULL)


def is_network_error(exc: BaseException) -> bool:
    """True when `exc` means the service could not be reached or is not
    serving (DNS, connect, timeout, 5xx, 404/408/429, a full job queue), as
    opposed to a rejected query. Works across pyvo versions: classifies by
    HTTP status, answer text and the underlying ``cause``, not by
    pyvo-version-specific subclasses."""
    import requests

    if isinstance(exc, (requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                        ConnectionError, TimeoutError)):
        return True
    if _queue_full(exc):
        return True
    status = _status(exc)
    if status is not None:
        return status >= 500 or status in UNAVAILABLE_STATUS
    cause = getattr(exc, "cause", None)
    return cause is not None and cause is not exc and is_network_error(cause)


def _short(exc: BaseException) -> str:
    status = _status(exc)
    if _queue_full(exc):
        return f"HTTP {status} (job queue full)" if status else "job queue full"
    if status == 429:
        return "HTTP 429 (rate limited)"
    if status is not None:
        return f"HTTP {status} (service unavailable)"
    msg = str(exc)
    for key in ("Failed to resolve", "Connection refused", "timed out",
                "Network is unreachable"):
        if key in msg:
            return key.lower() if key != "Failed to resolve" else "DNS lookup failed"
    msg = msg.splitlines()[0] if msg else type(exc).__name__
    return f"{type(exc).__name__}: {msg[:120]}"


def _is_dead(url: str) -> bool:
    entry = _dead.get(url)
    if entry is None:
        return False
    if time.monotonic() - entry[0] > DEAD_TTL_S:
        del _dead[url]
        return False
    return True


def credentials(url: str):
    """``(user, secret)`` for the TAP service `url`, or None: from the
    :data:`ENV` variables, else from the netrc file (``$NETRC``, default
    ``~/.netrc``) entry of the service's host. The secret is a password (ESA
    archive) or an API token (Gaia@AIP; any or no user name)."""
    import netrc

    user_var, secret_var = ENV.get(url, (None, None))
    secret = os.environ.get(secret_var, "") if secret_var else ""
    if secret:
        return (os.environ.get(user_var, "") if user_var else ""), secret
    path = os.environ.get("NETRC") or None
    try:
        entry = netrc.netrc(path).authenticators(host(url))
    except OSError:                     # no netrc file
        return None
    except netrc.NetrcParseError as exc:  # also: ~/.netrc readable by others
        log.warning("not reading %s for the Gaia archive logins: %s",
                    path or "~/.netrc", exc)
        return None
    if entry and entry[2]:
        return entry[0] or "", entry[2]
    return None


def _login(url: str, user: str, secret: str):
    """A requests Session logged in to `url`, or None (warned) when the
    login is refused or cannot be made."""
    import requests

    session = requests.Session()
    if LOGIN.get(url) == "token":       # checked by the service on first use
        session.headers["Authorization"] = f"Token {secret}"
        log.info("TAP service %s: using your API token", host(url))
        return session
    if not user:
        log.warning("TAP service %s: a password but no user name; asking "
                    "anonymously", host(url))
        return None
    login_url = url.rsplit("/", 1)[0] + "/login"
    try:
        resp = session.post(login_url, data={"username": user, "password": secret},
                            timeout=LOGIN_TIMEOUT_S)
    except requests.exceptions.RequestException as exc:
        log.warning("TAP service %s: login failed (%s); asking anonymously",
                    host(url), _short(exc))
        return None
    if resp.status_code != 200:
        why = " - wrong user name or password?" if resp.status_code == 401 else ""
        log.warning("TAP service %s: login as %s refused (HTTP %d%s); asking "
                    "anonymously", host(url), user, resp.status_code, why)
        return None
    log.info("TAP service %s: logged in as %s", host(url), user)
    return session


def _session(url: str):
    """The logged-in session for `url` (made once per process), or None to
    ask anonymously (no credentials, or the login failed)."""
    if url not in _sessions:
        cred = credentials(url) if url in LOGIN else None
        _sessions[url] = _login(url, *cred) if cred else None
    return _sessions[url]


def logged_in(url: str) -> bool:
    """True when jobs on `url` run under your account."""
    return _session(url) is not None


def _run(url: str, adql: str, timeout: float):
    """:func:`_run_job`, logged in when :func:`_session` has a login. A
    login the service refuses (HTTP 401/403: wrong or revoked token, expired
    session) is dropped with a warning and the job asked anonymously."""
    session = _session(url)
    if session is None:
        return _run_job(url, adql, timeout)
    try:
        return _run_job(url, adql, timeout, session=session)
    except Exception as exc:
        if _status(exc) not in (401, 403):
            raise
        log.warning("TAP service %s refused your credentials (%s); asking "
                    "anonymously", host(url), _short(exc))
        _sessions[url] = None
        return _run_job(url, adql, timeout)


def login_hint(hosts) -> str:
    """For an error message: the archives among `hosts` (host names) that
    were asked anonymously, and how to log in; "" when there are none."""
    anon = [host(u) for u in LOGIN if host(u) in set(hosts) and not logged_in(u)]
    if not anon:
        return ""
    return (f"Asked {', '.join(anon)} anonymously: anonymous users share one "
            f"job queue there, an account gives you your own (see 'Gaia "
            f"archive accounts' in docs/guide.md)")


def _run_job(url: str, adql: str, timeout: float, session=None):
    """One async TAP job on `url` (with a logged-in requests `session`, if
    given); returns an astropy Table. Polls the phase itself (pyvo's
    wait/timeout API differs between versions)."""
    import pyvo

    service = (pyvo.dal.TAPService(url) if session is None
               else pyvo.dal.TAPService(url, session=session))
    job = service.submit_job(adql, language="ADQL")
    try:
        job.run()
        deadline = time.monotonic() + timeout
        while job.phase not in ("COMPLETED", "ERROR", "ABORTED"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"TAP job timed out after {timeout:.0f} s")
            time.sleep(POLL_S)
        job.raise_if_error()                  # DALQueryError: the query is bad
        return job.fetch_result().to_table()
    finally:
        try:
            job.delete()
        except Exception:
            pass


def query(label: str, services, adql: str, timeout: float | None = None):
    """Run `adql` on the first of `services` (TAP base URLs) that answers and
    return its astropy Table (possibly empty). Raises :class:`TapUnreachable`
    when none could be reached; query errors propagate unchanged. `label`
    names the catalog in log messages and the exception; `timeout` (s) caps
    each job (default :data:`JOB_TIMEOUT_S`)."""
    timeout = JOB_TIMEOUT_S if timeout is None else float(timeout)
    order = list(dict.fromkeys(services))
    errors = {host(s): _dead[s][1] + " (recently failed)" for s in order if _is_dead(s)}
    live = [s for s in order if not _is_dead(s)]
    for url in live:
        try:
            table = _run(url, adql, timeout)
        except Exception as exc:
            if not is_network_error(exc):
                raise
            reason = _short(exc)
            _dead[url] = (time.monotonic(), reason)
            errors[host(url)] = reason
            log.warning("TAP service %s unreachable (%s)%s", host(url), reason,
                        "; trying the next one" if url != live[-1] else "")
            continue
        if (label, url) not in _noted:
            _noted.add((label, url))
            log.info("%s served by the TAP service %s", label, host(url))
        return table
    raise TapUnreachable(label, errors)
