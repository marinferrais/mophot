"""Vizier access with automatic mirror fallback.

Every Vizier query in mophot (reference catalogs, AAVSO VSX) goes through
:func:`query_region`, which tries a list of Vizier servers in order and moves
on to the next one when a server cannot be *reached* or is not serving
Vizier (DNS failure, refused connection, timeout, HTTP 5xx, and HTTP 404 /
408 / 429 - an outage page: in 2026-11 vizier.cds.unistra.fr first stopped
resolving, then answered every query with a 404 "Page unavailable"). A server that failed is skipped for
``DEAD_TTL_S`` seconds so a run with many catalog cones does not pay the
failure on every query.

Server list, first match wins:

1. ``MOPHOT_VIZIER_SERVERS`` (comma-separated host names), if set;
2. otherwise astroquery's configured server (``[vizier] server`` in
   ``~/.astropy/config/astroquery.cfg``, default ``vizier.cds.unistra.fr``)
   followed by the built-in :data:`MIRRORS` - the CDS master and the mirrors
   CDS itself lists at https://vizier.cds.unistra.fr/ (checked 2026-12-02).

The list lives outside the night config on purpose: which server answers
does not change the science, so it must not change a step's config hash
(that would re-run calibrate on every finished night).

An unreachable network is reported as :class:`VizierUnreachable`, never as
an empty result, so callers can tell "no stars in this field" from "could
not ask". An answer with *no rows* is trusted only from the CDS master
(:data:`CANONICAL`), which carries every catalog, or when every server on
the list answered and all were empty. An empty answer from a mirror is
double-checked on the remaining servers, because mirrors do not carry every
catalog (vizier.cfa.harvard.edu has no ATLAS RefCat2, for instance) - this
holds even when a mirror is configured first; and when the only answers are
empty ones from mirrors while other servers could not be reached, the query
is reported unreachable (2026-12-02: with CDS down and IUCAA timing out,
CfA's "no rows" for RefCat2 and APASS9 read as "no stars in this field").
"""

from __future__ import annotations

import os
import time

from .logs import logger

log = logger.getChild("vizier")

# the CDS master, then the mirrors CDS lists (https://vizier.cds.unistra.fr/,
# 2026-12-02), tried after the configured primary server. IDIA comes first:
# it served APASS9 during the 2026-11/12 CDS outage, while CfA lacks ATLAS
# RefCat2 and APASS9. vizier.iucaa.in, an earlier entry here, is not listed
# by CDS (add it via MOPHOT_VIZIER_SERVERS).
MIRRORS = ("vizier.cds.unistra.fr", "vizier.idia.ac.za", "vizier.cfa.harvard.edu",
           "vizier.nao.ac.jp", "vizier.china-vo.org")
CANONICAL = "vizier.cds.unistra.fr"     # the master: its empty answer is final
ENV_VAR = "MOPHOT_VIZIER_SERVERS"
DEAD_TTL_S = 600.0

_dead: dict[str, tuple[float, str]] = {}   # server -> (monotonic time, reason)
_noted: set[tuple[str, str]] = set()       # (catalog, server) already logged


class VizierUnreachable(RuntimeError):
    """No Vizier server could be reached for a query.

    ``errors`` maps each server tried (or skipped as recently failed) to a
    short reason."""

    def __init__(self, catalog: str, errors: dict[str, str]):
        self.catalog = catalog
        self.errors = dict(errors)
        detail = "; ".join(f"{s}: {e}" for s, e in self.errors.items())
        super().__init__(f"no Vizier server reachable for {catalog} ({detail})")


def servers() -> list[str]:
    """The ordered, de-duplicated server list (see module docstring)."""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        cand = [s.strip() for s in env.split(",")]
    else:
        try:
            from astroquery.vizier import conf
            primary = conf.server
        except Exception:
            primary = MIRRORS[0]
        cand = [str(primary), *MIRRORS]
    out: list[str] = []
    for s in cand:
        s = s.removeprefix("https://").removeprefix("http://").rstrip("/")
        if s and s not in out:
            out.append(s)
    return out


def reset() -> None:
    """Forget recently failed servers (tests; a new run in one process)."""
    _dead.clear()
    _noted.clear()


# HTTP statuses meaning "service not available here", not "bad query": the
# Vizier query endpoints never 404 a valid request (an unknown catalog gives
# an empty VOTable), so a 404 is an outage/maintenance page
UNAVAILABLE_STATUS = {404, 408, 429}


def is_network_error(exc: BaseException) -> bool:
    """True for failures to *reach* a working Vizier service (DNS, connect,
    timeout, 5xx, outage-page 404 ...), as opposed to a bad query or a
    parsing error."""
    import requests

    if isinstance(exc, (requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                        ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, requests.exceptions.HTTPError):
        resp = getattr(exc, "response", None)
        return resp is not None and (resp.status_code >= 500
                                     or resp.status_code in UNAVAILABLE_STATUS)
    return False


def _short(exc: BaseException) -> str:
    """A one-line reason; urllib3's resolution errors are very verbose."""
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None):
        return f"HTTP {resp.status_code} (service unavailable)"
    msg = str(exc)
    for key in ("Failed to resolve", "Connection refused", "timed out",
                "Network is unreachable"):
        if key in msg:
            return key.lower() if key != "Failed to resolve" else "DNS lookup failed"
    msg = msg.splitlines()[0] if msg else type(exc).__name__
    return f"{type(exc).__name__}: {msg[:120]}"


def _is_dead(server: str) -> bool:
    entry = _dead.get(server)
    if entry is None:
        return False
    if time.monotonic() - entry[0] > DEAD_TTL_S:
        del _dead[server]
        return False
    return True


def query_region(catalog: str, center, radius, columns, row_limit: int):
    """``Vizier(columns, row_limit).query_region(center, radius, catalog)``
    on the first server that answers. Returns astroquery's ``TableList``
    (possibly empty) or raises :class:`VizierUnreachable`."""
    from astroquery.vizier import Vizier

    order = servers()
    errors = {s: _dead[s][1] + " (recently failed)" for s in order if _is_dead(s)}
    live = [s for s in order if s not in errors]
    empty = None              # first empty answer, returned if nobody has rows
    answered: list[str] = []
    for srv in live:
        viz = Vizier(columns=list(columns), row_limit=row_limit)
        viz.VIZIER_SERVER = srv
        try:
            res = viz.query_region(center, radius=radius, catalog=catalog)
        except Exception as exc:
            if not is_network_error(exc):
                raise
            reason = _short(exc)
            _dead[srv] = (time.monotonic(), reason)
            errors[srv] = reason
            log.warning("Vizier server %s unreachable (%s)%s", srv, reason,
                        "; trying the next mirror" if srv != live[-1] else "")
            continue
        answered.append(srv)
        if len(res):
            if srv != order[0] and (catalog, srv) not in _noted:
                _noted.add((catalog, srv))
                log.info("Vizier: %s served by mirror %s", catalog, srv)
            return res
        if empty is None:
            empty = res
        if srv == CANONICAL:  # the master carries every catalog: trust it
            return res
        if (catalog, srv) not in _noted:
            _noted.add((catalog, srv))
            log.info("Vizier mirror %s returned no rows for %s (not every "
                     "mirror carries every catalog)", srv, catalog)
    if answered and not errors:   # everyone answered, all empty: no rows here
        return empty
    if answered:                  # only mirrors answered (empty), others down
        errors.update({s: "no rows (a mirror may not carry this catalog)"
                       for s in answered})
    raise VizierUnreachable(catalog, errors)
