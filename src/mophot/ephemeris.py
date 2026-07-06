"""Target track from JPL Horizons ephemerides, with an on-disk cache.

Port of ``phot_diff.ephemeris`` (DESIGN.md §2, §4.2): target resolution
(asteroid vs comet, optional ``rocks`` name resolution), chunked Horizons
queries realigned to the frame times, sky->pixel projection and bounded
centroid refinement. New here: ``cache_dir`` persists each query to ECSV so
re-runs are offline (and iterating on the track step no longer re-queries
Horizons every time).

Observatory resolution moved to ``registry.resolve_observatory`` (it is
registry + header logic owned by the ingest step, §4.1).

Bonus-target discovery (§4.2) lives here beside the track providers:
``skybot_movers`` finds *known* solar-system objects in the field (SkyBoT
cone search, IMCCE) and ``vsx_variables`` known variable stars (AAVSO VSX
via Vizier) — both magnitude-limited and cached to disk like Horizons.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack

try:  # name resolution is optional but nice to have
    import rocks
except ImportError:  # pragma: no cover
    rocks = None


# ephemeris columns the pipeline consumes (§4.2) and therefore caches:
# position, rates (trail vectors), predicted brightness (V for asteroids,
# T/N for comets), phase angle and helio/topocentric ranges.
_CACHE_COLUMNS = ("targetname", "datetime_jd", "RA", "DEC", "RA_rate",
                  "DEC_rate", "V", "Tmag", "Nmag", "alpha", "r", "delta",
                  "airmass")


def is_comet(name):
    """True for a comet designation: periodic (``'10P'``, ``'0010P'``, ``'3D'``)
    or provisional (``'C/2023 A3'``, ``'P/2019 ...'``)."""
    s = str(name).strip()
    return bool(re.match(r"(?i)^0*\d+[PDI]\b", s) or re.match(r"(?i)^[CPDXA]/", s))


def horizons_name(eph):
    """Clean target name from a Horizons ephemerides table (drops the trailing
    parenthetical), e.g. ``'10P/Tempel 2'``."""
    try:
        return re.sub(r"\s*\(.*\)\s*$", "", str(eph["targetname"][0])).strip()
    except Exception:
        return None


def resolve_target(name):
    """Resolve a target to its Horizons id.

    Comets are returned as their designation with leading zeros stripped
    (``'0010P'`` -> ``'10P'``); asteroids are resolved via ``rocks`` when
    available.
    """
    if is_comet(name):
        return re.sub(r"^0+(?=\d)", "", str(name).strip())
    if rocks is not None:
        rid = rocks.id(name)[0]
        if rid is not None:
            return rid
    return name


def format_target_name(name):
    """Human-readable target name.

    Comets keep their designation (``'10P'``); asteroids resolve via ``rocks`` to
    ``'(44) Nysa'`` (``'(164400) 2005 GN59'`` when only a provisional designation
    exists, a bare designation if unnumbered). Falls back to the raw input.
    """
    if is_comet(name):
        return resolve_target(name)
    if rocks is None:
        return str(name)
    try:
        resolved, number = rocks.id(name)
    except Exception:
        return str(name)
    if resolved is None:
        return str(name)
    numbered = number is not None and not np.isnan(number)
    return f"({int(number)}) {resolved}" if numbered else str(resolved)


def _fetch_horizons(tid, observatory, jds, chunk_size, comet):
    """The actual network calls: chunked Horizons queries, stitched together.

    Passing hundreds of discrete epochs in one call makes the Horizons request
    too large, so the JDs are queried in chunks and vstacked. Isolated here so
    tests (and the cache) can stand in for the network.
    """
    from astroquery.jplhorizons import Horizons

    # comets need id_type='designation' and apparition/fragment disambiguation
    id_type = "designation" if comet else "smallbody"
    eph_kwargs = dict(closest_apparition=True, no_fragments=True) if comet else {}
    tables = [
        Horizons(
            id=tid,
            location=observatory,
            epochs=list(jds[k:k + chunk_size]),
            id_type=id_type,
        ).ephemerides(**eph_kwargs)
        for k in range(0, len(jds), chunk_size)
    ]
    return tables[0] if len(tables) == 1 else vstack(
        tables, metadata_conflicts="silent"
    )


def _cache_path(cache_dir, tid, observatory, jds):
    """Cache file for one (target, observatory, epoch set) query."""
    payload = json.dumps(
        ["horizons-v1", str(tid), str(observatory),
         np.round(np.asarray(jds, dtype=float), 7).tolist()]
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return Path(cache_dir) / f"horizons_{digest}.ecsv"


def query_ephemeris(target, observatory, jds, chunk_size=25, cache_dir=None):
    """Query Horizons for every exposure JD, in small batches, with caching.

    Each frame keeps its own exact epoch (no interpolation), and the returned
    rows are reordered to match ``jds`` (Horizons may sort or de-duplicate
    epochs), so element ``i`` always corresponds to frame ``i``. With
    ``cache_dir`` set, the aligned result is persisted to ECSV and re-runs
    with the same target/observatory/epochs never touch the network.

    Parameters
    ----------
    target : str
        Asteroid number / name / designation, or comet designation.
    observatory : str
        IAU observatory code.
    jds : array-like
        Observation times (Julian dates), one per frame.
    chunk_size : int, optional
        Maximum number of epochs per Horizons request.
    cache_dir : path-like, optional
        Directory for the on-disk query cache (created if missing).

    Returns
    -------
    tuple
        ``(SkyCoord, Table)`` — the target RA/Dec per frame and the aligned
        ephemeris table (one row per frame, the §4.2 columns).
    """
    jds = np.asarray(jds, dtype=float)
    tid = resolve_target(target)

    cache_file = None
    if cache_dir is not None:
        cache_file = _cache_path(cache_dir, tid, observatory, jds)
        if cache_file.exists():
            eph = Table.read(cache_file, format="ascii.ecsv")
            radec = SkyCoord(ra=eph["RA"], dec=eph["DEC"], unit=(u.deg, u.deg))
            return radec, eph

    eph_all = _fetch_horizons(tid, observatory, jds, chunk_size, is_comet(target))

    # Realign Horizons output to the input JD order (nearest epoch wins).
    eph_jd = np.asarray(eph_all["datetime_jd"], dtype=float)
    order = [int(np.argmin(np.abs(eph_jd - jd))) for jd in jds]
    eph = eph_all[order]

    keep = [c for c in _CACHE_COLUMNS if c in eph.colnames]
    eph = eph[keep]
    eph.meta = {"target": str(target), "target_id": str(tid),
                "observatory": str(observatory)}

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        eph.write(cache_file, format="ascii.ecsv", overwrite=True)

    radec = SkyCoord(ra=eph["RA"], dec=eph["DEC"], unit=(u.deg, u.deg))
    return radec, eph


def _cached_table(cache_dir, payload, fetch):
    """Generic on-disk ECSV cache for a discovery query."""
    cache_file = None
    if cache_dir is not None:
        digest = hashlib.sha1(json.dumps(payload).encode("utf-8")).hexdigest()[:12]
        cache_file = Path(cache_dir) / f"{payload[0]}_{digest}.ecsv"
        if cache_file.exists():
            return Table.read(cache_file, format="ascii.ecsv")
    out = fetch()
    if out is not None and cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        out.write(cache_file, format="ascii.ecsv", overwrite=True)
    return out


def skybot_movers(center, radius_deg, epoch_jd, observatory, maglimit=20.0,
                  cache_dir=None):
    """Known solar-system objects in the field: SkyBoT cone search (IMCCE).

    One query at a representative epoch (mid-night) — each returned object
    then gets a proper Horizons track like any configured target. Returns a
    Table (``name, ra, dec, mag``) of movers brighter than ``maglimit``,
    empty when none; the query is cached like Horizons.
    """
    payload = ["skybot-v1", round(float(center[0]), 4),
               round(float(center[1]), 4), round(float(radius_deg), 4),
               round(float(epoch_jd), 4), str(observatory), float(maglimit)]

    def fetch():
        from astropy.time import Time
        from astroquery.imcce import Skybot

        try:
            res = Skybot.cone_search(
                SkyCoord(center[0] * u.deg, center[1] * u.deg),
                radius_deg * u.deg, Time(epoch_jd, format="jd"),
                location=str(observatory))
        except Exception as exc:                 # includes "no object found"
            if "No solar system object" in str(exc):
                return Table(names=("name", "ra", "dec", "mag"),
                             dtype=("U64", float, float, float))
            raise
        return Table({
            "name": [str(n) for n in res["Name"]],
            "ra": np.asarray(res["RA"].to_value(u.deg), dtype=float),
            "dec": np.asarray(res["DEC"].to_value(u.deg), dtype=float),
            "mag": np.asarray(res["V"], dtype=float),
        })

    out = _cached_table(cache_dir, payload, fetch)
    return out[np.asarray(out["mag"], dtype=float) <= maglimit]


def vsx_variables(center, radius_deg, maglimit=17.0, cache_dir=None):
    """Known variable stars in the field: AAVSO VSX (Vizier B/vsx).

    Returns a Table (``name, ra, dec, mag``) of variables brighter (at
    maximum) than ``maglimit`` — measured as fixed bonus targets
    (PhotometryPipeline style). Cached to disk.
    """
    payload = ["vsx-v1", round(float(center[0]), 4),
               round(float(center[1]), 4), round(float(radius_deg), 4),
               float(maglimit)]

    def fetch():
        from astroquery.vizier import Vizier

        viz = Vizier(columns=["Name", "RAJ2000", "DEJ2000", "max", "Type"],
                     row_limit=1000)
        res = viz.query_region(
            SkyCoord(center[0] * u.deg, center[1] * u.deg),
            radius=radius_deg * u.deg, catalog="B/vsx/vsx")
        if not len(res):
            return Table(names=("name", "ra", "dec", "mag"),
                         dtype=("U64", float, float, float))
        t = res[0]
        return Table({
            "name": [str(n) for n in t["Name"]],
            "ra": np.asarray(t["RAJ2000"], dtype=float),
            "dec": np.asarray(t["DEJ2000"], dtype=float),
            "mag": np.asarray(t["max"], dtype=float),
        })

    out = _cached_table(cache_dir, payload, fetch)
    mag = np.asarray(out["mag"], dtype=float)
    return out[np.isfinite(mag) & (mag <= maglimit)]


def project_to_pixels(wcs, radec):
    """Project one or more sky coordinates to pixel coordinates.

    Returns
    -------
    np.ndarray
        ``(N, 2)`` array of ``(x, y)`` pixel positions (``N == 1`` for a scalar
        ``SkyCoord``).
    """
    x, y = wcs.world_to_pixel(radec)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    return np.column_stack([x, y])


def refine_centroid(data, x, y, box=15, max_shift=None):
    """Refine an ephemeris position with a local centre-of-mass centroid.

    Guards against runaway centroids (faint target, trailing, nearby star) via
    ``max_shift``: if the centroid moves further than that, the original
    ephemeris position is kept.

    Returns
    -------
    tuple
        ``(x, y, refined)`` where ``refined`` is ``True`` only if the centroid
        was accepted.
    """
    half = box // 2
    xi, yi = int(round(x)), int(round(y))
    sub = data[yi - half:yi + half + 1, xi - half:xi + half + 1]
    if sub.size == 0 or not np.all(np.isfinite(sub)):
        return x, y, False

    sub = sub - np.nanmedian(sub)
    sub[sub < 0] = 0.0
    total = sub.sum()
    if total <= 0:
        return x, y, False

    # centre of mass (was photutils.centroid_com; inlined to keep Phase 2
    # dependency-light — photutils arrives with detection in Phase 3)
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    cx = float((sub * xx).sum() / total)
    cy = float((sub * yy).sum() / total)
    nx, ny = xi - half + cx, yi - half + cy
    if max_shift is not None and np.hypot(nx - x, ny - y) > max_shift:
        return x, y, False
    return float(nx), float(ny), True
