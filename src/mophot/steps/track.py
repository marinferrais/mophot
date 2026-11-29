"""Step 2 — track: every target's per-frame position and trail.

Assemble the target list from the config (plus the optional SkyBoT / VSX
bonus-target discovery), resolve each position provider
(``horizons`` with the on-disk cache, ``file``, ``fixed``), project RA/Dec
to pixels through each frame's WCS, compute trail endpoints from the sky
rates x exposure, and optionally refine the position with a bounded
centroid. Writes ``track.ecsv`` — one row per frame x target — and the
per-target drift summary to the manifest.
"""

from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from ..config import TargetConfig, config_hash, target_slug
from ..ephemeris import (query_ephemeris, refine_centroid, skybot_movers,
                         vsx_variables)
from .. import vizier
from ..logs import logger
from ..phot.apertures import trail_endpoints
from ..vizier import VizierUnreachable
from .base import Context, StepError
from .ingest import sanitize_wcs_header

NAME = "track"
NEEDS = ("ingest",)
PRODUCTS = ("track.ecsv",)
SECTIONS = ("targets", "track")

log = logger.getChild(NAME)

EDGE_MARGIN_PX = 5.0          # in_fov requires the centre this far inside


def _provider_arrays(target, designation, observatory, jds, ctx):
    """Per-frame (ra, dec, ra_rate, dec_rate, v, alpha, r, delta) for one
    target, from its provider. Rates are arcsec/hour (RA includes cos dec)."""
    n = len(jds)
    nan = np.full(n, np.nan)
    zero = np.zeros(n)

    if target.provider == "fixed":
        return dict(ra=np.full(n, target.ra), dec=np.full(n, target.dec),
                    ra_rate=zero, dec_rate=zero.copy(),
                    v=nan.copy(), alpha=nan.copy(), r=nan.copy(), delta=nan.copy())

    if target.provider == "file":
        path = target.positions
        base = getattr(ctx.config, "base_dir", None)
        candidates = [path] if base is None else [path, base / path]
        table = None
        for cand in candidates:
            try:
                table = Table.read(cand)
                break
            except Exception:
                continue
        if table is None:
            raise StepError(f"cannot read positions file {path!r}")
        for col in ("jd", "ra", "dec"):
            if col not in table.colnames:
                raise StepError(f"positions file {path!r} needs a {col!r} column")
        t = np.asarray(table["jd"], dtype=float)
        order = np.argsort(t)
        t = t[order]
        ra_t = np.asarray(table["ra"], dtype=float)[order]
        dec_t = np.asarray(table["dec"], dtype=float)[order]
        ra = np.interp(jds, t, ra_t)
        dec = np.interp(jds, t, dec_t)
        # rates from the local gradient of the supplied track (deg/day -> "/hr)
        if len(t) > 1:
            dra = np.interp(jds, t, np.gradient(ra_t, t))
            ddec = np.interp(jds, t, np.gradient(dec_t, t))
        else:
            dra = ddec = zero
        cosd = np.cos(np.radians(dec))
        return dict(ra=ra, dec=dec,
                    ra_rate=dra * cosd * 3600.0 / 24.0,
                    dec_rate=ddec * 3600.0 / 24.0,
                    v=nan.copy(), alpha=nan.copy(), r=nan.copy(), delta=nan.copy())

    # horizons (cached to disk so re-runs are offline)
    if not designation:
        raise StepError(
            "target has no designation: set [target] id (or OBJECT in the headers)")
    _, eph = query_ephemeris(designation, observatory, jds,
                             cache_dir=ctx.store.path("calib/cache"))

    def col(name, default=np.nan):
        if name in eph.colnames:
            return np.asarray(eph[name], dtype=float)
        return np.full(n, default)

    v = col("V")
    for alt in ("Tmag", "Nmag"):          # comets: total/nuclear magnitude
        if np.all(~np.isfinite(v)):
            v = col(alt)
    return dict(ra=col("RA"), dec=col("DEC"),
                ra_rate=col("RA_rate", 0.0), dec_rate=col("DEC_rate", 0.0),
                v=v, alpha=col("alpha"), r=col("r"), delta=col("delta"))


def _discover_bonus_targets(ctx, frames, jds, observatory, existing):
    """SkyBoT known movers and/or AAVSO VSX variables in the field.

    Each discovered mover gets a proper Horizons track; each variable star a
    fixed track. Objects duplicating a configured target (same slug, or
    within ``DEDUPE_ARCSEC`` of its track) are skipped. Queries are cached
    under ``calib/cache`` like everything else.
    """
    DEDUPE_ARCSEC = 5.0
    cfg = ctx.config.track
    cache = ctx.store.path("calib/cache")

    # field centre + radius from the first usable frame's WCS
    header = sanitize_wcs_header(fits.getheader(frames["file"][0]))
    wcs = WCS(header)
    nx = int(header.get("NAXIS1", 0))
    ny = int(header.get("NAXIS2", 0))
    center_sky = wcs.pixel_to_world(nx / 2.0, ny / 2.0)
    corner = wcs.pixel_to_world(0.0, 0.0)
    radius_deg = float(center_sky.separation(corner).deg) * 1.2
    center = (float(center_sky.ra.deg), float(center_sky.dec.deg))
    epoch = float(np.median(jds))

    taken = {slug for slug, *_ in existing}

    def duplicates_existing(ra, dec):
        for _slug, _origin, _t, _des, tr in existing:
            d = np.hypot(np.cos(np.radians(dec)) * (tr["ra"] - ra) * 3600.0,
                         (tr["dec"] - dec) * 3600.0)
            if np.nanmin(d) < DEDUPE_ARCSEC:
                return True
        return False

    found = []
    if cfg.skybot:
        movers = skybot_movers(center, radius_deg, epoch, observatory,
                               maglimit=cfg.skybot_maglimit, cache_dir=cache)
        log.info("skybot: %d known mover(s) in the field (V <= %.1f)",
                 len(movers), cfg.skybot_maglimit)
        for row in movers:
            name = str(row["name"])
            slug = target_slug(name)
            if slug in taken or duplicates_existing(float(row["ra"]),
                                                    float(row["dec"])):
                continue
            t = TargetConfig(id=name)                       # horizons provider
            tracks = _provider_arrays(t, name, observatory, jds, ctx)
            found.append((slug, "skybot", t, name, tracks))
            taken.add(slug)
            log.info("bonus target %s (skybot, V=%.1f)", slug, row["mag"])
    if cfg.vsx:
        try:
            variables = vsx_variables(center, radius_deg,
                                      maglimit=cfg.vsx_maglimit, cache_dir=cache)
        except VizierUnreachable as exc:
            raise StepError(
                f"[track] vsx = true but {exc} - check network/DNS, list a "
                f"reachable server in ${vizier.ENV_VAR}, or set vsx = false"
            ) from exc
        log.info("vsx: %d known variable(s) in the field (max <= %.1f)",
                 len(variables), cfg.vsx_maglimit)
        for row in variables:
            name = str(row["name"])
            slug = target_slug(name)
            if slug in taken or duplicates_existing(float(row["ra"]),
                                                    float(row["dec"])):
                continue
            t = TargetConfig(id=name, ra=float(row["ra"]),
                             dec=float(row["dec"]))         # fixed provider
            tracks = _provider_arrays(t, name, observatory, jds, ctx)
            found.append((slug, "vsx", t, name, tracks))
            taken.add(slug)
            log.info("bonus target %s (vsx, max=%.1f)", slug, row["mag"])
    return found


def _dwell_median(centers, fov_px_min, frames) -> int:
    """Median number of frames whose field centre lies within half a FOV of
    each frame's centre - i.e. sharing roughly >= 50% of its footprint. On a
    tracked field this is simply the frame count; on a drifting field it is
    the per-sky-position stack depth a template could reach."""
    if not centers or not fov_px_min:
        return len(frames)
    pixscale = float(np.nanmedian(
        np.asarray(frames["pixscale_arcsec"], dtype=float)))
    if not np.isfinite(pixscale) or pixscale <= 0:
        return len(centers)
    xyz = np.asarray(SkyCoord(centers).cartesian.xyz)      # (3, n)
    cos = np.clip(xyz.T @ xyz, -1.0, 1.0)
    sep_arcsec = np.degrees(np.arccos(cos)) * 3600.0
    dwell = (sep_arcsec < 0.5 * fov_px_min * pixscale).sum(axis=1)
    return int(np.median(dwell))


def run(ctx: Context) -> dict:
    cfg = ctx.config.track
    frames = ctx.store.read_table("frames.ecsv")
    good = ~np.asarray(frames["rejected"])
    frames = frames[good]
    if len(frames) == 0:
        raise StepError("no usable frames in frames.ecsv")
    jds = np.asarray(frames["jd_mid"], dtype=float)
    manifest = ctx.store.load_manifest()
    observatory = manifest.get("observatory", "")
    object_name = manifest.get("object", "")

    targets = []
    for t in ctx.config.targets:
        slug = target_slug(t.id)
        designation = t.id or object_name
        tracks = _provider_arrays(t, designation, observatory, jds, ctx)
        targets.append((slug, "config", t, designation, tracks))
        log.info("target %s (%s): provider %s", slug, designation or "?",
                 t.provider)

    if cfg.skybot or cfg.vsx:
        targets += _discover_bonus_targets(ctx, frames, jds, observatory, targets)

    rows = []
    n_refined = 0
    ref_center = None            # frame-0 field centre, for the drift metric
    drift_px = []
    centers = []                 # per-frame centres, for the dwell metric
    fov_px_min = None
    for i, frame in enumerate(frames):
        path = frame["file"]
        header = sanitize_wcs_header(fits.getheader(path))
        wcs = WCS(header)
        ny = int(header.get("NAXIS2", 0)) or None
        nx = int(header.get("NAXIS1", 0)) or None

        # field drift: where the first frame's centre lands in this
        # frame's pixels — this is what decides tracked vs drifting handling
        if nx and ny:
            center = wcs.pixel_to_world(nx / 2.0, ny / 2.0)
            centers.append(center)
            fov_px_min = min(nx, ny) if fov_px_min is None else fov_px_min
            if ref_center is None:
                ref_center = center
            cx, cy = (float(v) for v in wcs.world_to_pixel(ref_center))
            drift_px.append(float(np.hypot(cx - nx / 2.0, cy - ny / 2.0)))
        fwhm = float(frame["fwhm_px"])
        exptime = float(frame["exptime"]) if np.isfinite(frame["exptime"]) else 0.0
        data = None

        for slug, origin, t, designation, tr in targets:
            radec = SkyCoord(tr["ra"][i], tr["dec"][i], unit="deg")
            x, y = (float(v) for v in wcs.world_to_pixel(radec))
            p0, p1 = trail_endpoints(wcs, radec, tr["ra_rate"][i],
                                     tr["dec_rate"][i], exptime)
            trail_px = float(np.hypot(*(p1 - p0)))
            in_fov = bool(
                nx and ny
                and EDGE_MARGIN_PX <= x < nx - EDGE_MARGIN_PX
                and EDGE_MARGIN_PX <= y < ny - EDGE_MARGIN_PX
            )

            xr, yr, refined = np.nan, np.nan, False
            if cfg.centroid and in_fov and np.isfinite(fwhm):
                if data is None:
                    data = np.asarray(fits.getdata(path), dtype=np.float32)
                xr, yr, refined = refine_centroid(
                    data, x, y, box=15,
                    max_shift=cfg.centroid_max_shift_fwhm * fwhm)
                if not refined:
                    xr, yr = np.nan, np.nan
                n_refined += int(refined)

            rows.append({
                "target": slug, "origin": origin, "file": path,
                "ra": tr["ra"][i], "dec": tr["dec"][i], "x": x, "y": y,
                "ra_rate": tr["ra_rate"][i], "dec_rate": tr["dec_rate"][i],
                "x0": float(p0[0]), "y0": float(p0[1]),
                "x1": float(p1[0]), "y1": float(p1[1]),
                "trail_px": trail_px, "predicted_v": tr["v"][i],
                "alpha": tr["alpha"][i], "r": tr["r"][i], "delta": tr["delta"][i],
                "in_fov": in_fov,
                "x_refined": xr, "y_refined": yr, "refined": refined,
            })

    track = Table(rows=rows)
    cfg_hash = config_hash(ctx.config, SECTIONS)
    ctx.store.write_table(track, "track.ecsv", step=NAME, config_hash=cfg_hash,
                          inputs=["frames.ecsv"])

    ctx.store.set_manifest_key(
        "targets",
        {slug: {"origin": origin, "id": designation}
         for slug, origin, t, designation, tr in targets})
    field_drift = float(np.max(drift_px)) if drift_px else 0.0
    ctx.store.set_manifest_key("field_drift_px", round(field_drift, 2))
    log.info("field drift over the night: %.1f px", field_drift)

    # dwell: frames sharing each frame's footprint (>~50% overlap) —
    # the per-sky-position template depth available to the subtract step
    dwell_median = _dwell_median(centers, fov_px_min, frames)
    ctx.store.set_manifest_key("dwell_median", dwell_median)

    metrics = {"n_targets": len(targets), "n_frames": len(frames),
               "n_bonus": sum(o != "config" for _, o, *_ in targets),
               "field_drift_px": round(field_drift, 2),
               "dwell_median": dwell_median}
    for slug, origin, t, designation, tr in targets:
        sel = track["target"] == slug
        rate = float(np.nanmedian(np.hypot(
            np.asarray(track["ra_rate"][sel], dtype=float),
            np.asarray(track["dec_rate"][sel], dtype=float)))) / 60.0
        n_fov = int(np.asarray(track["in_fov"][sel]).sum())
        log.info("%s: %.2f arcsec/min, in FOV %d/%d frames, median trail %.1f px",
                 slug, rate, n_fov, len(frames),
                 float(np.nanmedian(track["trail_px"][sel])))
        metrics[f"{slug}_in_fov"] = n_fov
    if cfg.centroid:
        metrics["n_refined"] = n_refined
    return metrics
