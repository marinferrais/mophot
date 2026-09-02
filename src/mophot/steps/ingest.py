"""Step 1 — ingest: discover frames, header QC, the frames table.

Resolve the observatory (header -> registry aliases ->
override) and snapshot the instrument constants into the manifest; per
frame parse the mid-exposure time, filter -> band, airmass; sanitise and
validate the WCS; measure background, FWHM, ellipticity, star count and
saturation; hard-reject unusable frames with a reason (bad WCS, too few
stars, insane FWHM) and give every survivor a continuous quality weight.
User cuts (max_airmass / max_fwhm_factor) stay *flags* applied at
lightcurve time, never silent drops.

Absorbs the header/WCS half of ``phot_diff.frames``.
"""

from __future__ import annotations

import glob

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from ..config import config_hash, target_slug
from ..logs import logger
from ..phot import detect
from ..registry import load_registry, resolve_observatory
from .base import Context, StepError

NAME = "ingest"
NEEDS: tuple[str, ...] = ()
PRODUCTS = ("frames.ecsv",)
SECTIONS = ("paths", "ingest")

log = logger.getChild(NAME)

# never drop frames at/below this FWHM via the sanity cut (real seeing)
FWHM_SANITY_FLOOR_PX = 20.0

# WCS keywords that must be numeric. PhotometryPipeline (SCAMP/SWarp) rewrites
# headers with these as *strings*, which astropy.wcs silently ignores -> a
# degenerate WCS that maps every pixel to (0, 0).
_WCS_NUMERIC_PREFIXES = (
    "CRPIX", "CRVAL", "CDELT", "CD", "PC", "PV", "QV",
    "CROTA", "LATPOLE", "LONPOLE", "EQUINOX",
)


def sanitize_wcs_header(header):
    """Cast string-valued WCS keywords back to float, in place.

    Restores a PP-rewritten solution (CRVAL/CD/PV ...); astropy then honours
    TAN+PV as TPV distortion automatically. A no-op on numeric headers.
    """
    for key in list(header.keys()):
        if key.startswith(_WCS_NUMERIC_PREFIXES) and isinstance(header[key], str):
            try:
                header[key] = float(header[key])
            except ValueError:
                pass
    return header


def wcs_is_usable(wcs) -> bool:
    """True if the WCS is celestial with a physically plausible pixel scale.

    Catches a degenerate solution (e.g. unsanitised string keywords ->
    identity CD -> ~1 deg/pixel, or a NaN scale) that ``is_celestial`` alone
    passes."""
    if not wcs.is_celestial:
        return False
    try:
        scales = proj_plane_pixel_scales(wcs) * 3600.0        # arcsec / pixel
    except Exception:
        return False
    return bool(np.all(np.isfinite(scales)) and np.all((scales > 0.01) & (scales < 60.0)))


def parse_time_mid(header, registry) -> float:
    """Mid-exposure JD from the registry's time keyword lists.

    DATE-OBS / JD-OBS / MJD-OBS record the *start* of the exposure, so half
    the exposure time is added — the ephemeris position (and any trail) is
    evaluated at mid-exposure."""
    def first(group):
        for key in registry.keywords(group):
            if key in header and header[key] is not None:
                return header[key]
        return None

    jd_val, mjd_val = first("time_jd"), first("time_mjd")
    if jd_val is not None:
        jd = float(jd_val)
    elif mjd_val is not None:
        jd = float(mjd_val) + 2400000.5
    else:
        date = first("time_isot")
        if date is None:
            raise KeyError("no time keyword (JD-OBS / MJD-OBS / DATE-OBS) in header")
        try:
            jd = Time(date, format="isot", scale="utc").jd
        except ValueError:
            jd = Time(date, scale="utc").jd

    exptime = 0.0
    for key in registry.keywords("exptime"):
        value = header.get(key)
        if value:
            exptime = float(value)
            break
    return jd + 0.5 * float(exptime) / 86400.0


def _header_float(header, registry, group, code=None):
    for key in registry.keywords(group, code):
        value = header.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return np.nan


def _header_str(header, registry, group, code=None):
    for key in registry.keywords(group, code):
        value = header.get(key)
        if value is not None:
            return str(value).strip()
    return ""


def run(ctx: Context) -> dict:
    cfg = ctx.config.ingest
    registry = load_registry(getattr(ctx.config, "obs_config", None))

    files = sorted(glob.glob(ctx.config.frames_pattern, recursive=True))
    if not files:
        raise StepError(f"no files match {ctx.config.frames_pattern}")
    log.info("%d frames match %s", len(files), ctx.config.frames_pattern)

    rows = []
    observatory = None
    object_name = ""
    for path in files:
        row = {
            "file": path, "jd_mid": np.nan, "exptime": np.nan, "filter": "",
            "band": "", "airmass": np.nan, "fwhm_px": np.nan,
            "ellipticity": np.nan, "star_trail_px": np.nan, "elong_pa": np.nan,
            "elong_coh": np.nan, "bkg_median": np.nan, "bkg_rms": np.nan,
            "nstars": 0, "sat_frac": np.nan, "wcs_ok": False,
            "pixscale_arcsec": np.nan,
            "plate_solved": False, "wcs_rms_arcsec": np.nan, "wcs_nmatch": -1,
            "quality_weight": 0.0, "rejected": True, "reject_reason": "",
        }
        try:
            with fits.open(path, memmap=False) as hdul:
                data = np.asarray(hdul[0].data, dtype=np.float32)
                header = sanitize_wcs_header(hdul[0].header)
        except Exception as exc:
            row["reject_reason"] = "read_error"
            log.warning("%s: unreadable (%s)", path, exc)
            rows.append(row)
            continue

        if observatory is None:
            observatory = resolve_observatory(
                header, override=cfg.observatory or None, registry=registry)
            log.info("observatory: %s (%s)", observatory,
                     registry.display_name(observatory))
            ctx.store.set_manifest_key(
                "instrument",
                {"observatory": observatory,
                 **vars(registry.noise_params(observatory, header=header))})
            ctx.store.set_manifest_key(
                "fov_px", [int(header.get("NAXIS1", 0)),
                           int(header.get("NAXIS2", 0))])
        if not object_name:
            object_name = _header_str(header, registry, "object", observatory)

        try:
            row["jd_mid"] = parse_time_mid(header, registry)
        except (KeyError, ValueError) as exc:
            row["reject_reason"] = "no_time"
            log.warning("%s: %s", path, exc)
            rows.append(row)
            continue
        row["exptime"] = _header_float(header, registry, "exptime", observatory)
        row["filter"] = _header_str(header, registry, "filter", observatory)
        row["band"] = registry.band_for_filter(row["filter"], observatory)
        row["airmass"] = _header_float(header, registry, "airmass", observatory)

        wcs = WCS(header)
        row["wcs_ok"] = wcs_is_usable(wcs)
        if row["wcs_ok"]:
            row["pixscale_arcsec"] = float(
                np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)

        # plate-solve provenance stamped by phot_calib at solve time
        # (PLTSOLVD / WCSRMS / WCSNMTCH): carried into frames.ecsv so
        # astrometric quality can be read from the product instead of
        # re-derived (the phot_calib hand-off contract).
        # Absent on frames solved elsewhere — the defaults say "unknown".
        row["plate_solved"] = bool(header.get("PLTSOLVD", False))
        try:
            row["wcs_rms_arcsec"] = float(header.get("WCSRMS", np.nan))
        except (TypeError, ValueError):
            pass
        try:
            row["wcs_nmatch"] = int(header.get("WCSNMTCH", -1))
        except (TypeError, ValueError):
            pass
        row["bkg_median"], row["bkg_rms"], row["sat_frac"] = detect.frame_stats(data)
        coords, _, row["ellipticity"], shape = detect.detect_sources(data)
        # field-star elongation: the trailing diagnostic (§12.2) — a trailed
        # field (non-sidereal tracking) shows a coherent star_trail_px along
        # elong_pa; a sidereal field's stars are round (star_trail_px ~ 0)
        row["star_trail_px"] = shape.trail_px
        row["elong_pa"] = shape.pa_deg
        row["elong_coh"] = shape.coherence
        row["nstars"] = len(coords)
        if len(coords):
            row["fwhm_px"] = detect.estimate_fwhm(data, coords)

        if not row["wcs_ok"]:
            row["reject_reason"] = "wcs"
        elif row["nstars"] < cfg.min_stars:
            row["reject_reason"] = "too_few_stars"
        else:
            row["rejected"] = False
        rows.append(row)

    if observatory is None:
        raise StepError("no readable frame to resolve the observatory from")

    frames = Table(rows=rows)

    # FWHM sanity: a frame far above the night median is glow/defocus, not
    # seeing — unusable, and a huge FWHM would size a giant aperture later.
    fwhm = np.asarray(frames["fwhm_px"], dtype=float)
    good = ~np.asarray(frames["rejected"])
    if cfg.fwhm_sanity_factor and good.sum() >= 3:
        median_fwhm = float(np.nanmedian(fwhm[good]))
        if np.isfinite(median_fwhm) and median_fwhm > 0:
            limit = max(cfg.fwhm_sanity_factor * median_fwhm, FWHM_SANITY_FLOOR_PX)
            insane = good & (fwhm > limit)
            for i in np.where(insane)[0]:
                frames["rejected"][i] = True
                frames["reject_reason"][i] = "fwhm"
                log.warning("%s: FWHM %.1f px above sanity limit %.1f px",
                            frames["file"][i], fwhm[i], limit)

    good = ~np.asarray(frames["rejected"])
    if not good.any():
        # Persist the table before failing: the error tells the user to consult
        # frames.ecsv's reject_reason, so it must exist even when nothing
        # survives. The step still raises -> the runner records status "failed",
        # so this write never marks ingest fresh for a later re-run.
        frames.sort("jd_mid")
        ctx.store.write_table(frames, "frames.ecsv", step=NAME,
                              config_hash=config_hash(ctx.config, SECTIONS),
                              inputs=[ctx.config.frames_pattern])
        raise StepError("every frame was rejected — see frames.ecsv reject_reason")

    # continuous quality weight relative to the night medians
    med_fwhm = float(np.nanmedian(fwhm[good]))
    med_rms = float(np.nanmedian(np.asarray(frames["bkg_rms"], dtype=float)[good]))
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = ((med_fwhm / fwhm) ** 2
                  * (med_rms / np.asarray(frames["bkg_rms"], dtype=float)))
    weight = np.clip(np.where(np.isfinite(weight), weight, 0.0), 0.0, 3.0)
    weight[~good] = 0.0
    frames["quality_weight"] = weight

    frames.sort("jd_mid")
    cfg_hash = config_hash(ctx.config, SECTIONS)
    ctx.store.write_table(frames, "frames.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=[ctx.config.frames_pattern])

    primary = ctx.config.primary.id or object_name
    ctx.store.update_header(target=primary, observatory=observatory)
    ctx.store.set_manifest_key("object", object_name)

    n_rej = int(np.asarray(frames["rejected"]).sum())
    for reason in sorted(set(frames["reject_reason"][frames["rejected"]])):
        if reason:
            log.warning("rejected (%s): %d frame(s)", reason,
                        int((frames["reject_reason"] == reason).sum()))
    star_trail = np.asarray(frames["star_trail_px"], dtype=float)[good]
    coh = np.asarray(frames["elong_coh"], dtype=float)[good]
    metrics = {
        "n_frames": len(frames),
        "n_rejected": n_rej,
        "observatory": observatory,
        "band": str(frames["band"][np.argmax(good)]),
        "median_fwhm_px": round(med_fwhm, 2),
        # trailing diagnostic: a large, coherent median star trail means the
        # stars are trailed (non-sidereal tracking -> a round target)
        "median_star_trail_px": (round(float(np.nanmedian(star_trail)), 2)
                                 if np.isfinite(star_trail).any() else None),
        "median_elong_coh": (round(float(np.nanmedian(coh)), 2)
                             if np.isfinite(coh).any() else None),
        "primary_target": target_slug(primary),
    }

    # surface the phot_calib astrometric QC when the frames carry it
    solved = np.asarray(frames["plate_solved"], dtype=bool)
    if solved.any():
        metrics["n_platesolved"] = int(solved.sum())
        rms = np.asarray(frames["wcs_rms_arcsec"], dtype=float)[solved]
        if np.isfinite(rms).any():
            median_rms = float(np.nanmedian(rms))
            metrics["median_wcs_rms_arcsec"] = round(median_rms, 3)
            log.info('plate-solve provenance: %d/%d frames stamped, '
                     'median WCS RMS %.2f"', int(solved.sum()), len(frames),
                     median_rms)
        else:
            log.info("plate-solve provenance: %d/%d frames stamped",
                     int(solved.sum()), len(frames))
    return metrics
