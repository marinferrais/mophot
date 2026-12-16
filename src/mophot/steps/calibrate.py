"""Step 4 — calibrate: comparison ensemble, catalogs, zero points.

Cheaply re-runnable (tables from step 3, never pixels). The
field regime detected by ``track`` decides the assembly:

* **tracked** — a master star list from the richest frame is matched through
  every frame into a dense ``(aperture, star, time)`` matrix (the ensemble
  approach);
  the catalog methods cross-match it to the reference catalog and fit
  per-(aperture, frame) zero points; ``selfcal`` runs the ubercal on the
  fixed list.
* **drifting** — a fixed list would vanish, so ``zeropoint`` matches each
  frame's detections to the catalog directly and ``selfcal`` chains the
  detections into a global star network first; ``broeg``/``broeg_zp`` need
  common stars and fail loudly.

``near_target`` detections never enter any ensemble, catalog match or
chain. Catalog queries (footprint cone, or along-track cones when
drifting) are cached on disk for offline re-runs. Control stars — one per
target, the reliable comp closest to the target's brightness — are selected
here and their instrumental series persisted for the solvers.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .. import tap, vizier
from ..calib import catalogs as cat_mod
from ..calib import wcs_check
from ..calib.ensemble import (assemble_matrix, cull_blends, fill_gaps,
                              frame_fraction, match_frames_to_master)
from ..calib.ubercal import (anchor_pieces, aperture_corrections, chain_detections,
                             keep_largest_piece, ubercal_fixed, ubercal_solve)
from ..calib.zeropoint import (instrumental_mag, zeropoints_detections,
                               zeropoints_matrix)
from ..config import config_hash
from ..logs import logger
from ..noise import NoiseParams, ccd_relative_variance, comparison_variability_index
from ..solvers.selfcal import ZP_CHECK_KAPPA, zp_check_sigma, zp_disagree
from ..vizier import VizierUnreachable
from .base import Context, StepError
from .photometry import ladder_px, reference_aperture

NAME = "calibrate"
NEEDS = ("photometry",)
PRODUCTS = ("calib/zeropoints.ecsv", "calib/comps.ecsv", "calib/catalog.ecsv",
            "calib/matrix.npz", "calib/control.ecsv")
SECTIONS = ("calibrate",)

log = logger.getChild(NAME)

METHODS = ("broeg", "broeg_zp", "zeropoint", "selfcal", "selfcal_zp")
CATALOG_METHODS = ("broeg_zp", "zeropoint", "selfcal_zp")   # fetch the catalog
DETECTOR_FULL_SCALE = 65535.0  # 16-bit full well; [calibrate] saturation overrides
SAT_PEAK_FRAC = 0.8          # exclude stars peaking above this x full scale
MIN_SEPARATION_PX = 20.0     # blend guard between master-list stars
MATCH_PX = 2.5               # cross-frame / catalog match tolerance (pixels)
WCS_SEARCH_FOV_FRAC = 0.15   # WCS check: offsets up to this x the FOV are found
WCS_SEARCH_PX = 300.0        # ... or up to this when the FOV is unknown
VARIABILITY_MAX = 2.0        # comps with a higher index are rejected
MIN_COMPS = 2
KAPPA = 3.0                  # ZP calibrator sigma-clip
MIN_ZP_STARS = 3
MIN_CHAIN_FRAMES = 3         # selfcal chain: keep stars seen this often
DRIFT_FOV_FRAC = 0.50        # field drift above this fraction of the FOV
ANNULUS_OUT_FWHM = 8.0


# -- inputs ------------------------------------------------------------------


def _load_sources(store):
    with np.load(store.path("phot/sources.npz"), allow_pickle=False) as npz:
        files = list(npz["files"])
        per_frame = [
            {name: npz[f"f{i:05d}_{name}"]
             for name in ("xy", "radec", "peak", "flux", "sky",
                          "near_target", "near_edge")}
            for i in range(len(files))
        ]
        # per-frame comp trail length (>0 when the comps were measured in
        # stadium apertures); absent in sources.npz written before this landed
        comp_trail = np.array(
            [float(npz[f"f{i:05d}_comp_trail"])
             if f"f{i:05d}_comp_trail" in npz.files else 0.0
             for i in range(len(files))], dtype=float)
    return files, per_frame, comp_trail


def _edge_dist(xy, nx, ny):
    """Distance (px) of each detection to the nearest frame edge."""
    return np.minimum(np.minimum(xy[:, 0], nx - 1 - xy[:, 0]),
                      np.minimum(xy[:, 1], ny - 1 - xy[:, 1]))


def _instrument(manifest):
    inst = {k: v for k, v in manifest.get("instrument", {}).items()
            if k != "observatory"}
    return NoiseParams(**inst) if inst else NoiseParams(
        gain=1.0, read_noise=10.0, diameter_cm=None, elevation_m=0.0,
        dark_current=0.0)


def _m_err(matrix, sky, radii_px, fwhm, params, comp_trail=None):
    """(n_ap, n_star, n_time) instrumental-magnitude errors (CCD model).

    ``comp_trail`` (n_time, px) is the per-frame comparison-star trail length:
    on a target-tracked night the comps were measured in stadium apertures, so
    the aperture and annulus pixel counts become stadium areas (``pi r^2 +
    2 r L``) rather than circles — the extra sky/read noise a longer aperture
    collects. Zero (the default) recovers the circular model."""
    L = (np.zeros(radii_px.shape[1]) if comp_trail is None
         else np.asarray(comp_trail, dtype=float))
    n_pix = np.pi * radii_px ** 2 + 2.0 * radii_px * L[None, :]   # (n_ap, n_time)
    r_in = np.maximum(radii_px.max(axis=0), 5.0 * fwhm)
    r_out = ANNULUS_OUT_FWHM * fwhm
    n_ann = np.maximum(np.pi * (r_out ** 2 - r_in ** 2)
                       + 2.0 * (r_out - r_in) * L, 1.0)
    with np.errstate(invalid="ignore"):
        relvar = ccd_relative_variance(
            matrix, n_pix[:, None, :], n_ann[None, None, :],
            sky[None, :, :], params)
    return 1.0857 * np.sqrt(relvar)


# -- catalog (cached) ----------------------------------------------------------


def _fetch_catalog(ctx, per_frame, band):
    """The reference catalog for the field (or track), from the on-disk cache
    when available. Returns an astropy Table or None."""
    cfg = ctx.config.calibrate
    forced = cat_mod.resolve_catalog_key(cfg.catalog)
    hierarchy = [forced] if forced else None
    color_bands = ("g", "r") if cfg.color_term else None

    centers, radius_deg = [], 0.0
    for det in per_frame:
        if len(det["radec"]) == 0:
            continue
        c = np.median(det["radec"], axis=0)
        centers.append(c)
        r = np.max(np.hypot(np.cos(np.radians(c[1]))
                            * (det["radec"][:, 0] - c[0]),
                            det["radec"][:, 1] - c[1]))
        radius_deg = max(radius_deg, float(r))
    if not centers:
        return None
    centers = np.asarray(centers)
    radius = (radius_deg * 1.2 + 1.0 / 60.0) * u.deg

    # cache version: bump when the catalog *selection* logic changes so a
    # re-run does not silently reuse a table chosen by the old rule (v2 =
    # density-aware direct-vs-transformed choice; v5 = tracked-field star cap
    # 300 -> 10000 + distance-sorted Vizier truncation; v6 = Gaia-synth flag
    # sense fixed - validated stars kept, so Gaia-synth is ~16x denser and
    # can win fields it lost before; see calib.catalogs)
    payload = json.dumps(["catalog-v6", cfg.catalog, band, cfg.solar_colors,
                          bool(color_bands),
                          np.round(centers, 5).tolist(),
                          round(float(radius.to_value(u.deg)), 5)])
    cache = ctx.store.path("calib/cache") / (
        "catalog_" + hashlib.sha1(payload.encode()).hexdigest()[:12] + ".ecsv")
    if cache.exists():
        log.info("catalog: cache hit (%s)", cache.name)
        return Table.read(cache, format="ascii.ecsv")

    sky_centers = SkyCoord(centers[:, 0] * u.deg, centers[:, 1] * u.deg)
    span = sky_centers[0].separation(sky_centers).max()
    try:
        if span > radius:                  # drifting: cones along the track
            cones = cat_mod.track_centers(sky_centers, radius)
            out = cat_mod.query_catalog_track(
                cones, radius, band, hierarchy=hierarchy,
                color_bands=color_bands, solar=cfg.solar_colors)
        else:
            center = SkyCoord(float(np.median(centers[:, 0])) * u.deg,
                              float(np.median(centers[:, 1])) * u.deg)
            out = cat_mod.query_catalog(
                center, radius, band, hierarchy=hierarchy,
                color_bands=color_bands, solar=cfg.solar_colors)
    except VizierUnreachable as exc:
        tried = "; ".join(f"{s}: {e}" for s, e in exc.errors.items())
        hint = tap.login_hint(exc.errors)    # Gaia archives asked anonymously
        raise StepError(
            f"reference catalog unavailable: Vizier could not be reached "
            f"({tried}). This is a network problem, not a lack of stars - "
            f"check connectivity/DNS, or list a reachable server first in "
            f"${vizier.ENV_VAR} (comma-separated)"
            + (f". {hint}" if hint else "")) from exc
    if out is not None:
        if out.meta.get("truncated"):
            log.warning(
                "catalog cone hit the Vizier row limit: coverage shrinks to "
                "the nearest rows (distance-sorted) - a very dense field; "
                "consider a brighter mag_limit or a smaller field")
        missed = out.meta.get("unreachable")
        if missed:
            # a stop-gap choice: keep it out of the cache, so re-running
            # calibrate once Vizier is back chooses among all catalogs again
            log.warning(
                "catalog %s chosen without %s (Vizier unreachable for it): not "
                "cached - re-run calibrate once Vizier answers to choose among "
                "all catalogs", out.meta.get("catalog", "?"), ", ".join(missed))
            return out
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.write(cache, format="ascii.ecsv", overwrite=True)
    return out


# -- control stars --------------------------------------------------------------


def _detection_series(per_frame, radec, tol_arcsec, n_ap):
    """One star's per-frame instrumental magnitude in every aperture,
    (n_ap, n_time), by nearest-detection match (drifting regimes, where no
    dense matrix exists)."""
    out = np.full((n_ap, len(per_frame)), np.nan)
    for i, det in enumerate(per_frame):
        if len(det["radec"]) == 0:
            continue
        d = np.hypot(np.cos(np.radians(radec[1]))
                     * (det["radec"][:, 0] - radec[0]) * 3600.0,
                     (det["radec"][:, 1] - radec[1]) * 3600.0)
        j = int(np.argmin(d))
        if d[j] < tol_arcsec:
            out[:, i] = instrumental_mag(det["flux"][j, :n_ap])
    return out


def _target_median_mags(ctx, files, ref_ap):
    """Per-target median instrumental magnitude (control-star brightness
    match) — every target measured in step 3, bonus targets included."""
    targets = ctx.store.read_table("phot/targets.ecsv")
    out = {}
    for slug in sorted(set(str(s) for s in targets["target"])):
        rows = targets[targets["target"] == slug]
        flux = np.asarray(rows[f"flux_{ref_ap}"], dtype=float)
        with np.errstate(invalid="ignore"):
            out[slug] = float(np.nanmedian(instrumental_mag(flux)))
    return out


def _closest(cand_mag, target_mag, valid):
    cand = np.where(np.asarray(valid, bool), np.asarray(cand_mag, float), np.nan)
    if not np.isfinite(cand).any():
        return None
    if target_mag is None or not np.isfinite(target_mag):
        return int(np.nanargmin(cand))
    return int(np.nanargmin(np.abs(cand - target_mag)))


# -- the step --------------------------------------------------------------------


def run(ctx: Context) -> dict:
    cfg = ctx.config.calibrate
    method = cfg.method
    if method not in METHODS:
        raise StepError(f"unknown calibrate method {method!r}; choose from {METHODS}")

    frames = ctx.store.read_table("frames.ecsv")
    frames = frames[~np.asarray(frames["rejected"])]
    files, per_frame, comp_trail = _load_sources(ctx.store)
    n_time = len(files)
    if n_time != len(frames):
        raise StepError("frames.ecsv and sources.npz disagree — rerun photometry")
    manifest = ctx.store.load_manifest()
    params = _instrument(manifest)
    jds = np.asarray(frames["jd_mid"], dtype=float)
    fwhm = np.asarray(frames["fwhm_px"], dtype=float)
    pixscale_frame = np.asarray(frames["pixscale_arcsec"], dtype=float)
    pixscale = float(np.nanmedian(pixscale_frame))
    pixscale_frame = np.where(np.isfinite(pixscale_frame), pixscale_frame,
                              pixscale if np.isfinite(pixscale) else 1.0)
    radii_px = ladder_px(ctx.config, fwhm, pixscale_frame)
    n_ap = radii_px.shape[0]
    ref_ap = reference_aperture(ctx.config)
    band = str(frames["band"][0])
    tol_arcsec = MATCH_PX * (pixscale if np.isfinite(pixscale) else 1.0)

    fov = manifest.get("fov_px", [0, 0])
    drift = float(manifest.get("field_drift_px", 0.0))
    regime = ("drifting" if min(fov) and drift > DRIFT_FOV_FRAC * min(fov)
              else "tracked")
    log.info("regime: %s (field drift %.1f px, FOV %s)", regime, drift, fov)
    search_arcsec = ((WCS_SEARCH_FOV_FRAC * min(fov)) if min(fov)
                     else WCS_SEARCH_PX) * (tol_arcsec / MATCH_PX)
    wcs_notes = {}          # what the WCS checks found, for the errors below
    if regime == "drifting" and method in ("broeg", "broeg_zp"):
        raise StepError(
            f"method {method!r} needs a common-star ensemble but the field "
            f"drifts {drift:.0f} px — use zeropoint, selfcal or selfcal_zp")

    # ---- tracked: master list + dense matrix -------------------------------
    matrix = np.empty((n_ap, 0, n_time))
    comp_sky = np.empty((0, n_time))
    comp_radec = np.empty((0, 2))
    kept = np.zeros(0, dtype=bool)
    vindex = np.zeros(0)
    reasons = np.array([], dtype=object)
    master_ids = np.array([], dtype=int)
    ref = int(np.argmax([len(p["xy"]) for p in per_frame]))
    ref_det = per_frame[ref]
    sat_cut = SAT_PEAK_FRAC * (cfg.saturation or DETECTOR_FULL_SCALE)
    # vignetting guard: [nx, ny] from ingest; 0 disables when unknown/off
    edge_px = (cfg.edge_margin_frac * min(fov)) if min(fov) else 0.0
    peak_night = np.zeros(0)
    edge_min = np.zeros(0)
    if regime == "tracked":
        keep = ~ref_det["near_target"] & ~ref_det["near_edge"]
        cull_blends(ref_det["xy"], ref_det["peak"], keep, MIN_SEPARATION_PX)
        master_ids = np.where(keep)[0]
        comp_radec = ref_det["radec"][master_ids]
        matches = match_frames_to_master(
            comp_radec, [p["radec"] for p in per_frame], tol_arcsec)
        matrix, comp_sky = assemble_matrix(
            [p["flux"] for p in per_frame], [p["sky"] for p in per_frame],
            matches, n_ap)
        # a comp need not be in every frame (brittle in crowded fields, where
        # only the saturated stars are): keep those seen in a high fraction
        # and fill the gaps transparency-consistently so the Broeg cube stays
        # gap-free
        frac = frame_fraction(matrix, ref_ap)
        dense = frac >= cfg.min_comp_frames_frac
        matrix, comp_sky = fill_gaps(matrix, comp_sky, ref_ap)
        log.info("reference frame %s: %d master stars, %d seen in >= %.0f%% "
                 "of frames", files[ref], len(master_ids), int(dense.sum()),
                 100.0 * cfg.min_comp_frames_frac)
        # stars are matched by RA/Dec: frames whose WCS disagree share none
        found = wcs_check.summarize(wcs_check.frame_offsets(
            per_frame, wcs_check.brightest_first(ref_det["radec"],
                                                 ref_det["flux"], ref_ap),
            tol_arcsec, search_arcsec, ref_ap=ref_ap, skip=ref), tol_arcsec,
            jds)
        if found:
            log.warning(
                "The frames' WCS disagree with the reference frame's %s, %s: "
                "%s. Stars are matched across frames within %.1f\", so only "
                "%d of %d master stars are seen in >= %.0f%% of frames. "
                "Re-plate-solve the frames", found["where"], found["by"],
                found["gain"], tol_arcsec, int(dense.sum()), len(master_ids),
                100.0 * cfg.min_comp_frames_frac)
            wcs_notes["frames"] = (
                f"the frames' WCS disagree {found['where']}, {found['by']} — "
                f"re-plate-solve the frames (details in the warning above)")

        # saturation + vignetting guards, both over the whole night:
        # the NIGHT-max peak (a star can saturate only in the best-seeing
        # frames; clipped flux is non-linear and a star saturated in every
        # frame reads as constant, so the variability index cannot catch it)
        # and the NIGHT-min edge distance (with field drift a comp fine in
        # the reference frame can sit in the vignetted corner elsewhere).
        peak_night = ref_det["peak"][master_ids].astype(float)
        edge_min = _edge_dist(ref_det["xy"][master_ids], fov[0], fov[1])
        for p, idx in zip(per_frame, matches):
            ok = idx >= 0
            peak_night[ok] = np.maximum(peak_night[ok], p["peak"][idx[ok]])
            edge_min[ok] = np.minimum(
                edge_min[ok], _edge_dist(p["xy"][idx[ok]], fov[0], fov[1]))
        saturated = peak_night > sat_cut
        near_vig = edge_min < edge_px

        n_pix_ref = np.pi * radii_px[ref_ap] ** 2
        r_in = np.maximum(radii_px.max(axis=0), 5.0 * fwhm)
        n_ann = np.maximum(np.pi * ((ANNULUS_OUT_FWHM * fwhm) ** 2 - r_in ** 2), 1.0)
        vindex = np.full(len(master_ids), np.nan)
        dense_ids = np.where(dense)[0]
        if len(dense_ids) >= 3:
            vindex[dense_ids] = comparison_variability_index(
                matrix[ref_ap][dense_ids].T, comp_sky[dense_ids].T,
                n_pix_ref, n_ann, np.zeros(n_time), params)
        kept = dense & ~saturated & ~near_vig
        reasons = np.array([""] * len(master_ids), dtype=object)
        reasons[~dense] = "few_frames"
        reasons[near_vig] = "edge"
        reasons[saturated] = "saturated"
        n_vig = int((near_vig & dense & ~saturated).sum())
        if n_vig:
            log.info("rejected %d comp(s) within %.0f px of a frame edge "
                     "in some frame (vignetting guard)", n_vig, edge_px)
        if saturated.any():
            log.info("rejected %d saturated comp(s), night-max peak > "
                     "%.0f ADU", int(saturated.sum()), sat_cut)
        if cfg.reject_variable_comps:
            variable = kept & (vindex > VARIABILITY_MAX)
            kept &= ~variable
            reasons[variable] = "variable"
            if variable.any():
                log.info("rejected %d variable comp(s), index > %.1f",
                         int(variable.sum()), VARIABILITY_MAX)
        if method != "zeropoint" and int(kept.sum()) < MIN_COMPS:
            raise StepError(f"only {int(kept.sum())} usable comparison stars — "
                            + wcs_notes.get("frames",
                                            "field too sparse for the ensemble"))

    # ---- catalog ------------------------------------------------------------
    catalog = None
    cat_mag_comp = np.full(int(kept.sum()), np.nan)
    cat_err_comp = np.full(int(kept.sum()), np.nan)
    cat_color_comp = np.full(int(kept.sum()), np.nan)
    if method in CATALOG_METHODS:
        catalog = _fetch_catalog(ctx, per_frame, band)
        if catalog is None or len(catalog) < MIN_ZP_STARS:
            raise StepError(
                f"no reference catalog with >= {MIN_ZP_STARS} stars in band "
                f"{band!r} — check [calibrate] catalog / network / cache")
        log.info("catalog: %s, %d stars (%s)", catalog.meta.get("catalog", "?"),
                 len(catalog), band)
        _check_catalog_wcs(catalog, per_frame, tol_arcsec, search_arcsec,
                           ref_ap, jds, wcs_notes)
        if regime == "tracked" and int(kept.sum()):
            cat_mag_comp, cat_err_comp, cat_color_comp = _match_catalog(
                comp_radec[kept], catalog, tol_arcsec)
            log.info("%d/%d comps carry a catalog magnitude",
                     int(np.isfinite(cat_mag_comp).sum()), int(kept.sum()))
        if method == "selfcal_zp" and cfg.color_term:
            log.warning(
                "color_term is not applied by selfcal_zp: its catalog level is "
                "one median over the network's catalog stars, whose colour "
                "spread goes into the anchor's error")
    n_cat_comps = int(np.isfinite(cat_mag_comp).sum())

    # the drifting regime works on each frame's own detections (zeropoint
    # matches them to the catalog, selfcal chains them)
    if regime == "drifting":
        use = [~p["near_target"] & ~p["near_edge"] & (p["peak"] <= sat_cut)
               & (_edge_dist(p["xy"], fov[0], fov[1]) >= edge_px
                  if min(fov) else True)
               for p in per_frame]
        det_radec = [p["radec"][u] for p, u in zip(per_frame, use)]
        det_flux = [p["flux"][u] for p, u in zip(per_frame, use)]
        det_sky = [p["sky"][u] for p, u in zip(per_frame, use)]

    # ---- zero points ---------------------------------------------------------
    zp = np.full((n_ap, n_time), np.nan)
    zp_err = np.full((n_ap, n_time), np.nan)
    n_used = np.zeros(n_time, dtype=int)
    color_coeff = np.zeros(n_ap)
    chain_info = None
    # per-frame catalog zero points: the calibration of broeg_zp/zeropoint,
    # the check of selfcal_zp
    zp_cat = zp_cat_err = None
    n_cat = np.zeros(n_time, dtype=int)
    if catalog is not None:
        color_term = bool(cfg.color_term) and method != "selfcal_zp"
        if regime == "tracked":
            comp_flux_kept = matrix[:, kept, :]
            m_inst = instrumental_mag(comp_flux_kept)
            m_err = _m_err(comp_flux_kept, comp_sky[kept], radii_px, fwhm, params,
                           comp_trail)
            valid_pf = np.isfinite(m_inst[ref_ap]).T
            zp_cat, zp_cat_err, n_cat, cat_coeff, _good = zeropoints_matrix(
                m_inst, m_err, cat_mag_comp, cat_err_comp, valid_pf,
                color=cat_color_comp, color_term=color_term,
                robust=cfg.zp_robust, kappa=KAPPA, min_stars=MIN_ZP_STARS,
                ref_ap=ref_ap)
        else:                                        # drifting: detect mode
            zp_cat, zp_cat_err, n_cat, C_glob, _zp_used, cat_counts = \
                zeropoints_detections(
                    det_radec, det_flux, det_sky,
                    np.column_stack([np.asarray(catalog["ra"], float),
                                     np.asarray(catalog["dec"], float)]),
                    np.asarray(catalog["mag"], float),
                    np.asarray(catalog["mag_err"], float),
                    radii_px, fwhm, params, tol_arcsec,
                    cat_color=(np.asarray(catalog["color"], float)
                               if "color" in catalog.colnames else None),
                    color_term=color_term, robust=cfg.zp_robust,
                    kappa=KAPPA, min_stars=MIN_ZP_STARS, ref_ap=ref_ap)
            cat_coeff = np.full(n_ap, C_glob)
            if method == "zeropoint":
                chain_info = ("catalog", cat_counts)
        if method in ("broeg_zp", "zeropoint"):
            zp, zp_err, n_used, color_coeff = zp_cat, zp_cat_err, n_cat, cat_coeff

    anchor = None
    if method in ("selfcal", "selfcal_zp"):
        if regime == "tracked":
            comp_flux_kept = matrix[:, kept, :]
            m_all = instrumental_mag(comp_flux_kept)      # (ap, star, t)
            m_inst = m_all[ref_ap].T                      # (t, star)
            m_err = _m_err(comp_flux_kept, comp_sky[kept], radii_px,
                           fwhm, params, comp_trail)[ref_ap].T
            M_star, zp_frame, n_used, frame_piece, star_piece = ubercal_fixed(
                m_inst, m_err, np.isfinite(m_inst), return_pieces=True)
            obs_t, obs_s = np.nonzero(np.isfinite(m_inst))
            obs_frame, obs_m_ap = obs_t, m_all[:, obs_s, obs_t].T
            star_cat = cat_mag_comp
        else:
            assign, n_glob, counts, gradec = chain_detections(
                [r[:, 0] for r in det_radec], [r[:, 1] for r in det_radec],
                tol_arcsec)
            keep_chain = counts >= MIN_CHAIN_FRAMES
            remap = np.full(n_glob, -1, dtype=int)
            remap[keep_chain] = np.arange(int(keep_chain.sum()))
            n_star = int(keep_chain.sum())
            if n_star < MIN_ZP_STARS:
                raise StepError(
                    f"self-cal chaining found only {n_star} stars seen in "
                    f">= {MIN_CHAIN_FRAMES} frames; cannot solve the ubercal")
            log.info("chained %d detections into %d persistent stars",
                     n_glob, n_star)
            f_rows, s_rows, m_vals, w_vals, m_ap_rows = [], [], [], [], []
            n_pix_ref = np.pi * radii_px[ref_ap] ** 2
            r_in = np.maximum(radii_px.max(axis=0), 5.0 * fwhm)
            n_ann = np.maximum(
                np.pi * ((ANNULUS_OUT_FWHM * fwhm) ** 2 - r_in ** 2), 1.0)
            for i in range(n_time):
                ids = assign[i]
                if ids.size == 0:
                    continue
                gid = remap[ids]
                sel = gid >= 0
                if not sel.any():
                    continue
                flux_i = det_flux[i][sel, ref_ap]
                sky_i = det_sky[i][sel]
                relvar = ccd_relative_variance(flux_i, n_pix_ref[i],
                                               n_ann[i], sky_i, params)
                merr = 1.0857 * np.sqrt(relvar)
                minst = instrumental_mag(flux_i)
                ok = np.isfinite(minst) & np.isfinite(merr) & (merr > 0)
                f_rows.append(np.full(int(ok.sum()), i))
                s_rows.append(gid[sel][ok])
                m_vals.append(minst[ok])
                w_vals.append(1.0 / merr[ok])
                m_ap_rows.append(instrumental_mag(det_flux[i][sel][ok, :n_ap]))
            M_star, zp_frame, keep_obs, frame_piece, star_piece = ubercal_solve(
                np.concatenate(f_rows), np.concatenate(s_rows),
                np.concatenate(m_vals), np.concatenate(w_vals),
                n_star, n_time, return_pieces=True)
            n_used = np.bincount(np.concatenate(f_rows)[keep_obs],
                                 minlength=n_time)
            obs_frame = np.concatenate(f_rows)[keep_obs]
            obs_m_ap = np.concatenate(m_ap_rows)[keep_obs]
            star_cat = (_match_catalog(gradec[keep_chain], catalog, tol_arcsec)[0]
                        if catalog is not None else np.full(n_star, np.nan))
            chain_info = ("chained", counts[keep_chain], gradec[keep_chain],
                          M_star, star_cat)
        n_pieces = int(frame_piece.max()) + 1
        if method == "selfcal":
            zp_frame, dropped = keep_largest_piece(zp_frame, frame_piece)
            if dropped:
                log.warning(
                    "The self-calibration network falls apart into %d pieces "
                    "that share no star (a gap longer than the field takes to "
                    "cross the detector?). Kept the largest, %d frames (%s); "
                    "dropped %s. A relative method cannot tell the offset "
                    "between pieces; selfcal_zp anchors each piece to the "
                    "catalog, zeropoint calibrates every frame against it",
                    n_pieces, int((frame_piece == 0).sum()),
                    _ut_span(jds[frame_piece == 0]),
                    "; ".join(f"{len(d)} frames ({_ut_span(jds[d])})"
                              for d in dropped))
        else:
            zp_frame, dropped, anchor = _anchor_network(
                zp_frame, frame_piece, M_star, star_piece, star_cat, jds,
                str(catalog.meta.get("catalog", "catalog")))
        if dropped:
            n_used[np.concatenate(dropped)] = 0
        # the ubercal ties the frames at the reference aperture; the other
        # apertures add the frame's aperture correction, measured on the
        # same stars (mag_cal = m_inst + zp)
        ap_corr, ap_corr_err, n_apcorr = aperture_corrections(
            obs_frame, obs_m_ap, ref_ap, n_time, min_stars=MIN_ZP_STARS)
        zp = ap_corr - zp_frame[None, :]
        zp_err = np.where(np.isfinite(zp), ap_corr_err, np.nan)
        live = np.isfinite(zp_frame)
        log.info("aperture corrections to rung %d measured on a median of %d "
                 "stars per frame; %d of %d rungs have one in every frame",
                 ref_ap, int(np.median(n_apcorr[live])) if live.any() else 0,
                 int(np.isfinite(zp[:, live]).all(axis=1).sum()), n_ap)
        if anchor is not None:
            anchor["check"] = _zp_check(zp_cat, zp_cat_err, n_cat, zp, zp_err,
                                        ref_ap)

    if method in ("broeg_zp", "zeropoint") and np.isfinite(zp[ref_ap]).sum() < 2:
        why = wcs_notes.get("catalog") or wcs_notes.get("frames")
        if why is None:
            have = (f"{n_cat_comps}/{int(kept.sum())} comps carry a catalog "
                    f"magnitude, " if regime == "tracked" else "")
            agrees = (f"; the WCS agrees with the catalog to "
                      f"{wcs_notes['catalog_offset_arcsec']:.1f}\""
                      if "catalog_offset_arcsec" in wcs_notes else "")
            why = (f"too few catalog matches ({have}>= {MIN_ZP_STARS} per "
                   f"frame needed{agrees}) — force a denser [calibrate] "
                   f"catalog, or use a relative method (broeg, selfcal)")
        raise StepError("zero-point fit failed on (almost) every frame: " + why)

    # ---- control star per target -------------------------------------
    cfg_hash = config_hash(ctx.config, SECTIONS)
    tgt_mags = _target_median_mags(ctx, files, ref_ap)
    control_meta = {}
    control_rows = []
    for slug, tmag in tgt_mags.items():
        info = None
        if regime == "tracked" and int(kept.sum()):
            kept_ids = np.where(kept)[0]
            m_comp = instrumental_mag(matrix[ref_ap][kept_ids])   # (n_kept, t)
            with np.errstate(invalid="ignore"):
                med = np.nanmedian(m_comp, axis=1)
            need_cat = method in CATALOG_METHODS
            cand_ok = np.isfinite(med)
            if need_cat:
                cand_ok &= np.isfinite(cat_mag_comp)
            k = _closest(med, tmag, cand_ok)
            if k is not None:
                series = instrumental_mag(matrix[:, kept_ids[k], :])  # (n_ap, t)
                info = {"comp_id": int(kept_ids[k]), "matrix_col": int(k),
                        "ra": float(comp_radec[kept_ids[k], 0]),
                        "dec": float(comp_radec[kept_ids[k], 1]),
                        "catalog_mag": (float(cat_mag_comp[k]) if need_cat
                                        else float("nan")),
                        "kind": "catalog" if need_cat else "relative"}
        elif chain_info is not None and chain_info[0] == "catalog":
            counts = chain_info[1]
            floor = max(MIN_ZP_STARS, 0.3 * n_time)
            cand_ok = counts >= floor
            if not cand_ok.any():
                cand_ok = counts >= MIN_ZP_STARS
            k = _closest(np.asarray(catalog["mag"], float), tmag, cand_ok)
            if k is not None:
                radec_k = (float(catalog["ra"][k]), float(catalog["dec"][k]))
                series = _detection_series(per_frame, radec_k, tol_arcsec, n_ap)
                info = {"comp_id": -1, "matrix_col": -1,
                        "ra": radec_k[0], "dec": radec_k[1],
                        "catalog_mag": float(catalog["mag"][k]),
                        "kind": "catalog"}
        elif chain_info is not None and chain_info[0] == "chained":
            counts_c, gradec_c, M_chain, cat_c = chain_info[1:5]
            cand_ok = counts_c >= max(MIN_ZP_STARS, min(10, n_time))
            need_cat = method == "selfcal_zp"
            if need_cat:
                cand_ok &= np.isfinite(cat_c)
            k = _closest(M_chain, tmag, cand_ok)
            if k is not None:
                radec_k = (float(gradec_c[k, 0]), float(gradec_c[k, 1]))
                series = _detection_series(per_frame, radec_k, tol_arcsec, n_ap)
                info = {"comp_id": -1, "matrix_col": -1,
                        "ra": radec_k[0], "dec": radec_k[1],
                        "catalog_mag": (float(cat_c[k]) if need_cat
                                        else float("nan")),
                        "kind": "catalog" if need_cat else "relative"}
        if info is not None:
            control_meta[slug] = info
            # m_inst: the reference aperture (brightness match, humans);
            # m_inst_ap: every aperture, so the lightcurve step measures the
            # control in the target's aperture (zero points are per aperture)
            control_rows += [{"target": slug, "file": f,
                              "m_inst": float(series[ref_ap, i]),
                              "m_inst_ap": np.asarray(series[:, i], dtype=float)}
                             for i, f in enumerate(files)]
    ctx.store.set_manifest_key("control", control_meta)
    control_table = (Table(rows=control_rows) if control_rows
                     else Table(names=("target", "file", "m_inst"),
                                dtype=("U64", "U256", float)))
    ctx.store.write_table(control_table, "calib/control.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=["phot/targets.ecsv"])

    # ---- products ------------------------------------------------------------
    rows = []
    if regime == "tracked":
        for j, mid in enumerate(master_ids):
            rows.append({
                "comp_id": j, "ra": float(comp_radec[j, 0]),
                "dec": float(comp_radec[j, 1]),
                "cat_mag": float(_kept_value(cat_mag_comp, kept, j)),
                "cat_mag_err": float(_kept_value(cat_err_comp, kept, j)),
                "cat_color": float(_kept_value(cat_color_comp, kept, j)),
                "variability_index": float(vindex[j]), "weight": np.nan,
                "peak_max": float(peak_night[j]),
                "edge_min_px": float(edge_min[j]),
                "kept": bool(kept[j]), "drop_reason": str(reasons[j]),
                "near_target": False,
            })
        for k, mid in enumerate(np.where(ref_det["near_target"])[0]):
            rows.append({
                "comp_id": len(master_ids) + k,
                "ra": float(ref_det["radec"][mid, 0]),
                "dec": float(ref_det["radec"][mid, 1]),
                "cat_mag": np.nan, "cat_mag_err": np.nan, "cat_color": np.nan,
                "variability_index": np.nan, "weight": np.nan,
                "peak_max": np.nan, "edge_min_px": np.nan,
                "kept": False, "drop_reason": "near_target", "near_target": True,
            })
    elif chain_info is not None and chain_info[0] == "chained":
        counts_c, gradec_c, cat_c = chain_info[1], chain_info[2], chain_info[4]
        for j in range(len(counts_c)):
            rows.append({
                "comp_id": j, "ra": float(gradec_c[j, 0]),
                "dec": float(gradec_c[j, 1]),
                "cat_mag": float(cat_c[j]), "cat_mag_err": np.nan,
                "cat_color": np.nan,
                "variability_index": np.nan, "weight": np.nan,
                "peak_max": np.nan, "edge_min_px": np.nan,
                "kept": True, "drop_reason": "", "near_target": False,
            })
    elif chain_info is not None and chain_info[0] == "catalog":
        counts = chain_info[1]
        for j in range(len(counts)):
            if counts[j] == 0:
                continue
            rows.append({
                "comp_id": j, "ra": float(catalog["ra"][j]),
                "dec": float(catalog["dec"][j]),
                "cat_mag": float(catalog["mag"][j]),
                "cat_mag_err": float(catalog["mag_err"][j]),
                "cat_color": float(catalog["color"][j]) if "color" in
                catalog.colnames else np.nan,
                "variability_index": np.nan, "weight": np.nan,
                "peak_max": np.nan, "edge_min_px": np.nan,
                "kept": bool(counts[j] >= MIN_ZP_STARS),
                "drop_reason": "" if counts[j] >= MIN_ZP_STARS else "few_matches",
                "near_target": False,
            })
    comps_table = (Table(rows=rows) if rows else Table())
    ctx.store.write_table(comps_table, "calib/comps.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=["phot/sources.npz"])

    target_color = (float(np.nanmedian(np.asarray(catalog["color"], float)))
                    if (catalog is not None and "color" in catalog.colnames
                        and cfg.color_term and method != "selfcal_zp")
                    else np.nan)
    # selfcal_zp: each frame's catalog level, and the per-frame catalog
    # zero points that check it
    anchored = {} if anchor is None else {
        "zp_anchor": anchor["C_frame"], "zp_anchor_err": anchor["C_err_frame"],
        "zp_catalog": zp_cat, "zp_catalog_err": zp_cat_err, "n_catalog": n_cat}
    np.savez_compressed(
        ctx.store.prepare("calib/matrix.npz"),
        comp_flux=matrix[:, kept, :] if regime == "tracked" else
        np.empty((n_ap, 0, n_time)),
        comp_sky=comp_sky[kept, :] if regime == "tracked" else
        np.empty((0, n_time)),
        comp_ra=comp_radec[kept][:, 0] if regime == "tracked" else np.empty(0),
        comp_dec=comp_radec[kept][:, 1] if regime == "tracked" else np.empty(0),
        comp_cat_mag=cat_mag_comp, comp_cat_err=cat_err_comp,
        comp_cat_color=cat_color_comp,
        zp=zp, zp_err=zp_err, color_coeff=color_coeff,
        target_color=target_color, ref_ap=ref_ap,
        files=np.array(files, dtype=str), jd=jds,
        regime=np.array(regime), method=np.array(method),
        **anchored,
    )

    zp_table = Table({"file": files, "zp": zp[ref_ap], "zp_err": zp_err[ref_ap],
                      "n_used": n_used, "method": [method] * n_time})
    if anchor is not None:
        zp_table["zp_anchor"] = anchor["C_frame"]
        zp_table["zp_catalog"] = zp_cat[ref_ap]
        zp_table["zp_catalog_err"] = zp_cat_err[ref_ap]
        zp_table["n_catalog"] = n_cat
    ctx.store.write_table(
        zp_table,
        "calib/zeropoints.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["phot/sources.npz"])
    ctx.store.write_table(
        catalog if catalog is not None else Table(
            names=("ra", "dec", "mag", "mag_err", "color"), dtype=(float,) * 5),
        "calib/catalog.ecsv", step=NAME, config_hash=cfg_hash, inputs=[])

    all_frames = ctx.store.read_table("frames.ecsv")
    by_file = {f: i for i, f in enumerate(files)}
    idx = np.array([by_file.get(f, -1) for f in all_frames["file"]])
    ok = idx >= 0
    for col, arr in (("zp", zp[ref_ap]), ("zp_err", zp_err[ref_ap])):
        vals = np.full(len(all_frames), np.nan)
        vals[ok] = arr[idx[ok]]
        all_frames[col] = vals
    nz = np.zeros(len(all_frames), dtype=int)
    nz[ok] = n_used[idx[ok]]
    all_frames["n_zp_stars"] = nz
    ctx.store.write_table(all_frames, "frames.ecsv", step=NAME,
                          config_hash=cfg_hash,
                          inputs=["frames.ecsv", "calib/zeropoints.ecsv"])

    metrics = {
        "method": method, "regime": regime,
        "n_comps": int(kept.sum()) if regime == "tracked" else
        int(len(comps_table)) if len(comps_table) else 0,
        "n_controls": len(control_meta),
    }
    if catalog is not None:
        metrics["catalog"] = str(catalog.meta.get("catalog", "?"))
        if "catalog_offset_arcsec" in wcs_notes:
            metrics["wcs_catalog_offset_arcsec"] = wcs_notes["catalog_offset_arcsec"]
    if method in ("broeg_zp", "zeropoint"):
        metrics["median_zp_err"] = round(float(np.nanmedian(zp_err[ref_ap])), 4)
        if cfg.color_term:
            metrics["color_coeff"] = round(float(color_coeff[ref_ap]), 4)
    if method in ("selfcal", "selfcal_zp"):
        metrics["network_pieces"] = n_pieces
        metrics["frames_dropped"] = int(sum(len(d) for d in dropped))
    if anchor is not None:
        metrics["zp_anchor"] = round(anchor["C"], 4)
        metrics["zp_anchor_err"] = round(anchor["C_err"], 4)
        metrics["anchor_stars"] = anchor["n_stars"]
        for key in ("median_mmag", "rms_mmag", "n_disagree"):
            if key in anchor["check"]:
                metrics[f"zp_check_{key}"] = anchor["check"][key]
    if regime == "tracked":
        metrics["n_variable_rejected"] = int((reasons == "variable").sum())
    return metrics


def _match_catalog(radec, catalog, tol_arcsec):
    """Catalog ``(mag, mag_err, color)`` of each position (``(n, 2)`` RA/Dec
    in degrees), NaN where no catalog star lies within ``tol_arcsec``."""
    n = len(radec)
    mag, err, color = (np.full(n, np.nan) for _ in range(3))
    if n == 0 or catalog is None or len(catalog) == 0:
        return mag, err, color
    pos = SkyCoord(np.asarray(radec)[:, 0] * u.deg, np.asarray(radec)[:, 1] * u.deg)
    cat_pos = SkyCoord(np.asarray(catalog["ra"], float) * u.deg,
                       np.asarray(catalog["dec"], float) * u.deg)
    idx, sep, _ = pos.match_to_catalog_sky(cat_pos)
    ok = sep.arcsec < tol_arcsec
    mag[ok] = np.asarray(catalog["mag"], float)[idx[ok]]
    err[ok] = np.asarray(catalog["mag_err"], float)[idx[ok]]
    if "color" in catalog.colnames:
        color[ok] = np.asarray(catalog["color"], float)[idx[ok]]
    return mag, err, color


def _anchor_network(zp_frame, frame_piece, M, star_piece, star_cat, jds, name):
    """``selfcal_zp``: put each piece of the self-calibrated network on the
    catalog system (:func:`calib.ubercal.anchor_pieces`). Returns the
    anchored ``zp_frame`` (NaN in pieces with too few catalog stars), the
    dropped pieces' frame indices, and the anchor record."""
    C, C_err, n = anchor_pieces(M, star_piece, star_cat, min_stars=MIN_ZP_STARS)
    if not np.isfinite(C).any():
        raise StepError(
            f"selfcal_zp: no part of the star network has >= {MIN_ZP_STARS} "
            f"{name} stars ({int(n.max()) if n.size else 0} at most) to set its "
            f"catalog level — use selfcal (relative), or force a denser "
            f"[calibrate] catalog")
    live = frame_piece >= 0
    C_frame = np.full(len(zp_frame), np.nan)
    C_err_frame = np.full(len(zp_frame), np.nan)
    C_frame[live] = C[frame_piece[live]]
    C_err_frame[live] = C_err[frame_piece[live]]
    n_pieces = len(C)
    if n_pieces > 1:
        log.info("The self-calibration network falls apart into %d pieces that "
                 "share no star; each is put on the %s level separately",
                 n_pieces, name)
    for k in np.flatnonzero(np.isfinite(C)):
        frames_k = frame_piece == k
        log.info("%s level%s: %+.3f +- %.3f mag from %d stars (%d frames, %s)",
                 name, f" of piece {k + 1}" if n_pieces > 1 else "", C[k],
                 C_err[k], n[k], int(frames_k.sum()), _ut_span(jds[frames_k]))
    dropped = [np.flatnonzero(frame_piece == k)
               for k in np.flatnonzero(~np.isfinite(C))]
    if dropped:
        log.warning(
            "%d piece(s) of the self-calibration network have fewer than %d %s "
            "stars and get no catalog level: dropped %s",
            len(dropped), MIN_ZP_STARS, name,
            "; ".join(f"{len(d)} frames ({_ut_span(jds[d])})" for d in dropped))
    return zp_frame - C_frame, dropped, {
        "C_frame": C_frame, "C_err_frame": C_err_frame,
        "C": float(C[np.isfinite(C)][0]),
        "C_err": float(C_err[np.isfinite(C)][0]),
        "n_stars": int(n[np.isfinite(C)][0])}


def _zp_check(zp_cat, zp_cat_err, n_cat, zp, zp_err, ref_ap):
    """``selfcal_zp``'s check at the reference aperture: the per-frame
    catalog zero point minus the anchored self-calibrated one. Logs and
    returns its median and rms (mmag) and how many frames differ by more
    than ``ZP_CHECK_KAPPA`` sigma (the lightcurve step flags them in the
    reported aperture)."""
    d = zp_cat[ref_ap] - zp[ref_ap]
    ok = np.isfinite(d)
    if not ok.any():
        log.warning("selfcal_zp: no frame has >= %d catalog stars of its own, so "
                    "the frame-by-frame catalog check is empty", MIN_ZP_STARS)
        return {"n_frames": 0}
    off = zp_disagree(d, zp_check_sigma(zp_cat_err[ref_ap], n_cat, zp_err[ref_ap]))
    out = {"n_frames": int(ok.sum()),
           "median_mmag": round(1000 * float(np.median(d[ok])), 1),
           "rms_mmag": round(1000 * float(np.sqrt(np.mean(d[ok] ** 2))), 1),
           "n_disagree": int(off.sum())}
    log.info("catalog minus self-calibrated zero point (rung %d, %d frames): "
             "median %+.1f mmag, rms %.1f mmag; %d frame(s) off by more than "
             "%.0f sigma", ref_ap, out["n_frames"], out["median_mmag"],
             out["rms_mmag"], out["n_disagree"], ZP_CHECK_KAPPA)
    return out


def _ut_span(jd):
    """``'UT 01:02-03:04'`` for a set of epochs (JD)."""
    from astropy.time import Time
    first, last = Time([np.min(jd), np.max(jd)], format="jd").iso
    return f"UT {first[11:16]}-{last[11:16]}"


def _check_catalog_wcs(catalog, per_frame, tol_arcsec, search_arcsec, ref_ap,
                       jds, notes):
    """Measure every frame's WCS offset to the reference catalog; log the
    median, and put a description in ``notes["catalog"]`` (and warn) when
    frames are off by more than the match tolerance."""
    order = np.argsort(np.asarray(catalog["mag"], float), kind="stable")
    cat_radec = np.column_stack([np.asarray(catalog["ra"], float),
                                 np.asarray(catalog["dec"], float)])[order]
    offsets = wcs_check.frame_offsets(per_frame, cat_radec, tol_arcsec,
                                      search_arcsec, ref_ap=ref_ap)
    med = wcs_check.median_offset(offsets)
    if med is None:
        return
    notes["catalog_offset_arcsec"] = round(med[0], 2)
    log.info("WCS vs catalog: median offset %.2f\" (%+.1f, %+.1f px) over %d "
             "frames", med[0], med[1][0], med[1][1], med[2])
    found = wcs_check.summarize(offsets, tol_arcsec, jds)
    if not found:
        return
    name = catalog.meta.get("catalog", "reference")
    text = (f"The frames' WCS is off from the {name} catalog {found['where']}, "
            f"{found['by']}: {found['gain']}. Stars are matched within "
            f"{tol_arcsec:.1f}\", so they get no catalog magnitude, and the "
            f"target aperture, placed through the same WCS, misses the target "
            f"by as much.")
    if found["turn_ut"]:
        text += (f" The offset turns around on the sky at {found['turn_ut']} "
                 f"UT: a meridian flip turns one pixel error into opposite sky "
                 f"offsets.")
    text += " Re-plate-solve the frames"
    if found["crpix"] is not None:
        text += ("; an offset equal to the overscan trim means they were "
                 "trimmed without shifting CRPIX (phot_calib did that before "
                 "2026-07-12)")
    log.warning("%s", text)
    notes["catalog"] = (f"the frames' WCS is off from the {name} catalog "
                        f"{found['by']} — re-plate-solve the frames (details "
                        f"in the warning above)")


def _kept_value(kept_array, kept_mask, master_index):
    """Value from a kept-comps array for master index j (NaN if not kept)."""
    if not kept_mask[master_index]:
        return np.nan
    return kept_array[int(np.sum(kept_mask[:master_index]))]
