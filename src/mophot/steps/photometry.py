"""Step 3 — photometry: detect + measure everything, once.

The only expensive step (parallel over frames; workers read
their own FITS). Per frame: detect sources, measure **all** detections with
the full aperture ladder + annulus sky, force-photometer **every target**
at its track position (circle, or capsule when trailed), flag contamination
and label detections near any target's track ``near_target`` — so no
ensemble built later can accidentally contain a target. No decisions about
comps/catalogs/methods here — this step measures.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from ..config import config_hash
from ..logs import logger
from ..noise import NoiseParams, ccd_relative_variance
from ..phot import detect, trailfit
from ..phot.apertures import segment_distance, stadium_area, stadium_photometry
from .base import Context, StepError
from .ingest import sanitize_wcs_header

NAME = "photometry"
NEEDS = ("ingest", "track", "subtract")
PRODUCTS = ("phot/targets.ecsv", "phot/sources.npz")
SECTIONS = ("photometry",)

log = logger.getChild(NAME)

# phot_diff defaults (become [photometry] knobs when someone needs to turn them)
ANNULUS_OUT_FWHM = 8.0
CONTAM_FWHM = 2.5             # a source this close (x FWHM) flags contamination
ASTEROID_EXCLUDE_FWHM = 3.0   # detections this close to any track -> near_target
TRAIL_MIN_FWHM = 0.3          # auto mode: capsule when trail exceeds this x FWHM
SELF_MATCH_FWHM = 0.75        # a detection this close to the target IS the target
APCORR_STARS = 15             # bright stars per frame for the model-flux tie
APCORR_ISOLATION_FWHM = 4.0   # they must have no neighbour within this x FWHM


def _ladder(config, fwhm, pixscale):
    """Pixel radii of the aperture ladder for one frame + the fixed flag.

    Three mutually exclusive kinds: an FWHM-scaled ladder (asteroids, default),
    a fixed-pixel ladder, or a fixed on-sky ladder in arcsec converted to
    pixels with this frame's pixel scale (comet coma)."""
    phot = config.photometry
    if phot.fixed_aperture_arcsec:
        return np.asarray(phot.fixed_aperture_arcsec, dtype=float) / pixscale, True
    if phot.fixed_aperture_px:
        return np.asarray(phot.fixed_aperture_px, dtype=float), True
    rr = phot.relative_radii
    return np.linspace(rr.start, rr.stop, rr.n) * fwhm, False


def ladder_px(config, fwhm, pixscale):
    """``(n_ap, n_time)`` pixel radii of the ladder actually measured —
    shared by calibrate/lightcurve so their geometry matches step 3's.
    ``fwhm`` and ``pixscale`` are per-frame ``(n_time,)`` arrays."""
    phot = config.photometry
    if phot.fixed_aperture_arcsec:
        arc = np.asarray(phot.fixed_aperture_arcsec, dtype=float)
        return arc[:, None] / np.asarray(pixscale, dtype=float)[None, :]
    if phot.fixed_aperture_px:
        fixed = np.asarray(phot.fixed_aperture_px, dtype=float)
        return np.repeat(fixed[:, None], len(fwhm), axis=1)
    rr = phot.relative_radii
    return np.linspace(rr.start, rr.stop, rr.n)[:, None] * np.asarray(fwhm)[None, :]


def reference_aperture(config):
    """Index of the representative aperture: nearest 1.5 FWHM (the middle
    one when a fixed pixel/arcsec ladder is forced)."""
    phot = config.photometry
    if phot.fixed_aperture_arcsec:
        return len(phot.fixed_aperture_arcsec) // 2
    if phot.fixed_aperture_px:
        return len(phot.fixed_aperture_px) // 2
    rr = phot.relative_radii
    return int(np.argmin(np.abs(np.linspace(rr.start, rr.stop, rr.n) - 1.5)))


def _quiet_worker():
    """Pool initializer: silence dependency warning storms in each worker
    process (they inherit the parent's stderr, so their astropy WCS fixups
    would flood the console just as the main process's would)."""
    from ..logs import quiet_dependency_warnings
    quiet_dependency_warnings()


def _measure_one(args):
    """Worker: measure one frame (field sources + every target). Pure data in
    and out so it survives pickling into a process pool on Windows."""
    (path, sub_path, fwhm, bkg_rms, radii_px, trail_mode, targets, sub_slugs,
     ref_ap, params_dict) = args
    params = NoiseParams(**params_dict)

    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = sanitize_wcs_header(hdul[0].header)
    wcs = WCS(header)

    # star-subtracted difference image: moving targets are measured
    # there, detections and comparison stars stay on the original frame
    data_sub = None
    if sub_path and sub_slugs:
        with fits.open(sub_path, memmap=False) as hdul:
            data_sub = np.asarray(hdul[0].data, dtype=np.float32)

    # a target-tracked (round) target means the mount trailed every field star
    # by its ephemeris motion the same way - measure the comparison stars in
    # matching capsules so the ensemble captures their full (trailed) flux.
    # "on" forces the sidereal model (round stars), so leave the comps circular.
    comp_trail = np.zeros(2, dtype=float)
    if trail_mode != "on":
        for tgt in targets:
            if tgt.get("round", False) and tgt["trail_px"] > TRAIL_MIN_FWHM * fwhm:
                comp_trail = np.array([tgt["x1"] - tgt["x0"],
                                       tgt["y1"] - tgt["y0"]], dtype=float)
                break

    coords, peaks, _, _ = detect.detect_sources(data)
    comp_trail_len = 0.0
    if len(coords):
        if np.hypot(*comp_trail) > 0.0:
            flux, sky, comp_trail_len = detect.measure_sources_stadium(
                data, coords, radii_px, comp_trail, ANNULUS_OUT_FWHM, fwhm)
        else:
            flux, sky = detect.measure_sources(data, coords, radii_px,
                                               ANNULUS_OUT_FWHM, fwhm)
        world = wcs.pixel_to_world(coords[:, 0], coords[:, 1])
        radec = np.column_stack([world.ra.deg, world.dec.deg])
    else:
        flux = np.empty((0, len(radii_px)))
        sky = np.empty(0)
        radec = np.empty((0, 2))

    # the widest aperture must fit inside the frame: an edge-truncated star
    # measures systematically faint and would bias any zero point
    h, w = data.shape
    edge_margin = float(np.max(radii_px)) + 2.0
    near_edge = (
        (coords[:, 0] < edge_margin) | (coords[:, 0] > w - 1 - edge_margin)
        | (coords[:, 1] < edge_margin) | (coords[:, 1] > h - 1 - edge_margin)
    ) if len(coords) else np.zeros(0, dtype=bool)

    near_target = np.zeros(len(coords), dtype=bool)
    n_pix = np.pi * radii_px ** 2
    r_in, r_out = detect.annulus_radii(radii_px, ANNULUS_OUT_FWHM, fwhm)
    n_ann = max(np.pi * (r_out ** 2 - r_in ** 2), 1.0)

    target_rows = []
    for tgt in targets:
        xy = (tgt["x_refined"], tgt["y_refined"]) if tgt["refined"] else \
             (tgt["x"], tgt["y"])
        if len(coords):
            dist = np.hypot(coords[:, 0] - xy[0], coords[:, 1] - xy[1])
            near_target |= dist < ASTEROID_EXCLUDE_FWHM * fwhm
        else:
            dist = np.empty(0)

        # "auto": capsule only if the ephemeris predicts a trail AND the
        # target is not round (a target-tracked field trails the STARS, not
        # the target - see _tracking_regime). "on" forces the capsule.
        trailed = (trail_mode == "on" and tgt["trail_px"] > 0) or (
            trail_mode == "auto" and tgt["trail_px"] > TRAIL_MIN_FWHM * fwhm
            and not tgt.get("round", False))
        # shift the trail endpoints onto the (possibly refined) centre
        mid = np.array([(tgt["x0"] + tgt["x1"]) / 2, (tgt["y0"] + tgt["y1"]) / 2])
        p0 = np.array([tgt["x0"], tgt["y0"]]) + (np.asarray(xy) - mid)
        p1 = np.array([tgt["x1"], tgt["y1"]]) + (np.asarray(xy) - mid)
        # the pixel count of the aperture actually used: the stadium for a
        # capsule (pi r^2 alone underestimates a long trail's sky noise ~2x)
        trail_len = float(np.hypot(*(p1 - p0))) if trailed else 0.0
        n_pix_t = stadium_area(radii_px, trail_len) if trailed else n_pix

        def _forced(img):
            if not tgt["in_fov"]:
                return np.full(len(radii_px), np.nan), np.nan, "circle", False
            if trailed:
                f, s = stadium_photometry(
                    img, p0, p1, radii_px, ANNULUS_OUT_FWHM, fwhm,
                    sources_xy=coords, mask_radius=CONTAM_FWHM * fwhm)
                return f, s, "capsule", bool(np.isfinite(f).any())
            f, s = detect.measure_forced_circle(
                img, xy, radii_px, ANNULUS_OUT_FWHM, fwhm,
                sources_xy=coords, mask_radius=CONTAM_FWHM * fwhm)
            return f, s, "circle", bool(np.isfinite(f).any())

        oflux, osky, kind, valid = _forced(data)
        tflux = oflux
        subtracted = False
        flux_orig = flux_err_orig = np.nan
        if data_sub is not None and tgt["target"] in sub_slugs and tgt["in_fov"]:
            tflux, _, kind, valid = _forced(data_sub)
            subtracted = True
            with np.errstate(invalid="ignore"):
                oerr = np.abs(oflux) * np.sqrt(ccd_relative_variance(
                    np.abs(oflux), n_pix_t, n_ann,
                    osky if np.isfinite(osky) else 0.0, params))
            flux_orig = float(oflux[ref_ap])
            flux_err_orig = float(oerr[ref_ap])

        # contamination geometry follows the aperture: for a capsule both
        # the proximity test and the self-match use the distance to the
        # trail SEGMENT — a long trail's own (elongated) detection centroids
        # away from the midpoint and must not flag itself, while a star near
        # either end of the capsule does contaminate it
        if trailed and len(coords):
            prox = segment_distance(coords[:, 0], coords[:, 1], p0, p1)
        else:
            prox = dist
        contaminated = bool(np.any(
            (prox < CONTAM_FWHM * fwhm) & (prox > SELF_MATCH_FWHM * fwhm)))
        # noise always uses the original sky level: subtraction removes the
        # sky pedestal (and the star), not their Poisson noise
        with np.errstate(invalid="ignore"):
            terr = np.abs(tflux) * np.sqrt(ccd_relative_variance(
                np.abs(tflux), n_pix_t, n_ann,
                osky if np.isfinite(osky) else 0.0, params))

        # matched-filter trail photometry: the Gaussian x
        # line model amplitude on the same image the aperture measured
        # (the difference image when the subtract step ran)
        mf = {"flux": np.nan, "flux_err": np.nan, "sky": np.nan,
              "chi": np.nan, "d_along": np.nan, "d_cross": np.nan}
        if kind == "capsule" and tgt["in_fov"]:
            img_mf = data_sub if subtracted else data
            mf = trailfit.fit_trail(
                np.asarray(img_mf, dtype=float), p0, p1, fwhm / 2.355,
                bkg_rms=bkg_rms, gain=params.gain,
                sources_xy=coords, mask_radius=CONTAM_FWHM * fwhm)

        target_rows.append({
            "target": tgt["target"], "file": path, "sky": float(osky),
            "aperture_kind": kind, "valid": valid, "contaminated": contaminated,
            "subtracted": subtracted, "flux_orig": flux_orig,
            "flux_err_orig": flux_err_orig,
            "x_used": float(xy[0]), "y_used": float(xy[1]),
            "refined": bool(tgt["refined"]),
            "flux": tflux, "flux_err": terr,
            "flux_mf": float(mf["flux"]), "flux_mf_err": float(mf["flux_err"]),
            "mf_chi": float(mf["chi"]), "mf_dalong": float(mf["d_along"]),
            "mf_dcross": float(mf["d_cross"]),
        })

    # per-frame per-rung aperture corrections: point-model fits on bright,
    # isolated, unsaturated stars tie the matched-filter fluxes to the
    # aperture-ladder system the comps are measured in. Only when a
    # target actually got a matched-filter measurement this frame.
    apcorr = np.full(len(radii_px), np.nan)
    if (len(coords) >= 3
            and any(np.isfinite(t["flux_mf"]) for t in target_rows)):
        cand = ~near_target & ~near_edge & (peaks < detect.SATURATED)
        ids = np.flatnonzero(cand)
        if len(ids):
            d2 = ((coords[ids, 0][:, None] - coords[:, 0][None, :]) ** 2
                  + (coords[ids, 1][:, None] - coords[:, 1][None, :]) ** 2)
            d2[np.arange(len(ids)), ids] = np.inf          # not itself
            iso = d2.min(axis=1) > (APCORR_ISOLATION_FWHM * fwhm) ** 2
            ids = ids[iso]
        ids = ids[np.argsort(peaks[ids])[::-1][:APCORR_STARS]]
        if len(ids) >= 3:
            apcorr, _n = trailfit.point_apcorr(
                np.asarray(data, dtype=float), coords[ids], flux[ids],
                fwhm / 2.355, bkg_rms=bkg_rms, gain=params.gain)

    return {
        "file": path, "xy": coords, "radec": radec, "peak": peaks,
        "flux": flux, "sky": sky, "near_target": near_target,
        "near_edge": near_edge, "radii_px": radii_px, "targets": target_rows,
        "apcorr": apcorr, "comp_trail_len": comp_trail_len,
    }


def _tracking_regime(frames, track, cfg):
    """One aperture regime per target for the whole night (§12.2): is the
    field *target-tracked* — the stars trailed the same way the target
    moves, so the target itself is round — rather than sidereal?

    Decided by consensus over the target's in-FOV frames from the field-star
    elongation (``star_trail_px``/``elong_pa``/``elong_coh`` in frames.ecsv)
    versus the ephemeris trail: coherent, aligned with the target's motion,
    significant, and on enough stars. One regime per night keeps a target's
    aperture kind constant (mixing circle/capsule frame to frame would step
    the curve). Falls back to sidereal (a capsule cannot miss flux) whenever
    the shape is unreliable. Returns ``{slug: (is_round, info)}``.
    """
    if "star_trail_px" not in frames.colnames:      # frames.ecsv from before §12.2
        return {str(s): (False, {"mode": "sidereal", "reason": "no_shape_columns"})
                for s in set(str(x) for x in track["target"])}
    shape = {str(f): (st, pa, co, ns) for f, st, pa, co, ns in zip(
        frames["file"], np.asarray(frames["star_trail_px"], float),
        np.asarray(frames["elong_pa"], float),
        np.asarray(frames["elong_coh"], float),
        np.asarray(frames["nstars"], float))}
    out = {}
    for slug in sorted(set(str(s) for s in track["target"])):
        rows = track[(np.asarray(track["target"]) == slug)
                     & np.asarray(track["in_fov"], dtype=bool)]
        star, coh, nstars, dpa, leph = [], [], [], [], []
        for r in rows:
            s = shape.get(str(r["file"]))
            if s is None or not np.isfinite(s[0]):
                continue
            pae = np.degrees(np.arctan2(float(r["y1"]) - float(r["y0"]),
                                        float(r["x1"]) - float(r["x0"]))) % 180
            star.append(s[0])
            coh.append(s[2])
            nstars.append(s[3])
            dpa.append(abs((s[1] - pae + 90) % 180 - 90))
            leph.append(float(r["trail_px"]))
        if not star:
            out[slug] = (False, {"mode": "sidereal", "reason": "no_shape"})
            continue
        m = {"star_trail_px": float(np.median(star)),
             "elong_coh": float(np.median(coh)),
             "n_stars": int(np.median(nstars)),
             "align_deg": float(np.median(dpa)),
             "ephem_trail_px": float(np.median(leph))}
        is_round = bool(
            m["n_stars"] >= cfg.trail_min_stars
            and m["elong_coh"] >= cfg.trail_coh_min
            and m["align_deg"] <= cfg.trail_align_deg
            and m["ephem_trail_px"] > 0
            and m["star_trail_px"] >= cfg.trail_star_frac * m["ephem_trail_px"])
        out[slug] = (is_round, {"mode": "nonsidereal" if is_round else "sidereal",
                                **{k: round(v, 2) for k, v in m.items()}})
    return out


def run(ctx: Context) -> dict:
    frames = ctx.store.read_table("frames.ecsv")
    frames = frames[~np.asarray(frames["rejected"])]
    track = ctx.store.read_table("track.ecsv")
    manifest = ctx.store.load_manifest()
    inst = dict(manifest.get("instrument", {}))
    inst.pop("observatory", None)
    params_dict = inst or dict(gain=1.0, read_noise=10.0, diameter_cm=None,
                               elevation_m=0.0, dark_current=0.0)

    trail_mode = ctx.config.photometry.trail
    if trail_mode not in ("auto", "on", "off"):
        raise StepError(f"[photometry] trail must be auto|on|off, not {trail_mode!r}")
    phot = ctx.config.photometry
    if phot.fixed_aperture_px and phot.fixed_aperture_arcsec:
        raise StepError("[photometry] set only one of fixed_aperture_px and "
                        "fixed_aperture_arcsec")

    # per-frame pixel scale for the arcsec ladder (median as the NaN fallback)
    pixscale = np.asarray(frames["pixscale_arcsec"], dtype=float)
    pix_med = float(np.nanmedian(pixscale))
    if phot.fixed_aperture_arcsec and not np.isfinite(pix_med):
        raise StepError("[photometry] fixed_aperture_arcsec needs a valid WCS "
                        "pixel scale; none of the frames report one")
    pixscale = np.where(np.isfinite(pixscale), pixscale, pix_med)

    # the subtract step's manifest record says which targets are measured on
    # the difference images (frames.ecsv carries the per-frame file_sub)
    sub_info = manifest.get("subtract", {})
    sub_slugs = (frozenset(s for s, ok in sub_info.get("targets", {}).items()
                           if ok) if sub_info.get("enabled") else frozenset())
    ref_ap = reference_aperture(ctx.config)

    # is each target trailed (sidereal) or round (target-tracked)? one regime
    # for the night, so its aperture kind stays constant (§12.2)
    regime = _tracking_regime(frames, track, phot)
    ctx.store.set_manifest_key("tracking", {s: info for s, (_, info)
                                            in regime.items()})
    for slug, (is_round, info) in regime.items():
        if is_round:
            log.info("%s: field is target-tracked (star trail %.1f px, coh "
                     "%.2f, align %.0f deg) - the target is round, using a "
                     "circle", slug, info["star_trail_px"], info["elong_coh"],
                     info["align_deg"])

    jobs = []
    for fi, frame in enumerate(frames):
        fwhm = float(frame["fwhm_px"])
        radii_px, fixed = _ladder(ctx.config, fwhm, float(pixscale[fi]))
        rows = track[track["file"] == frame["file"]]
        targets = []
        for row in rows:
            t = {key: row[key] for key in
                 ("target", "x", "y", "x0", "y0", "x1", "y1", "trail_px",
                  "in_fov", "x_refined", "y_refined", "refined")}
            t["round"] = bool(regime.get(str(row["target"]), (False, {}))[0])
            targets.append(t)
        sub_path = ""
        if sub_slugs and "file_sub" in frames.colnames:
            s = str(frame["file_sub"])
            sub_path = s if s and s != "--" else ""
        jobs.append((frame["file"], sub_path, fwhm,
                     float(frame["bkg_rms"]), radii_px, trail_mode,
                     targets, sub_slugs, ref_ap, params_dict))

    n_jobs = max(1, int(ctx.config.photometry.n_jobs))
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs,
                                 initializer=_quiet_worker) as pool:
            results = list(pool.map(_measure_one, jobs))
    else:
        results = [_measure_one(job) for job in jobs]

    cfg_hash = config_hash(ctx.config, SECTIONS)
    n_ap = len(results[0]["radii_px"]) if results else 0

    # per-frame detection lists -> one compressed store
    arrays = {"files": np.array([r["file"] for r in results], dtype=str)}
    for i, r in enumerate(results):
        arrays[f"f{i:05d}_xy"] = r["xy"]
        arrays[f"f{i:05d}_radec"] = r["radec"]
        arrays[f"f{i:05d}_peak"] = r["peak"]
        arrays[f"f{i:05d}_flux"] = r["flux"]
        arrays[f"f{i:05d}_sky"] = r["sky"]
        arrays[f"f{i:05d}_near_target"] = r["near_target"]
        arrays[f"f{i:05d}_near_edge"] = r["near_edge"]
        arrays[f"f{i:05d}_radii"] = r["radii_px"]
        arrays[f"f{i:05d}_apcorr"] = r["apcorr"]
        arrays[f"f{i:05d}_comp_trail"] = np.float64(r["comp_trail_len"])
    np.savez_compressed(ctx.store.prepare("phot/sources.npz"), **arrays)

    rows = []
    for r in results:
        for tgt in r["targets"]:
            row = {k: tgt[k] for k in ("target", "file", "sky", "aperture_kind",
                                       "valid", "contaminated", "subtracted",
                                       "flux_orig", "flux_err_orig", "x_used",
                                       "y_used", "refined", "flux_mf",
                                       "flux_mf_err", "mf_chi", "mf_dalong",
                                       "mf_dcross")}
            for a in range(n_ap):
                row[f"flux_{a}"] = float(tgt["flux"][a])
                row[f"flux_err_{a}"] = float(tgt["flux_err"][a])
                row[f"r_px_{a}"] = float(r["radii_px"][a])
            rows.append(row)
    targets_table = Table(rows=rows)
    targets_table.meta["aperture_ladder"] = {
        "n": n_ap,
        "fixed": bool(ctx.config.photometry.fixed_aperture_px),
        "relative_radii": list(np.linspace(
            ctx.config.photometry.relative_radii.start,
            ctx.config.photometry.relative_radii.stop,
            ctx.config.photometry.relative_radii.n)),
    }
    ctx.store.write_table(targets_table, "phot/targets.ecsv", step=NAME,
                          config_hash=cfg_hash,
                          inputs=["frames.ecsv", "track.ecsv"])

    # frames.ecsv grows per step
    all_frames = ctx.store.read_table("frames.ecsv")
    n_det = {r["file"]: len(r["xy"]) for r in results}
    all_frames["n_detected"] = [n_det.get(f, 0) for f in all_frames["file"]]
    ctx.store.write_table(all_frames, "frames.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=["frames.ecsv"])

    n_contam = int(sum(t["contaminated"] for r in results for t in r["targets"]))
    metrics = {
        "n_frames": len(results),
        "n_apertures": n_ap,
        "median_n_detected": int(np.median([len(r["xy"]) for r in results])),
        "n_contaminated": n_contam,
        "n_round_targets": int(sum(is_round for is_round, _ in regime.values())),
    }
    n_sub = int(sum(t["subtracted"] for r in results for t in r["targets"]))
    if n_sub:
        metrics["n_on_diff"] = n_sub
    return metrics
