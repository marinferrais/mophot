"""Step 5 — lightcurve: combine target photometry x calibration, per target.

The persisted comp matrix / zero points and each target's
aperture ladder go through the solver matrix (``solvers/``); errors come
from the noise model (empirical rescale for the relative part, red-noise
beta recorded); every point carries the full flag set (string + bitmask);
the products of record ``lightcurves/<slug>.ecsv`` are written next to
their exports (``.rst`` for phot_lightcurves, ALCDEF, ``.npz``) and the
control-star QC curve.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ..config import config_hash, target_slug
from ..exports import binned_curve, write_alcdef, write_npz, write_rst
from ..logs import logger
from ..naming import stem_for
from ..noise import (NoiseParams, noise_ratio, point_to_point_scatter,
                     red_noise_beta, robust_point_to_point_scatter,
                     scintillation_rms)
from ..solvers import broeg as broeg_solver
from ..solvers import selfcal as selfcal_solver
from ..solvers import zp as zp_solver
from ..solvers.base import APERTURE_SCATTER, Bundle
from .base import Context, StepError
from .photometry import ladder_px

NAME = "lightcurve"
NEEDS = ("photometry", "calibrate")
SECTIONS = ("lightcurve", "metadata")

log = logger.getChild(NAME)

RED_NOISE_WINDOW_D = 0.05     # detrend window for the Pont beta (days)

FLAG_BITS = {
    "INVALID": 1, "CONTAMINATED": 2, "LOW_SNR": 4, "HIGH_AIRMASS": 8,
    "BAD_FWHM": 16, "POOR_ZP": 32, "TRAILED": 64, "REFINED_CENTROID": 128,
    "SUBTRACTED": 256, "ZP_DISAGREE": 512,
}

_SOLVERS = {
    "broeg": broeg_solver.solve,
    "broeg_zp": zp_solver.solve_broeg_zp,
    "zeropoint": zp_solver.solve_zeropoint,
    "selfcal": selfcal_solver.solve,
    "selfcal_zp": selfcal_solver.solve_anchored,
}


def PRODUCTS(config):
    """Products of record + control QC, per configured target. The exports
    (.rst / ALCDEF / .npz) are terminal deliverables named with the runtime
    night stem (mophot.naming), so they cannot be listed from the config."""
    out = []
    for t in config.targets:
        slug = target_slug(t.id)
        out += [f"lightcurves/{slug}.ecsv", f"lightcurves/{slug}.control.ecsv"]
    return tuple(out)


def run(ctx: Context) -> dict:
    method = ctx.config.calibrate.method
    if method not in _SOLVERS:
        raise StepError(f"unknown calibrate method {method!r}")

    frames = ctx.store.read_table("frames.ecsv")
    frames = frames[~np.asarray(frames["rejected"])]
    targets_table = ctx.store.read_table("phot/targets.ecsv")
    control_table = ctx.store.read_table("calib/control.ecsv")
    manifest = ctx.store.load_manifest()
    params = NoiseParams(**{k: v for k, v in
                            manifest.get("instrument", {}).items()
                            if k != "observatory"})
    control_meta = manifest.get("control", {})
    catalog_name = (manifest.get("steps", {}).get("calibrate", {})
                    .get("metrics", {}).get("catalog", ""))

    with np.load(ctx.store.path("calib/matrix.npz")) as npz:
        comp_flux = npz["comp_flux"]
        comp_sky = npz["comp_sky"]
        zp_cube = npz["zp"]
        zp_err_cube = npz["zp_err"]
        color_coeff = npz["color_coeff"]
        target_color = float(npz["target_color"])
        ref_ap = int(npz["ref_ap"])
        files = list(npz["files"])
        jd = npz["jd"]
        matrix_method = str(npz["method"])
        # selfcal_zp: catalog level per frame, and the catalog check
        anchored = {key: npz[key] for key in ("zp_anchor", "zp_anchor_err",
                                              "zp_catalog", "zp_catalog_err",
                                              "n_catalog") if key in npz.files}
    if matrix_method != method:
        raise StepError(f"calib/matrix.npz was built for {matrix_method!r}; "
                        "rerun calibrate")
    n_ap, n_comp, n_time = comp_flux.shape
    order = {f: i for i, f in enumerate(files)}

    fwhm = np.asarray(frames["fwhm_px"], dtype=float)
    airmass = np.asarray(frames["airmass"], dtype=float)
    exptime = np.asarray(frames["exptime"], dtype=float)
    pixscale = np.asarray(frames["pixscale_arcsec"], dtype=float)
    pix_med = float(np.nanmedian(pixscale))
    pixscale = np.where(np.isfinite(pixscale), pixscale,
                        pix_med if np.isfinite(pix_med) else 1.0)
    radii_px = ladder_px(ctx.config, fwhm, pixscale)
    scint = scintillation_rms(params.diameter_cm, airmass,
                              params.elevation_m, exptime)

    cfg = ctx.config.lightcurve
    cfg_hash = config_hash(ctx.config, SECTIONS)
    med_fwhm = float(np.nanmedian(fwhm))

    # matched-filter trail photometry: per-frame per-rung aperture
    # corrections turn the model flux into a virtual ladder on the same
    # system as the comps; frames without a fit keep the aperture value
    if cfg.flux_model not in ("aperture", "trail_psf"):
        raise StepError(f"[lightcurve] flux_model must be aperture|trail_psf,"
                        f" not {cfg.flux_model!r}")
    if cfg.aperture_scatter not in APERTURE_SCATTER:
        raise StepError(f"[lightcurve] aperture_scatter must be "
                        f"{'|'.join(APERTURE_SCATTER)}, not "
                        f"{cfg.aperture_scatter!r}")
    if cfg.aperture_scatter == "local" and not cfg.aperture_window_min > 0:
        raise StepError("[lightcurve] aperture_window_min must be > 0 for "
                        "aperture_scatter = \"local\"")
    apc = None
    if cfg.flux_model == "trail_psf":
        with np.load(ctx.store.path("phot/sources.npz")) as npz:
            npz_files = list(npz["files"])
            key0 = "f00000_apcorr"
            if key0 not in npz:
                raise StepError("phot/sources.npz has no aperture corrections"
                                " - rerun the photometry step for trail_psf")
            apc = np.full((n_ap, n_time), np.nan)
            for i, f in enumerate(npz_files):
                if f in order:
                    apc[:, order[f]] = npz[f"f{i:05d}_apcorr"]
        # the NIGHT-median correction per rung: per-frame estimates carry
        # the star-sample noise straight into the curve, and on the
        # FWHM-scaled ladder the capture fraction at a rung is nearly
        # seeing-invariant anyway (r = k x FWHM), so the median is both
        # quieter and right
        with np.errstate(invalid="ignore"):
            apc_med = np.nanmedian(apc, axis=1)
        apc = np.where(np.isfinite(apc), apc_med[:, None], np.nan)

    # comet mode: force the reported aperture nearest the requested
    # on-sky radius instead of minimising scatter over the ladder
    forced_ap = None
    if cfg.aperture_arcsec > 0:
        radii_arcsec = np.nanmedian(radii_px * pixscale[None, :], axis=1)
        forced_ap = int(np.argmin(np.abs(radii_arcsec - cfg.aperture_arcsec)))
        log.info("forcing the reported aperture to %.2f arcsec "
                 "(rung %d = %.2f arcsec)", cfg.aperture_arcsec, forced_ap,
                 radii_arcsec[forced_ap])

    # every tracked target, discovered bonus objects included; the manifest
    # map carries {slug: {origin, id}} from the track step
    targets_map = {}
    for slug, info in manifest.get("targets", {}).items():
        if isinstance(info, dict):
            targets_map[slug] = (info.get("origin", "config"),
                                 info.get("id", slug))
        else:
            targets_map[slug] = (str(info), slug)
    if not targets_map:
        targets_map = {target_slug(t.id): ("config", t.id)
                       for t in ctx.config.targets}
    metrics: dict = {"n_targets": len(targets_map), "method": method}

    for slug, (origin, target_id) in targets_map.items():
        rows = targets_table[targets_table["target"] == slug]
        if len(rows) == 0:
            raise StepError(f"no photometry rows for target {slug!r}")
        idx = np.array([order[f] for f in rows["file"]])

        tgt_flux = np.full((n_ap, n_time), np.nan)
        tgt_err = np.full((n_ap, n_time), np.nan)
        for a in range(n_ap):
            tgt_flux[a, idx] = np.asarray(rows[f"flux_{a}"], dtype=float)
            tgt_err[a, idx] = np.asarray(rows[f"flux_err_{a}"], dtype=float)
        # trail_psf: substitute the matched-filter virtual ladder where a
        # model fit and that frame's aperture corrections both exist
        n_mf = 0
        if apc is not None and "flux_mf" in rows.colnames:
            fmf = np.asarray(rows["flux_mf"], dtype=float)
            emf = np.asarray(rows["flux_mf_err"], dtype=float)
            good_mf = np.isfinite(fmf) & np.isfinite(emf) & (emf > 0)
            cols = idx[good_mf]
            if len(cols):
                have = np.isfinite(apc[:, cols])
                virt = fmf[good_mf][None, :] * apc[:, cols]
                verr = emf[good_mf][None, :] * apc[:, cols]
                tgt_flux[:, cols] = np.where(have, virt, tgt_flux[:, cols])
                tgt_err[:, cols] = np.where(have, verr, tgt_err[:, cols])
                n_mf = int(np.isfinite(apc[ref_ap, cols]).sum())
        valid = np.zeros(n_time, dtype=bool)
        valid[idx] = np.asarray(rows["valid"], dtype=bool)
        contaminated = np.zeros(n_time, dtype=bool)
        contaminated[idx] = np.asarray(rows["contaminated"], dtype=bool)
        subtracted = np.zeros(n_time, dtype=bool)
        if "subtracted" in rows.colnames:
            subtracted[idx] = np.asarray(rows["subtracted"], dtype=bool)
        # a contaminated point measured on the star-subtracted image is
        # rescued: the offending star is gone from under the aperture
        rescued = contaminated & subtracted
        contaminated &= ~subtracted
        trailed = np.zeros(n_time, dtype=bool)
        trailed[idx] = np.asarray(rows["aperture_kind"]) == "capsule"
        refined = np.zeros(n_time, dtype=bool)
        refined[idx] = np.asarray(rows["refined"], dtype=bool)
        sky_t = np.full(n_time, np.nan)
        sky_t[idx] = np.asarray(rows["sky"], dtype=float)

        control = dict(control_meta.get(slug, {})) or None
        if control is not None:
            crows = control_table[control_table["target"] == slug]
            series = np.full(n_time, np.nan)
            cidx = np.array([order[f] for f in crows["file"]], dtype=int)
            series[cidx] = np.asarray(crows["m_inst"], dtype=float)
            control["m_inst"] = series
            # every aperture, so the solver can measure the control in the
            # target's; calib/control.ecsv written before this column has
            # only m_inst (see solvers.base.control_on_zp)
            if "m_inst_ap" in crows.colnames:
                per_ap = np.asarray(crows["m_inst_ap"], dtype=float)
                if per_ap.ndim == 2 and per_ap.shape[1] == n_ap:
                    ladder = np.full((n_ap, n_time), np.nan)
                    ladder[:, cidx] = per_ap.T
                    control["m_inst_ap"] = ladder

        bundle = Bundle(
            jd=jd, fwhm=fwhm, airmass=airmass, exptime=exptime,
            radii_px=radii_px, ref_ap=ref_ap,
            comp_flux=comp_flux, comp_sky=comp_sky,
            tgt_flux=tgt_flux, tgt_err=tgt_err, tgt_sky=sky_t,
            valid=valid, contaminated=contaminated,
            zp=zp_cube, zp_err=zp_err_cube, color_coeff=color_coeff,
            target_color=target_color, scint=scint, params=params,
            min_aperture_px=cfg.min_aperture_px, control=control,
            forced_ap=forced_ap, aperture_scatter=cfg.aperture_scatter,
            aperture_window_min=cfg.aperture_window_min, **anchored,
        )
        curve = _SOLVERS[method](bundle)
        clean = np.isfinite(curve.mag) & ~contaminated & valid

        # the night's scatter (plain and robust) and the empirical rescale
        # of the photometric error (relative part only), by the robust
        # ratio of the observed to the predicted frame-to-frame noise: a
        # few bad frames no longer inflate the errors of all the others.
        # NOTE: reads consecutive differences — signal far faster than the
        # cadence would leak in (detrend first if that ever bites)
        seq = np.flatnonzero(clean)
        seq = seq[np.argsort(jd[seq], kind="stable")]
        rescaled = False
        pp = point_to_point_scatter(curve.mag[seq])
        pp_robust = robust_point_to_point_scatter(curve.mag[seq])
        ratio = noise_ratio(curve.mag[seq], curve.err_pho[seq])
        if (cfg.rescale_errors and curve.rescalable
                and np.isfinite(ratio) and ratio > 0):
            curve.err_pho = curve.err_pho * ratio
            rescaled = True

        beta, sigma_red = 1.0, 0.0
        if cfg.red_noise:
            beta, sigma_red = red_noise_beta(jd, curve.flux_rel, clean,
                                             cfg.bin_size, RED_NOISE_WINDOW_D)

        with np.errstate(divide="ignore", invalid="ignore"):
            snr = 1.0857 / curve.err_pho
        flags, flag_bits = [], np.zeros(n_time, dtype=int)
        # selfcal_zp: the frame's catalog and self-calibrated zero points
        # disagree beyond their noise
        disagree = curve.extras.get("zp_disagree", np.zeros(n_time, dtype=bool))
        for i in range(n_time):
            f = []
            if not valid[i]:
                f.append("INVALID")
            if contaminated[i]:
                f.append("CONTAMINATED")
            if rescued[i]:
                f.append("SUBTRACTED")
            if np.isfinite(snr[i]) and snr[i] < cfg.snr_min:
                f.append("LOW_SNR")
            if ctx.config.ingest.max_airmass and \
                    airmass[i] > ctx.config.ingest.max_airmass:
                f.append("HIGH_AIRMASS")
            if ctx.config.ingest.max_fwhm_factor and \
                    fwhm[i] > ctx.config.ingest.max_fwhm_factor * med_fwhm:
                f.append("BAD_FWHM")
            # POOR_ZP thresholds the absolute error the point actually carries
            # (err_abs): the per-frame ZP sigma for `zeropoint`, the single
            # anchor sigma_C for `broeg_zp` - NOT the raw per-frame catalog
            # residual scatter (zp_err_used), which for broeg_zp is the
            # per-comp catalog spread and trips on every real catalog.
            if curve.calibrated and np.isfinite(curve.err_abs[i]) and \
                    curve.err_abs[i] > cfg.max_zp_err:
                f.append("POOR_ZP")
            if disagree[i]:
                f.append("ZP_DISAGREE")
            if trailed[i]:
                f.append("TRAILED")
            if refined[i]:
                f.append("REFINED_CENTROID")
            flags.append(";".join(f))
            flag_bits[i] = sum(FLAG_BITS[name] for name in f)

        lc = Table({
            "epoch_jd": jd, "mag": curve.mag, "err_pho": curve.err_pho,
            "err_abs": curve.err_abs, "flux_rel": curve.flux_rel, "snr": snr,
            "zp": curve.zp_used, "zp_err": curve.zp_err_used,
            # the zero point in the reference aperture (nearest 1.5 FWHM),
            # the same rung every night whatever aperture is reported: a
            # transparency measure for cloud cuts across nights
            "zp_ref": zp_cube[ref_ap],
            "airmass": airmass, "fwhm": fwhm, "exptime": exptime,
            "filter": frames["filter"], "band": frames["band"],
            "flags": flags, "flag_bits": flag_bits,
            "aperture_px": radii_px[curve.best_ap],
            "aperture_fwhm": radii_px[curve.best_ap] / fwhm,
            "aperture_arcsec": radii_px[curve.best_ap] * pixscale,
        })
        if "zp_check" in curve.extras:
            # the per-frame catalog zero point in the reported aperture, and
            # it minus the zero point used (selfcal_zp's check)
            lc["zp_catalog"] = curve.extras["zp_catalog"]
            lc["zp_check"] = curve.extras["zp_check"]
        scatter_mmag = round(pp * 1000.0, 2) if np.isfinite(pp) else None
        scatter_robust_mmag = (round(pp_robust * 1000.0, 2)
                               if np.isfinite(pp_robust) else None)
        lc.meta.update({
            "target": target_id, "slug": slug, "origin": origin,
            "observatory": manifest.get("observatory", ""),
            "method": curve.method, "calibrated": curve.calibrated,
            "catalog": catalog_name, "band": str(frames["band"][0]),
            "best_aperture": curve.best_ap, "ref_aperture": ref_ap,
            "n_comps": int(curve.extras.get("n_comps", n_comp)),
            "scatter_mmag": scatter_mmag,
            "scatter_robust_mmag": scatter_robust_mmag,
            "noise_ratio": (round(ratio, 3) if np.isfinite(ratio) else None),
            "rescaled": rescaled,
            "beta": round(float(beta), 3), "sigma_red": float(sigma_red),
        })
        lc.meta["flux_model"] = cfg.flux_model
        if apc is not None:
            lc.meta["n_mf_points"] = n_mf
        if forced_ap is not None:
            lc.meta["forced_aperture_arcsec"] = cfg.aperture_arcsec
        else:
            # the criterion that decided: "local" hands over to "p2p" on a
            # curve too fast for its window (solvers.base.rank_apertures)
            chosen = curve.extras.get("aperture_scatter", cfg.aperture_scatter)
            lc.meta["aperture_scatter"] = chosen
            if chosen == "local":
                lc.meta["aperture_window_min"] = cfg.aperture_window_min
        if "zp_single" in curve.extras:
            lc.meta["zp_single"] = round(float(curve.extras["zp_single"]), 4)
            lc.meta["zp_single_err"] = round(
                float(curve.extras["zp_single_err"]), 4)
        check = _zp_check_summary(curve, clean, jd)
        lc.meta.update(check)
        if curve.control is not None:
            lc.meta["control_rms_mmag"] = round(curve.control["rms"] * 1000, 2)
            lc.meta["control_rms_robust_mmag"] = round(
                curve.control["rms_robust"] * 1000, 2)
            lc.meta["control_residual_mmag"] = round(
                curve.control["residual_median"] * 1000, 2)
            lc.meta["control_kind"] = curve.control["kind"]
        ctx.store.write_table(
            lc, f"lightcurves/{slug}.ecsv", step=NAME, config_hash=cfg_hash,
            inputs=["phot/targets.ecsv", "calib/matrix.npz",
                    "calib/control.ecsv"])

        # control-star QC curve, for the report step and the human
        if curve.control is not None:
            ctrl = Table({
                "epoch_jd": jd[curve.control["used"]],
                "mag": curve.control["mag"][curve.control["used"]],
            })
            ctrl.meta.update({
                "target": slug, "kind": curve.control["kind"],
                "reference_mag": curve.control["ref"],
                "residual_median": curve.control["residual_median"],
                "rms": curve.control["rms"],
                "rms_robust": curve.control["rms_robust"],
                "n_used": curve.control["n_used"],
                "ra": curve.control["ra"], "dec": curve.control["dec"],
            })
        else:
            ctrl = Table(names=("epoch_jd", "mag"), dtype=(float, float))
            ctrl.meta["target"] = slug
        ctx.store.write_table(
            ctrl, f"lightcurves/{slug}.control.ecsv", step=NAME,
            config_hash=cfg_hash, inputs=["calib/control.ecsv"])

        # exports next to the product of record — on for configured
        # targets, off for discovered bonus objects (their .ecsv suffices).
        # These are terminal deliverables, so they carry the informative
        # night stem: <id>_<IAU code>_<night date>_<filter>
        if origin == "config":
            good = clean.copy()
            binned = binned_curve(jd, curve.mag, curve.err_pho, good,
                                  cfg.bin_size, beta)
            stem = stem_for(slug, manifest, frames)
            out_rst = ctx.store.prepare(f"lightcurves/{stem}.rst")
            log.info(f"wrote {out_rst}")
            write_rst(out_rst, lc)
            write_alcdef(ctx.store.prepare(f"lightcurves/{stem}_alcdef.txt"),
                         lc, ctx.config.metadata)
            write_npz(ctx.store.prepare(f"lightcurves/{stem}.npz"), lc, binned)
            metrics[f"{slug}_exports"] = stem

        chosen_by = curve.extras.get("aperture_scatter", cfg.aperture_scatter)
        if forced_ap is not None:
            chosen_by = "forced"
        elif chosen_by == "local":
            chosen_by = f"local {cfg.aperture_window_min:g} min"
        elif cfg.aperture_scatter == "local":
            chosen_by = "p2p: too fast or too sparse for the local window"
        log.info("%s [%s]: %d points, scatter %.1f mmag (robust %.1f), "
                 "aperture %.1f px (%s), noise ratio %.2f%s, beta %.2f%s",
                 slug, curve.method, int(clean.sum()), pp * 1000.0,
                 pp_robust * 1000.0,
                 float(np.nanmedian(radii_px[curve.best_ap])), chosen_by,
                 ratio, " (errors rescaled)" if rescaled else "", beta,
                 (f", control rms {curve.control['rms'] * 1000:.1f} mmag "
                  f"(robust {curve.control['rms_robust'] * 1000:.1f})"
                  if curve.control else ""))
        metrics[f"{slug}_scatter_mmag"] = scatter_mmag
        metrics[f"{slug}_scatter_robust_mmag"] = scatter_robust_mmag
        for key, value in check.items():
            metrics[f"{slug}_{key}"] = value
        metrics[f"{slug}_n_points"] = int(clean.sum())
        if curve.control is not None:
            metrics[f"{slug}_control_rms_mmag"] = round(
                curve.control["rms"] * 1000, 2)
            metrics[f"{slug}_control_rms_robust_mmag"] = round(
                curve.control["rms_robust"] * 1000, 2)

    return metrics


def _zp_check_summary(curve, clean, jd):
    """``selfcal_zp``: how the per-frame catalog zero point compares with the
    one used, over the clean points — the median and rms of their difference
    (mmag), its trend over the night (mmag/h), its correlation with the
    target's curve (a zero-point error the curve would carry), and the
    number of ZP_DISAGREE points. Empty for the other methods."""
    if "zp_check" not in curve.extras:
        return {}
    d = np.asarray(curve.extras["zp_check"], dtype=float)
    sel = clean & np.isfinite(d)
    out = {"zp_check_n_disagree": int((curve.extras["zp_disagree"] & clean).sum())}
    if int(sel.sum()) < 3:
        return out
    hours = (np.asarray(jd, dtype=float)[sel] - float(jd[sel][0])) * 24.0
    out["zp_check_median_mmag"] = round(1000 * float(np.median(d[sel])), 2)
    out["zp_check_rms_mmag"] = round(1000 * float(np.sqrt(np.mean(d[sel] ** 2))), 2)
    if np.ptp(hours) > 0:
        out["zp_check_trend_mmag_per_h"] = round(
            1000 * float(np.polyfit(hours, d[sel], 1)[0]), 2)
    if np.std(curve.mag[sel]) > 0 and np.std(d[sel]) > 0:
        out["zp_check_corr"] = round(
            float(np.corrcoef(d[sel], curve.mag[sel])[0, 1]), 3)
    return out
